import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from roboworld100.applications.in_model_rl.rpl.spaces import ObservationSpec, VectorSpec
from roboworld100.applications.pi05 import load_pi05_api

from .trainer import LatentNoisePolicy


class ResidualNoisePolicy(LatentNoisePolicy):
    """Collector view of the bounded SAC actor and its pre-tanh Gaussian."""

    def __init__(self, actor):
        self.actor = actor

    @torch.inference_mode()
    def sample(self, observation, *, deterministic=False):
        latent, _ = self.actor.act(observation, deterministic=deterministic)
        dist = self.actor.action_dist
        log_probability = dist.log_prob(latent, dist.gaussian_actions)
        return latent, log_probability, dist.distribution.mean, dist.distribution.stddev


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def initialize_nearzero_std(actor, std):
    """Change only the std head, after upstream initialization; consume no RNG."""
    import math

    if not math.isfinite(std) or std <= 0:
        raise ValueError("invalid initial actor std")
    if not isinstance(actor.log_std_layer, torch.nn.Linear):
        raise TypeError("near-zero initialization requires a linear std head")
    with torch.no_grad():
        actor.log_std_layer.weight.zero_()
        actor.log_std_layer.bias.fill_(math.log(std))


def build_sac(cfg, device):
    # Keep the upstream initialization order for compatible seeded actor weights.
    from roboworld100.applications.in_model_rl.rpl.algorithms.sac import SACConfig
    from roboworld100.applications.in_model_rl.rpl.buffers.replay_buffer import ReplayBuffer
    from roboworld100.applications.in_model_rl.rpl.buffers.samplers import RandomSampler
    from roboworld100.applications.in_model_rl.rpl.policy_init import (
        initialize_residual_gaussian_actor,
    )
    from roboworld100.applications.in_model_rl.rpl.utils.training_utils import (
        build_actor_critic_models,
    )

    seed_all(int(cfg.dsrl.actor_seed))
    observation_space = ObservationSpec(
        {
            "state": VectorSpec(-np.inf, np.inf, (16,), np.float32),
            "dino_embedding": VectorSpec(-np.inf, np.inf, (768,), np.float32),
        }
    )
    action_space = VectorSpec(-1.0, 1.0, (32,), np.float32)
    actor, critic, value = build_actor_critic_models(
        observation_space, action_space, cfg, device, remove_obs_keys=[]
    )
    initialize_residual_gaussian_actor(actor, output_gain=float(cfg.dsrl.actor_output_init_gain))
    if cfg.tianji.regularization.reference == "startup_nearzero_gaussian":
        initialize_nearzero_std(actor, float(cfg.tianji.regularization.initial_actor_std))
    from .velocity_observation import add_velocity_observation

    add_velocity_observation(actor, critic)
    del value
    options = OmegaConf.to_container(cfg.online_algorithm, resolve=True)
    options.update(
        gamma=float(cfg.online_algorithm.gamma) ** 5,
        target_entropy=-16,
        actor=actor,
        critic=critic,
        buffer=ReplayBuffer(capacity=int(cfg.buffer.capacity), sampler=RandomSampler()),
        env=None,
        logger=None,
        action_space=action_space,
    )
    from .regularized_sac import ReferenceKLRegularizedSAC

    algorithm = ReferenceKLRegularizedSAC(
        SACConfig(**options),
        reference_kl_beta=float(cfg.tianji.regularization.reference_kl_beta),
        controller_config=OmegaConf.to_container(cfg.tianji.regularization, resolve=True),
    )
    assert len(algorithm.critic.critics) == 5 and algorithm.gamma == 0.99**5
    return algorithm


def policy_batch(obs, device):
    return {
        key: torch.as_tensor(obs[key], dtype=torch.float32, device=device).unsqueeze(0)
        for key in ("state", "dino_embedding", "previous_velocity")
    }


class Dino:
    def __init__(self, cfg, device):
        from transformers import AutoImageProcessor, AutoModel

        from .preflight import use_robometer_checkout

        use_robometer_checkout()

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(
            cfg.model.dinov2_model, local_files_only=True
        )
        self.model = (
            AutoModel.from_pretrained(cfg.model.dinov2_model, local_files_only=True)
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    def __call__(self, image):
        from robometer.utils.embedding_utils import compute_video_embeddings

        return (
            compute_video_embeddings(
                np.asarray(image)[None], self.model, self.processor, batch_size=1
            )
            .cpu()
            .float()
            .numpy()[0]
        )


class WristPi05:
    def __init__(self, cfg, device):
        PI05Config, PI05Policy, make_pre_post_processors = load_pi05_api()

        checkpoint = Path(cfg.dsrl.pi05_checkpoint)
        config = PI05Config.from_pretrained(checkpoint)
        keys = [k for k in config.input_features if k.startswith("observation.images.")]
        if keys != ["observation.images.left_wrist", "observation.images.right_wrist"]:
            raise ValueError(f"checkpoint camera order mismatch: {keys}")
        if (
            config.chunk_size != 50
            or config.max_action_dim != 32
            or bool(getattr(config, "use_relative_actions", False))
        ):
            raise ValueError("incompatible Tianji checkpoint")
        config.device = str(device)
        config.dtype = "float32"
        config.n_action_steps = 5
        config.num_inference_steps = 3
        config.tokenizer_name = str(cfg.tianji.paths.tokenizer)
        config.compile_model = False
        self.device = device
        self.policy = (
            PI05Policy.from_pretrained(checkpoint, config=config, local_files_only=True)
            .to(device=device, dtype=torch.float32)
            .eval()
            .requires_grad_(False)
        )
        self.pre, self.post = make_pre_post_processors(
            config,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={
                "device_processor": {"device": str(device)},
                "tokenizer_processor": {"tokenizer_name": config.tokenizer_name},
            },
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        assert all(
            p.dtype == torch.float32 for p in self.policy.parameters() if p.is_floating_point()
        )

    @staticmethod
    def repeat_noise(noise):
        if noise.ndim != 2 or noise.shape[-1] != 32:
            raise ValueError("noise must be [B,32]")
        return noise[:, None].repeat(1, 50, 1)

    @torch.inference_mode()
    def infer(self, frame, state, noise, instruction):
        from .mosaic import normalize_policy_view, split_tianji_mosaic

        views = split_tianji_mosaic(frame)
        item = {
            f"observation.images.{key}": torch.from_numpy(
                normalize_policy_view(views[key])
            ).permute(2, 0, 1)
            for key in ("left_wrist", "right_wrist")
        }
        item.update(
            {"observation.state": torch.as_tensor(state, dtype=torch.float32), "task": instruction}
        )
        batch = self.pre(item)
        kwargs = {}
        if noise is not None:
            z = torch.as_tensor(noise, dtype=torch.float32, device=self.device).reshape(1, 32)
            kwargs["noise"] = self.repeat_noise(z)
        with torch.autocast("cuda", enabled=False):
            output = self.policy.predict_action_chunk(batch, **kwargs)
        actions = np.stack([self.post(output[:, i])[0].cpu().float().numpy() for i in range(5)])
        if actions.shape != (5, 16) or not np.isfinite(actions).all():
            raise ValueError(f"invalid physical actions: {actions.shape}")
        return actions
