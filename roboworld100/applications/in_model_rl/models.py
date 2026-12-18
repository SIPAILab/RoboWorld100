# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
import random
from pathlib import Path

import numpy as np
import torch

from roboworld100.applications.pi05 import load_pi05_api

from .trainer import LatentNoisePolicy


class ResidualNoisePolicy(LatentNoisePolicy):
    """Collector view of the bounded SAC actor and its pre-tanh Gaussian."""

    def __init__(self, actor):
        self.actor = actor

    @torch.inference_mode()
    def sample(self, observation, *, deterministic=False):
        training = self.actor.training
        try:
            self.actor.eval()
            return self.actor(observation, deterministic=deterministic, collector=True)
        finally:
            self.actor.train(training)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_sac(cfg, device):
    from .rpl.sac import ReferenceKLRegularizedSAC

    seed_all(int(cfg.dsrl.actor_seed))
    return ReferenceKLRegularizedSAC(cfg, device)


def policy_batch(obs, device):
    return {
        key: torch.as_tensor(obs[key], dtype=torch.float32, device=device).unsqueeze(0)
        for key in ("state", "dino_embedding", "previous_velocity")
    }


class Dino:
    def __init__(self, cfg, device):
        from transformers import AutoImageProcessor, AutoModel

        from .trainer import use_robometer_checkout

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
        from .resets import wrist_pair

        left, right = np.split(wrist_pair(frame), 2, axis=1)
        item = {
            f"observation.images.{key}": torch.from_numpy(view.astype(np.float32) / 255.0).permute(
                2, 0, 1
            )
            for key, view in (("left_wrist", left), ("right_wrist", right))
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
