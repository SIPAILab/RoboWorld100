"""Persistent frozen LeRobot policy. Its only input channel carries current observations."""

import argparse
from multiprocessing.connection import Connection

import numpy as np

from .adapter import policy_wrist_views, validate_actions, validate_frame
from .bridge import observation_hashes


class Pi05Policy:
    def __init__(self, checkpoint, device, tokenizer=None):
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy

        cfg = PI05Config.from_pretrained(checkpoint, local_files_only=True)
        cfg.device = device
        cfg.n_action_steps = 25
        self.keys = {"observation.images.left_wrist", "observation.images.right_wrist"}
        keys = {k for k in cfg.input_features if k.startswith("observation.images.")}
        if (
            keys != self.keys
            or cfg.chunk_size != 50
            or cfg.use_relative_actions
            or any(
                getattr(cfg, k, False) for k in ("use_visual_memory", "use_proprioceptive_memory")
            )
        ):
            raise ValueError("Incompatible wrist-only absolute-command pi0.5 checkpoint")
        overrides = {"device_processor": {"device": device}}
        if tokenizer:
            cfg.tokenizer_name = tokenizer
            overrides["tokenizer_processor"] = {"tokenizer_name": tokenizer}
        self.policy = PI05Policy.from_pretrained(
            checkpoint, config=cfg, local_files_only=True
        ).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg,
            pretrained_path=checkpoint,
            preprocessor_overrides=overrides,
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )

    def reset(self, seed):
        import torch

        self.policy.reset()
        torch.manual_seed(seed)

    def act(self, frame, state, prompt, horizon):
        import torch

        views = policy_wrist_views(frame)
        obs = {
            f"observation.images.{k}": torch.from_numpy(v).permute(2, 0, 1).float() / 255
            for k, v in views.items()
        }
        obs.update({"observation.state": torch.from_numpy(state), "task": prompt})
        with torch.inference_mode():
            if len(self.policy._action_queue):
                raise ValueError("Policy replan has stale queued commands")
            batch = self.pre(obs)
            if {k for k in batch if k.startswith("observation.images.")} != self.keys:
                raise ValueError("Unexpected policy camera inputs")
            return validate_actions(
                np.stack(
                    [
                        self.post(self.policy.select_action(batch))[0].cpu().numpy()
                        for _ in range(horizon)
                    ]
                ),
                horizon,
            )


def serve(channel, policy):
    while True:
        message = channel.recv()
        if message is None:
            return
        if set(message) == {"reset_seed"}:
            policy.reset(message["reset_seed"])
            channel.send(None)
            continue
        if set(message) != {"frame", "state", "prompt", "horizon"}:
            raise ValueError(
                "Policy messages must contain only current observation and replan settings"
            )
        frame, state = validate_frame(message["frame"]), message["state"]
        if state.shape != (16,) or state.dtype != np.float32 or not np.isfinite(state).all():
            raise ValueError("Invalid policy feedback state")
        actions = policy.act(frame, state, message["prompt"], message["horizon"])
        channel.send((observation_hashes(frame, state), actions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--tokenizer")
    args = parser.parse_args()
    with Connection(args.fd) as channel:
        serve(channel, Pi05Policy(args.checkpoint, args.device, args.tokenizer))


if __name__ == "__main__":
    main()
