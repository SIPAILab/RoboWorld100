"""Validated portable reset files, independent of storage providers."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .types import InitialObservation


class ResetProvider:
    def __init__(self, cfg):
        self.root = Path(cfg.tianji.paths.reset_dir)
        self.offset = int(cfg.tianji.reset_offset)
        self.allowed = set(cfg.tianji.train_episodes) | set(cfg.tianji.eval_episodes)
        manifest = self.root / "manifest.json"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != cfg.assets.reset_manifest_sha256:
            raise ValueError("reset manifest identity mismatch")
        self.hashes = json.loads(manifest.read_text())["files"]

    def load(self, episode_index):
        if episode_index not in self.allowed:
            raise ValueError("episode outside configured split")
        name = f"episode_{episode_index:03d}.npz"
        path = self.root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.hashes[name]:
            raise ValueError("reset hash mismatch")
        with np.load(path, allow_pickle=False) as data:
            frame, state = data["frame"].copy(), data["state"].astype(np.float32)
            index = int(data["frame_index"])
            episode = int(data["episode_index"])
        if episode != episode_index or index != self.offset:
            raise ValueError("reset alignment mismatch")
        if frame.shape != (352, 640, 3) or frame.dtype != np.uint8:
            raise ValueError("expected RGB uint8 [352,640,3]")
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("expected finite physical state [16]")
        return InitialObservation(
            episode_index=episode, frame_index=index, frame=frame, state=state
        )
