"""Validate the user-supplied assets before allocating model memory."""

import hashlib
import importlib
from pathlib import Path

from roboworld100.applications.pi05 import load_pi05_api

from .calibration import load_calibration
from .resets import ResetProvider


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate(cfg):
    for directory, key in [
        (cfg.dsrl.pi05_checkpoint, "pi05_sha256"),
        (cfg.model.dinov2_model, "dino_sha256"),
    ]:
        path = Path(directory) / "model.safetensors"
        if file_hash(path) != cfg.assets[key]:
            raise ValueError(f"{key} mismatch")
    load_calibration(cfg)
    provider = ResetProvider(cfg)
    import numpy as np

    from .control import ActionControl

    control = ActionControl.from_config(cfg)
    for episode in list(cfg.tianji.train_episodes) + list(cfg.tianji.eval_episodes):
        reset = provider.load(episode)
        control.project(np.repeat(reset.state[None], 5, axis=0), reset.state)
    if not Path(cfg.tianji.paths.tokenizer).is_dir():
        raise FileNotFoundError("tokenizer directory missing")
    return dict(resets_checked=len(provider.allowed), asset_hashes_verified=True)


def use_robometer_checkout():
    """Make the manifest checkout importable in the current client process."""
    import os
    import sys

    root = os.environ.get("ROBOWORLD100_THIRD_PARTY_ROOT")
    if root is None:
        return
    checkout = (Path(root) / "robometer").resolve()
    if not (checkout / "robometer").is_dir():
        raise FileNotFoundError(f"Missing external RoboMeter checkout at {checkout}")
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))


def check_imports():
    use_robometer_checkout()
    for name in (
        "roboworld100.applications.in_model_rl.train",
        "roboworld100.applications.in_model_rl.rpl.algorithms.sac",
        "robometer.evals.eval_utils",
    ):
        importlib.import_module(name)
    load_pi05_api()
    return {"runtime_imports": "ok"}


if __name__ == "__main__":
    from .cli import main

    main(default_mode="preflight")
