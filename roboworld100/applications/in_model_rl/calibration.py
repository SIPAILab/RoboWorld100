"""Load user-owned calibration; no task data or empirical limits are bundled."""

import hashlib
import json
from pathlib import Path

import numpy as np


def load_calibration(cfg):
    path = Path(cfg.tianji.control.artifact)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != cfg.assets.control_sha256:
        raise ValueError("calibration digest mismatch")
    data = json.loads(path.read_text())
    if data.get("schema") != "command-motion-v1":
        raise ValueError("unknown calibration schema")
    if data.get("train_episodes") != list(cfg.tianji.train_episodes):
        raise ValueError("calibration split mismatch")
    if data.get("world_stats_sha256") != cfg.assets.world_stats_sha256:
        raise ValueError("world normalization mismatch")
    if data.get("fps") != 10 or data.get("reset_offset") != cfg.tianji.reset_offset:
        raise ValueError("calibration timebase mismatch")
    for key, n in [
        ("q01", 16),
        ("q99", 16),
        ("max_step", 16),
        ("velocity_scale", 14),
        ("acceleration_scale", 14),
    ]:
        a = np.asarray(data[key])
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError("invalid calibration array: " + key)
    return data, digest
