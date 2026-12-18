"""Flexiv custom control v1: uncalibrated virtual rays and scalar action bands.

This is an action encoding, not an estimate of physical camera geometry.
Only absolute commanded action values enter the renderer.
"""

from __future__ import annotations

import numpy as np

from . import codec

VERSION = "flexiv_virtual_rays_position_gripper_v1"
SCALAR_COLUMNS = [0, 1, 2, 7, 8, 9, 10, 15]


def validate_actions(actions):
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 16 or not len(a):
        raise ValueError("actions must be nonempty [T,16] absolute commands")
    if not np.isfinite(a).all():
        raise ValueError("actions contain NaN/Inf")
    for start in (3, 11):
        norm = np.linalg.norm(a[:, start : start + 4], axis=1)
        if np.any((norm < 0.5) | (norm > 1.5)):
            raise ValueError("invalid quaternion norm; expected near-unit wxyz")
    return a


def fit_stats(training_actions):
    """Caller must pass only frozen training episodes; provenance is attached by CLI."""
    values = np.concatenate([validate_actions(a)[:, SCALAR_COLUMNS] for a in training_actions])
    lo, hi = values.min(axis=0), values.max(axis=0)
    floor = np.asarray([0.01, 0.01, 0.01, 0.001] * 2)
    return {
        "version": VERSION,
        "columns": SCALAR_COLUMNS,
        "center": ((hi + lo) / 2).tolist(),
        "scale": np.maximum((hi - lo) / 2, floor).tolist(),
        "train_min": lo.tolist(),
        "train_max": hi.tolist(),
        "fit_rows": len(values),
        "mapping": "uint8(round(127.5*(1+tanh(z/2))))",
    }


def quaternion_matrix(q):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def render_frame(action, stats):
    a = validate_actions(np.asarray(action)[None])[0]
    if stats.get("version") != VERSION or stats.get("columns") != SCALAR_COLUMNS:
        raise ValueError("unsupported control stats contract")
    center, scale = codec.normalization(stats, 8)
    z = (a[SCALAR_COLUMNS] - center) / scale
    out = np.empty((256, 640, 3), dtype=np.uint8)
    for arm in range(2):
        view = out[:, arm * 320 : (arm + 1) * 320]
        origin = z[arm * 4 : arm * 4 + 3]
        direction = codec.rays(112, 320) @ quaternion_matrix(a[arm * 8 + 3 : arm * 8 + 7]).T
        codec.fill_panel(view, direction, origin, z[arm * 4 + 3], 16)
    return out
