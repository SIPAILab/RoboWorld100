"""Flexiv custom control v1: uncalibrated virtual rays and scalar action bands.

This is an action encoding, not an estimate of physical camera geometry.
Only absolute commanded action values enter the renderer.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np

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


def stats_digest(stats):
    return hashlib.sha256(
        json.dumps(stats, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def align_to_rgb(actions):
    """T RGB rows: frame0 uses a0; frame t>0 uses a[t-1]. Last row action unused."""
    a = validate_actions(actions)
    return np.concatenate([a[:1], a[:-1]], axis=0)


def quaternion_matrix(q):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@lru_cache(maxsize=1)
def virtual_rays():
    # Fixed dimensionless pinhole grid, with no claim of physical calibration.
    y, x = np.mgrid[0:112, 0:320]
    rays = np.stack([(x - 159.5) / 160, (y - 55.5) / 160, np.ones_like(x)], axis=-1)
    rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    rays.setflags(write=False)
    return rays


def _scalar_rgb(z):
    return np.rint(127.5 * (1 + np.tanh(np.asarray(z) / 2))).astype(np.uint8)


def render_frame(action, stats):
    a = validate_actions(np.asarray(action)[None])[0]
    if stats.get("version") != VERSION or stats.get("columns") != SCALAR_COLUMNS:
        raise ValueError("unsupported control stats contract")
    center, scale = np.asarray(stats["center"]), np.asarray(stats["scale"])
    if (
        center.shape != (8,)
        or scale.shape != (8,)
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("invalid scalar normalization")
    z = (a[SCALAR_COLUMNS] - center) / scale
    out = np.empty((256, 640, 3), dtype=np.uint8)
    for arm in range(2):
        view = out[:, arm * 320 : (arm + 1) * 320]
        origin = z[arm * 4 : arm * 4 + 3]
        direction = virtual_rays() @ quaternion_matrix(a[arm * 8 + 3 : arm * 8 + 7]).T
        moment = np.cross(origin, direction)
        view[:112] = np.rint(np.clip((direction + 1) * 127.5, 0, 255)).astype(np.uint8)
        view[112:224] = _scalar_rgb(moment)
        view[224:240] = _scalar_rgb(origin)
        view[240:256] = _scalar_rgb(z[arm * 4 + 3])
    return out
