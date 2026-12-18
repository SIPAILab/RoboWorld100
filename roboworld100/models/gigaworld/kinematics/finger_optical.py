"""Experimental Finger wrist control preview. NOT an official GigaWorld codec.

Input is the unchanged Cosmos 20D action stream. Cameras have independent
identity anchors: no initial hand/head placement or head motion is available.
The legacy RGB panel packing and normalization are deliberately retained.
Calibrated rays fill the legacy diagnostic direction/moment panels; those
panels are NOT aligned with the four RGB view tiles.
"""

from copy import deepcopy
from functools import lru_cache

import numpy as np

from . import codec

VERSION = codec.FINGER_OPTICAL_VERSION
OPTICAL_TO_FLU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def parameters(values):
    p = np.asarray(values, dtype=float)
    if (
        p.shape != (6,)
        or not np.isfinite(p).all()
        or min(p[:2]) <= 0
        or not -1 < p[4] < 1
        or not 0 <= p[5] < 1
    ):
        raise ValueError("invalid Double Sphere parameters")
    return p


def unproject(pixels, values):
    fx, fy, cx, cy, xi, a = parameters(values)
    uv = np.asarray(pixels, dtype=float)
    mx = (uv[:, 0] - cx) / fx
    my = (uv[:, 1] - cy) / fy
    r2 = mx * mx + my * my
    rad = 1 - (2 * a - 1) * r2
    valid = (rad > 0) & np.isfinite(uv).all(axis=1)
    mz = (1 - a * a * r2) / (a * np.sqrt(np.maximum(rad, 0)) + 1 - a)
    inner = mz * mz + (1 - xi * xi) * r2
    k = (mz * xi + np.sqrt(np.maximum(inner, 0))) / (mz * mz + r2)
    rays = np.stack([k * mx, k * my, k * mz - xi], axis=1)
    valid &= (inner >= 0) & np.isfinite(rays).all(axis=1)
    rays[~valid] = np.nan
    return rays, valid


def cosmos_camera_deltas(actions):
    """Candidate: conjugate the existing 20D local-FLU actions into optical axes.

    No absolute anchors, head poses, images, or per-episode calibration inputs.
    Does not provide relative placement between independently anchored cameras.
    """
    a = np.asarray(actions, dtype=float)
    if a.ndim != 2 or a.shape[1] != 20 or not np.isfinite(a).all():
        raise ValueError("expected finite Cosmos Finger 20D actions")
    optical = OPTICAL_TO_FLU
    out = np.broadcast_to(np.eye(4), (len(a), 2, 4, 4)).copy()
    for side, offset in enumerate([0, 10]):
        rotation = codec.rotation_from_6d(a[:, offset + 3 : offset + 9])
        out[:, side, :3, :3] = optical.T @ rotation @ optical
        out[:, side, :3, 3] = a[:, offset : offset + 3] @ optical
    return out, a[:, [9, 19]].copy()


def prepare(actions, original_stats):
    """Re-express cumulative poses AND their frozen training statistics."""
    deltas, grippers = cosmos_camera_deltas(actions)
    if len(deltas) == 0:
        raise ValueError("at least one transition required")
    if original_stats.get("version") != codec.VERSION or original_stats.get("profile") != "finger":
        raise ValueError("expected original Finger training statistics")
    center, scale = codec.normalization(original_stats, 8)
    poses = np.empty_like(deltas)
    current = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    for t, delta in enumerate(deltas):
        current = current @ delta
        poses[t] = current
    s = deepcopy(original_stats)
    c = center.astype(float)
    v = scale.astype(float)
    c[:6] = (center[:6].reshape(2, 3) @ OPTICAL_TO_FLU).ravel()
    v[:6] = (scale[:6].reshape(2, 3) @ np.abs(OPTICAL_TO_FLU)).ravel()
    s.update(
        version=VERSION,
        center=c.tolist(),
        scale=v.tolist(),
        source_version=codec.VERSION,
        refit=False,
    )
    # Old min/max are no longer expressed in these axes. They are not used.
    s.pop("train_min", None)
    s.pop("train_max", None)
    return dict(profile="finger", roles=["robot1", "robot2"], poses=poses, grippers=grippers), s


@lru_cache(maxsize=8)
def ds_rays(height, width, source_height, source_width, parameters):
    """Resized pixel centers -> original DS pixels -> unit optical rays.

    Each diagnostic ray panel spans the whole camera view, even though the
    legacy panel has a different aspect ratio. No crop is assumed.
    """
    if min(height, width, source_height, source_width) < 1:
        raise ValueError("positive image dimensions required")
    y, x = np.mgrid[:height, :width]
    uv = np.stack(
        [(x + 0.5) * source_width / width - 0.5, (y + 0.5) * source_height / height - 0.5], axis=-1
    )
    rays, valid = unproject(uv.reshape(-1, 2), parameters)
    if not valid.all():
        raise ValueError("Double Sphere inverse projection has invalid pixels")
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    result = rays.reshape(height, width, 3)
    result.setflags(write=False)
    return result
