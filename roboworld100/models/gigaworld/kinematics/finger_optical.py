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

from . import legacy_codec as legacy
from .finger_geometry import cosmos_camera_deltas, unproject

VERSION = "finger_wrist_optical_preview_v1"
OPTICAL_TO_FLU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
frame_indices = legacy.transition_indices


def prepare(actions, original_stats):
    """Re-express cumulative poses AND their frozen training statistics."""
    deltas, grippers = cosmos_camera_deltas(actions)
    if len(deltas) == 0:
        raise ValueError("at least one transition required")
    if original_stats.get("version") != legacy.VERSION or original_stats.get("profile") != "finger":
        raise ValueError("expected original Finger training statistics")
    center = np.asarray(original_stats["center"], dtype=float)
    scale = np.asarray(original_stats["scale"], dtype=float)
    if (
        center.shape != (8,)
        or scale.shape != (8,)
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("invalid statistics")
    poses = np.empty_like(deltas)
    current = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    for t, delta in enumerate(deltas):
        current = current @ delta
        poses[t] = current
    s = deepcopy(original_stats)
    c = center.copy()
    v = scale.copy()
    c[:6] = (center[:6].reshape(2, 3) @ OPTICAL_TO_FLU).ravel()
    v[:6] = (scale[:6].reshape(2, 3) @ np.abs(OPTICAL_TO_FLU)).ravel()
    s.update(
        version=VERSION,
        center=c.tolist(),
        scale=v.tolist(),
        source_version=legacy.VERSION,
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


def render_frame(sequence, index, stats, variant, calibration=None, height=528, width=640):
    """Return action-only RGB control, without captions or source RGB."""
    if variant not in ("optical", "optical_ds"):
        raise ValueError("unknown preview variant")
    if height % 16 or width % 16:
        raise ValueError("model geometry must be divisible by 16")
    if stats.get("version") != VERSION or sequence["profile"] != "finger":
        raise ValueError("candidate statistics/version mismatch")
    if variant == "optical_ds" and (calibration is None or len(calibration) != 2):
        raise ValueError("two recorded wrist calibrations required")
    values = legacy.scalar_values(sequence)[index]
    z = (values - np.asarray(stats["center"])) / np.asarray(stats["scale"])
    out = np.zeros((height, width, 3), dtype=np.uint8)
    rh = height * 2 // 5
    for e in range(2):
        left, right = e * (width // 2), (e + 1) * (width // 2)
        panel = out[:, left:right]
        if variant == "optical_ds":
            c = calibration[e]
            if c["model"] != "ds":
                raise ValueError("expected Double Sphere camera model")
            ray = ds_rays(rh, right - left, c["height"], c["width"], tuple(c["parameters"]))
        else:
            ray = legacy.rays(rh, right - left)
        rotation = sequence["poses"][index, e, :3, :3]
        origin = z[e * 3 : e * 3 + 3]
        direction = ray @ rotation.T
        panel[:rh] = np.rint(np.clip((direction + 1) * 127.5, 0, 255)).astype(np.uint8)
        # Same normalized-position cross-product feature as the old codec.
        # This is NOT a metric Plucker moment when per-axis scales differ.
        panel[rh : rh * 2] = legacy.rgb_scalar(np.cross(origin, direction))
        pos_end = rh * 2 + max(4, height // 20)
        panel[rh * 2 : pos_end] = legacy.rgb_scalar(origin)
        panel[pos_end:] = legacy.rgb_scalar(z[6 + e])
    return out
