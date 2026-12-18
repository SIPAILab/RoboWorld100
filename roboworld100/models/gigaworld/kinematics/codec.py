"""Cosmos action-derived EE trajectories -> lossless virtual-ray controls.

Astribot uses absolute next-state FK; its five panels represent arm, head,
torso and chassis poses. Panels are encodings, not camera projections.
"""

from functools import lru_cache

import numpy as np

VERSION = "das_relative_ee_control_v1"
ASTRIBOT_VERSION = "astribot_fullbody_ee_control_v1"
FINGER_OPTICAL_VERSION = "finger_wrist_optical_preview_v1"


def _version(profile):
    return ASTRIBOT_VERSION if profile == "astribot" else VERSION


def rotation_from_6d(values):
    v = np.asarray(values, dtype=np.float64)
    first, second = v[..., :3], v[..., 3:]
    n1 = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(n1 < 1e-8):
        raise ValueError("degenerate first rotation column")
    first = first / n1
    second = second - (first * second).sum(axis=-1, keepdims=True) * first
    n2 = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(n2 < 1e-8):
        raise ValueError("degenerate second rotation column")
    second = second / n2
    return np.stack([first, second, np.cross(first, second)], axis=-1)


def integrate_actions(profile, actions):
    if profile not in ("gripper", "finger", "umi"):
        raise ValueError(f"Unsupported relative control profile: {profile}")
    roles = ["wrist"] if profile == "umi" else ["left", "right"]
    width = 10 * len(roles)
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != width or len(a) < 1 or not np.isfinite(a).all():
        raise ValueError("nonempty finite raw Cosmos action matrix required")
    offsets = range(0, width, 10)
    poses = np.empty((len(a), len(roles), 4, 4), dtype=np.float64)
    for entity, offset in enumerate(offsets):
        rotation = rotation_from_6d(a[:, offset + 3 : offset + 9])
        current = np.eye(4)
        for t in range(len(a)):
            delta = np.eye(4)
            delta[:3, :3] = rotation[t]
            delta[:3, 3] = a[t, offset : offset + 3]
            # Source convention is inv(T_t) @ T_(t+1), in local coordinates.
            current = current @ delta
            poses[t, entity] = current
    return dict(profile=profile, roles=roles, poses=poses, grippers=a[:, 9::10].copy())


def transition_indices(count, start=0, frames=None):
    frames = count - start + 1 if frames is None else frames
    if count < 1 or start < 0 or frames < 2 or start + frames - 1 > count:
        raise ValueError("control window exceeds available transitions")
    return np.r_[start, np.arange(start, start + frames - 1)]


def scalar_values(sequence):
    positions = sequence["poses"][..., :3, 3].reshape(len(sequence["poses"]), -1)
    return np.concatenate([positions, sequence["grippers"]], axis=1)


def fit_stats(training_sequences):
    sequences = list(training_sequences)
    if not sequences or len({s["profile"] for s in sequences}) != 1:
        raise ValueError("one device training split required")
    values = np.concatenate([scalar_values(s) for s in sequences])
    lo = values.min(axis=0)
    hi = values.max(axis=0)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite training controls")
    return dict(
        version=_version(sequences[0]["profile"]),
        profile=sequences[0]["profile"],
        center=((hi + lo) / 2).tolist(),
        scale=np.maximum((hi - lo) / 2, 0.01).tolist(),
        train_min=lo.tolist(),
        train_max=hi.tolist(),
        fit_rows=len(values),
        mapping="127.5*(1+tanh(z/2))",
        fit_source="training_only",
    )


@lru_cache(maxsize=12)
def rays(height, width):
    y, x = np.mgrid[:height, :width]
    r = np.stack(
        [
            (x - (width - 1) / 2) / (width / 2),
            (y - (height - 1) / 2) / (width / 2),
            np.ones_like(x),
        ],
        axis=-1,
    )
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    r.setflags(write=False)
    return r


def rgb_scalar(z):
    return np.rint(127.5 * (1 + np.tanh(np.asarray(z) / 2))).astype(np.uint8)


def normalization(stats, width):
    center, scale = np.asarray(stats["center"]), np.asarray(stats["scale"])
    if (
        center.shape != (width,)
        or scale.shape != (width,)
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("invalid control statistics")
    return center, scale


def fill_panel(panel, direction, origin, gripper, band):
    # The cross product encodes normalized position, not a metric Plucker moment.
    rh = len(direction)
    panel[:rh] = np.rint(np.clip((direction + 1) * 127.5, 0, 255)).astype(np.uint8)
    panel[rh : 2 * rh] = rgb_scalar(np.cross(origin, direction))
    panel[2 * rh : 2 * rh + band] = rgb_scalar(origin)
    panel[2 * rh + band :] = rgb_scalar(gripper) if gripper is not None else 127


def render_frame(sequence, index, stats, height, width=640, *, camera_rays=None):
    profile = sequence["profile"]
    version = _version(profile) if camera_rays is None else FINGER_OPTICAL_VERSION
    if stats.get("profile") != profile or stats.get("version") != version:
        raise ValueError("control statistics device/version mismatch")
    # Only gather this frame's channels, even during a full episode rollout.
    poses = sequence["poses"][index]
    values = np.concatenate([poses[:, :3, 3].ravel(), sequence["grippers"][index]])
    center, scale = normalization(stats, len(values))
    z = (values - center) / scale
    count = len(sequence["roles"])
    edges = np.linspace(0, width, count + 1, dtype=int)
    out = np.zeros((height, width, 3), dtype=np.uint8)
    rh = height * 2 // 5
    for e, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        panel = out[:, left:right]
        grid = rays(rh, right - left) if camera_rays is None else camera_rays[e]
        direction = grid @ poses[e, :3, :3].T
        origin = z[e * 3 : e * 3 + 3]
        gripper = z[count * 3 + e] if e < 2 else None
        fill_panel(panel, direction, origin, gripper, max(4, height // 20))
    return out
