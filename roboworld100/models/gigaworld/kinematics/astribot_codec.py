"""Cosmos action-derived EE trajectories -> lossless virtual-ray controls.

Astribot uses absolute next-state FK; its five panels represent arm, head,
torso and chassis poses. Panels are encodings, not camera projections.
"""

from functools import lru_cache

import numpy as np

VERSION = "astribot_fullbody_ee_control_v1"
PROFILES = {
    "gripper": (20, ["left", "right"]),
    "finger": (20, ["left", "right"]),
    "ego": (57, ["camera", "right", "left"]),
}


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
    if profile == "astribot":
        from .astribot_poses import sequence

        return sequence(actions)
    if profile not in PROFILES:
        raise ValueError("unsupported device")
    width, roles = PROFILES[profile]
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != width or len(a) < 1 or not np.isfinite(a).all():
        raise ValueError("nonempty finite raw Cosmos action matrix required")
    offsets = [0, 9, 33] if profile == "ego" else [0, 10]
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
    result = dict(profile=profile, roles=roles, poses=poses)
    if profile == "ego":
        result["tips"] = np.stack(
            [a[:, 18:33].reshape(-1, 5, 3), a[:, 42:57].reshape(-1, 5, 3)], axis=1
        )
    else:
        result["grippers"] = a[:, [9, 19]].copy()
    return result


def transition_indices(count, start=0, frames=None):
    frames = count - start + 1 if frames is None else frames
    if count < 1 or start < 0 or frames < 2 or start + frames - 1 > count:
        raise ValueError("control window exceeds available transitions")
    return np.r_[start, np.arange(start, start + frames - 1)]


def scalar_values(sequence):
    positions = sequence["poses"][..., :3, 3].reshape(len(sequence["poses"]), -1)
    extra = (
        sequence["tips"].reshape(len(positions), -1)
        if sequence["profile"] == "ego"
        else sequence["grippers"]
    )
    return np.concatenate([positions, extra], axis=1)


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
        version=VERSION,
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
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def rgb_scalar(z):
    return np.rint(127.5 * (1 + np.tanh(np.asarray(z) / 2))).astype(np.uint8)


def render_frame(sequence, index, stats, height, width=640):
    if height % 16 or width % 16:
        raise ValueError("native model geometry must be divisible by16")
    if stats.get("version") != VERSION or stats.get("profile") != sequence["profile"]:
        raise ValueError("control statistics device/version mismatch")
    values = scalar_values(sequence)[index]
    center = np.asarray(stats["center"])
    scale = np.asarray(stats["scale"])
    if (
        center.shape != values.shape
        or scale.shape != values.shape
        or not np.isfinite(center).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError("invalid control statistics")
    z = (values - center) / scale
    count = len(sequence["roles"])
    edges = np.linspace(0, width, count + 1, dtype=int)
    out = np.zeros((height, width, 3), dtype=np.uint8)
    rh = height * 2 // 5
    for e, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        panel = out[:, left:right]
        rotation = sequence["poses"][index, e, :3, :3]
        origin = z[e * 3 : e * 3 + 3]
        direction = rays(rh, right - left) @ rotation.T
        panel[:rh] = np.rint(np.clip((direction + 1) * 127.5, 0, 255)).astype(np.uint8)
        panel[rh : rh * 2] = rgb_scalar(np.cross(origin, direction))
        pos_end = rh * 2 + max(4, height // 20)
        panel[rh * 2 : pos_end] = rgb_scalar(origin)
        if sequence["profile"] == "ego":
            if e:
                tips = z[9 + (e - 1) * 15 : 9 + e * 15].reshape(5, 3)
                tip_edges = np.linspace(0, right - left, 6, dtype=int)
                for k in range(5):
                    panel[pos_end:, tip_edges[k] : tip_edges[k + 1]] = rgb_scalar(tips[k])
            else:
                panel[pos_end:] = 127
        elif sequence["profile"] == "astribot":
            panel[pos_end:] = rgb_scalar(z[count * 3 + e]) if e < 2 else 127
        else:
            panel[pos_end:] = rgb_scalar(z[6 + e])
    return out
