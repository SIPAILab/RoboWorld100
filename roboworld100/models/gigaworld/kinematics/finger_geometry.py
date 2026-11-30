"""Diagnostic only. Double Sphere equations follow the retained Basalt reference.

No image/trajectory fitting or production model conditioning happens here.
"""

import numpy as np
from scipy.spatial.transform import Rotation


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


def project(points, values):
    fx, fy, cx, cy, xi, a = parameters(values)
    points = np.asarray(points, dtype=float)
    x, y, z = points.T
    d1 = np.linalg.norm(points, axis=1)
    k = xi * d1 + z
    d2 = np.sqrt(x * x + y * y + k * k)
    den = a * d2 + (1 - a) * k
    w1 = (1 - a) / a if a > 0.5 else a / (1 - a)
    w2 = (w1 + xi) / np.sqrt(2 * w1 * xi + xi * xi + 1)
    valid = (z > -w2 * d1) & (np.abs(den) > 1e-12) & np.isfinite(points).all(axis=1)
    uv = np.full((len(points), 2), np.nan)
    uv[valid] = np.stack([fx * x[valid] / den[valid] + cx, fy * y[valid] / den[valid] + cy], axis=1)
    return uv, valid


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


def pose_matrix(xyz_xyzw):
    p = np.asarray(xyz_xyzw, dtype=float)
    if p.shape != (7,) or not np.isfinite(p).all() or abs(np.linalg.norm(p[3:]) - 1) > 1e-3:
        raise ValueError("expected finite xyz+unit quaternion xyzw")
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(p[3:]).as_matrix()
    t[:3, 3] = p[:3]
    return t


def epipolar_angle(ray1, ray2, rotation_1_from_2, translation_1_from_2):
    """Symmetric angular distance to epipolar planes; accepts wide-FOV rays."""
    a = np.asarray(ray1, dtype=float)
    b = np.asarray(ray2, dtype=float) @ np.asarray(rotation_1_from_2).T
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    t = np.asarray(translation_1_from_2, dtype=float)
    n1 = np.cross(np.broadcast_to(t, a.shape), a)
    n2 = np.cross(np.broadcast_to(t, b.shape), b)
    num = np.abs(np.sum(n1 * b, axis=1))
    s1 = num / np.maximum(np.linalg.norm(n1, axis=1), 1e-15)
    s2 = num / np.maximum(np.linalg.norm(n2, axis=1), 1e-15)
    return (np.arcsin(np.clip(s1, 0, 1)) + np.arcsin(np.clip(s2, 0, 1))) / 2


def cosmos_camera_deltas(actions):
    """Candidate: conjugate the existing 20D local-FLU actions into optical axes.

    No absolute anchors, head poses, images, or per-episode calibration inputs.
    Does not provide relative placement between independently anchored cameras.
    """
    a = np.asarray(actions, dtype=float)
    if a.ndim != 2 or a.shape[1] != 20 or not np.isfinite(a).all():
        raise ValueError("expected finite Cosmos Finger 20D actions")
    optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    out = np.broadcast_to(np.eye(4), (len(a), 2, 4, 4)).copy()
    for side, offset in enumerate([0, 10]):
        first = a[:, offset + 3 : offset + 6].copy()
        second = a[:, offset + 6 : offset + 9].copy()
        n = np.linalg.norm(first, axis=1, keepdims=True)
        if np.any(n < 1e-8):
            raise ValueError("degenerate rot6d first axis")
        first /= n
        second -= (first * second).sum(axis=1, keepdims=True) * first
        n = np.linalg.norm(second, axis=1, keepdims=True)
        if np.any(n < 1e-8):
            raise ValueError("degenerate rot6d second axis")
        second /= n
        rotation = np.stack([first, second, np.cross(first, second)], axis=-1)
        out[:, side, :3, :3] = optical.T @ rotation @ optical
        out[:, side, :3, 3] = a[:, offset : offset + 3] @ optical
    return out, a[:, [9, 19]].copy()
