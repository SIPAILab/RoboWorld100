"""Nominal FK only: Piper base->link6; Tianji robot_stand->Link7_L/R."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .vendor.piper_fk_official import C_PiperForwardKinematics


def joint_array(value, width):
    q = np.asarray(value, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != width or not len(q) or not np.isfinite(q).all():
        raise ValueError(f"nonempty finite [T,{width}] radians required")
    return q


def axis_rotation(axis, angles):
    axis = np.asarray(axis, dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0:
        raise ValueError("invalid joint axis")
    x, y, z = axis / np.linalg.norm(axis)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    outer = np.outer([x, y, z], [x, y, z])
    c = np.cos(angles)[..., None, None]
    s = np.sin(angles)[..., None, None]
    return c * np.eye(3) + (1 - c) * outer + s * cross


class PiperFK:
    def __init__(self, dh_version=1):
        if dh_version not in (0, 1):
            raise ValueError("DH version must be 0 or 1")
        self.sdk = C_PiperForwardKinematics(dh_version)

    def forward(self, value):
        q = joint_array(value, 6)
        sdk = self.sdk
        t = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        for i in range(6):
            c, s = np.cos(q[:, i] + sdk._theta[i]), np.sin(q[:, i] + sdk._theta[i])
            ca, sa = np.cos(sdk._alpha[i]), np.sin(sdk._alpha[i])
            a, d = sdk._a[i] / 1000, sdk._d[i] / 1000
            link = np.broadcast_to(np.eye(4), t.shape).copy()
            link[:, 0, :] = np.stack([c, -s, np.zeros_like(c), np.full_like(c, a)], axis=-1)
            link[:, 1, :] = np.stack(
                [s * ca, c * ca, np.full_like(c, -sa), np.full_like(c, -sa * d)], axis=-1
            )
            link[:, 2, :] = np.stack(
                [s * sa, c * sa, np.full_like(c, ca), np.full_like(c, ca * d)], axis=-1
            )
            t = t @ link
        return t


class UrdfFK:
    def __init__(self, path, base, tip, joint_names):
        tree = ET.parse(Path(path)).getroot()
        by_child = {j.find("child").get("link"): j for j in tree.findall("joint")}
        chain = []
        seen = set()
        link = tip
        while link != base:
            if link in seen or link not in by_child:
                raise ValueError("invalid URDF chain")
            seen.add(link)
            joint = by_child[link]
            chain.append(joint)
            link = joint.find("parent").get("link")
        self.names = list(joint_names)
        self.chain = []
        active = []
        for joint in reversed(chain):
            kind = joint.get("type")
            if kind not in ("fixed", "revolute", "continuous"):
                raise ValueError("unsupported joint type")
            origin = joint.find("origin")
            t = np.eye(4)
            if origin is not None:
                xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite(np.r_[xyz, rpy]).all():
                    raise ValueError("invalid origin")
                t[:3, 3] = xyz
                t[:3, :3] = (
                    axis_rotation([0, 0, 1], rpy[2])
                    @ axis_rotation([0, 1, 0], rpy[1])
                    @ axis_rotation([1, 0, 0], rpy[0])
                )
            index = None
            axis = None
            if kind != "fixed":
                name = joint.get("name")
                active.append(name)
                if name not in self.names:
                    raise ValueError("unmapped active joint " + name)
                index = self.names.index(name)
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                axis_rotation(axis, np.array(0.0))
            self.chain.append((t, index, axis))
        if active != self.names or len(set(self.names)) != len(self.names):
            raise ValueError("joint order does not match base-to-tip chain")

    def forward(self, value):
        q = joint_array(value, len(self.names))
        t = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        for origin, index, axis in self.chain:
            t = t @ origin
            if index is not None:
                motion = np.broadcast_to(np.eye(4), t.shape).copy()
                motion[:, :3, :3] = axis_rotation(axis, q[:, index])
                t = t @ motion
        return t


def matrix_to_wxyz(r):
    """Stable at 180 degrees; q and -q produce identical control directions."""
    r = np.asarray(r)
    out = []
    for m in r:
        k = (
            np.array(
                [
                    [
                        m[0, 0] - m[1, 1] - m[2, 2],
                        m[0, 1] + m[1, 0],
                        m[0, 2] + m[2, 0],
                        m[2, 1] - m[1, 2],
                    ],
                    [
                        m[0, 1] + m[1, 0],
                        m[1, 1] - m[0, 0] - m[2, 2],
                        m[1, 2] + m[2, 1],
                        m[0, 2] - m[2, 0],
                    ],
                    [
                        m[0, 2] + m[2, 0],
                        m[1, 2] + m[2, 1],
                        m[2, 2] - m[0, 0] - m[1, 1],
                        m[1, 0] - m[0, 1],
                    ],
                    [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], np.trace(m)],
                ]
            )
            / 3
        )
        q = np.linalg.eigh(k)[1][:, -1][[3, 0, 1, 2]]
        out.append(q if q[0] >= 0 else -q)
    return np.asarray(out)
