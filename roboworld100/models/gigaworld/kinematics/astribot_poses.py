"""Frozen recording-convention FK, extended with nominal head and body poses.

No pose from the current recording is used. The previously identified arm/
torso geometry is frozen; head_link_2 is a nominal link, not a calibrated
optical camera frame. All four torso inputs are revolute joint radians,
including column 3 misleadingly named 'torso_lift' by the old exporter.
"""

import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class AstribotFK:
    def __init__(self, model_path=None):
        path = Path(model_path) if model_path else Path(__file__).with_name("fk_model.json")
        self.model = json.loads(path.read_text())
        self.chains = {
            side: [
                (np.asarray(j["origin"], dtype=np.float64), j["state_index"], np.asarray(j["axis"]))
                for j in self.model["chains"][side]
            ]
            for side in ["left", "right"]
        }

    def forward(self, state):
        q = np.asarray(state, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 25 or not np.isfinite(q).all():
            raise ValueError("state must be finite [N,25]")
        n = len(q)
        base = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        c = np.cos(q[:, 2])
        s = np.sin(q[:, 2])
        base[:, 0, 0] = c
        base[:, 0, 1] = -s
        base[:, 1, 0] = s
        base[:, 1, 1] = c
        base[:, :2, 3] = q[:, :2]
        poses = []
        for side in ["left", "right"]:
            out = base.copy()
            for origin, index, axis in self.chains[side]:
                out = out @ origin
                if index is not None:
                    # Rodrigues formula, independent of the fitting implementation.
                    x, y, z = axis
                    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
                    a = q[:, index]
                    rot = (
                        np.eye(3)
                        + np.sin(a)[:, None, None] * k
                        + (1 - np.cos(a))[:, None, None] * (k @ k)
                    )
                    out[:, :3, :3] = out[:, :3, :3] @ rot
            poses.append(out)
        return np.stack(poses, axis=1)


@lru_cache(maxsize=1)
def model():
    return AstribotFK()


@lru_cache(maxsize=1)
def head_chain():
    root = ET.parse(Path(__file__).with_name("astribot.urdf")).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    chain = []
    for name, index in [
        ("astribot_head_fixed_joint", None),
        ("astribot_head_joint_1", 23),
        ("astribot_head_joint_2", 24),
    ]:
        j = joints[name]
        origin = j.find("origin")
        t = np.eye(4)
        t[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        t[:3, :3] = Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        ).as_matrix()
        axis = None if index is None else np.fromstring(j.find("axis").get("xyz"), sep=" ")
        if index is not None:
            assert j.get("type") == "revolute"
            np.testing.assert_allclose(np.linalg.norm(axis), 1.0)
        chain.append((t, index, axis))
    return chain


def sequence(actions):
    q = np.asarray(actions, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 25 or len(q) < 1 or not np.isfinite(q).all():
        raise ValueError("nonempty finite raw [T,25] Cosmos next-state required")
    arms = model().forward(q)
    base = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    base[:, :2, 3] = q[:, :2]
    # Explicit [N,1] also supports SciPy's newer Array API Euler backend.
    base[:, :3, :3] = Rotation.from_euler("z", q[:, 2:3]).as_matrix()
    torso = base.copy()
    # First five links are shared by both arms, ending at torso_end_effector.
    for origin, index, axis in model().chains["left"][:5]:
        torso = torso @ origin
        if index is not None:
            torso[:, :3, :3] = (
                torso[:, :3, :3] @ Rotation.from_rotvec(q[:, index, None] * axis).as_matrix()
            )
    head = torso.copy()
    for origin, index, axis in head_chain():
        head = head @ origin
        if index is not None:
            head[:, :3, :3] = (
                head[:, :3, :3] @ Rotation.from_rotvec(q[:, index, None] * axis).as_matrix()
            )
    return dict(
        profile="astribot",
        roles=["left", "right", "head", "torso", "chassis"],
        poses=np.concatenate([arms, head[:, None], torso[:, None], base[:, None]], axis=1),
        grippers=q[:, [14, 22]] / 1000.0,
    )
