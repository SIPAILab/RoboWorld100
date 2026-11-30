"""RoboDojo X5 base-frame FK; canonical recorded joints, no real-Aloha fit.

The readable simulation configuration matches the recording provenance, but
the recording did not pin the URDF asset hash. link6 is not a calibrated TCP.
"""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class SimulatorFK:
    urdf_sha256 = "a31a0d3a957196ea42d216036db2fffdf7678f4f36f65f90a0b69c58daa8d7d0"

    def __init__(self):
        path = Path(__file__).with_name("vendor") / "simulator_x5.urdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.urdf_sha256:
            raise ValueError("pinned simulator URDF changed")
        tree = ET.parse(path).getroot()
        self.chain = []
        parent = "base_link"
        for i in range(1, 7):
            joint = tree.find(f"joint[@name='joint{i}']")
            assert joint.find("parent").get("link") == parent
            parent = joint.find("child").get("link")
            origin = joint.find("origin")
            matrix = np.eye(4)
            matrix[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            matrix[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy"), sep=" ")
            ).as_matrix()
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self.chain.append((matrix, axis / np.linalg.norm(axis)))
        assert parent == "link6"

    def forward(self, values):
        q = np.asarray(values, float)
        if q.ndim != 2 or q.shape[1] != 6 or not len(q) or not np.isfinite(q).all():
            raise ValueError("finite nonempty [T,6] simulator joints required")
        transforms = np.tile(np.eye(4), (len(q), 1, 1))
        for i, (origin, axis) in enumerate(self.chain):
            motion = np.tile(np.eye(4), (len(q), 1, 1))
            motion[:, :3, :3] = Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
            transforms = transforms @ origin @ motion
        return transforms

    def convert_actions(self, actions):
        a = np.asarray(actions)
        if a.ndim != 2 or a.shape[1] != 14 or not len(a) or not np.isfinite(a).all():
            raise ValueError("finite nonempty [T,14] original Cosmos simulator actions required")
        return dict(
            left_link6=self.forward(a[:, :6]),
            right_link6=self.forward(a[:, 7:13]),
            grippers=a[:, [6, 13]].copy(),
        )
