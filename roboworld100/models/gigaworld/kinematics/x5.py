"""Pinned X5 kinematics with separate URDFs and joint conventions."""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class _X5FK:
    joint_signs = np.ones(6)

    def __init__(self):
        path = Path(__file__).with_name("vendor") / self.urdf
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.urdf_sha256:
            raise ValueError("pinned X5 URDF changed")
        tree = ET.parse(path).getroot()
        self.chain = []
        parent = "base_link"
        for i in range(1, 7):
            joint = tree.find(f"joint[@name='joint{i}']")
            if joint.find("parent").get("link") != parent:
                raise ValueError("broken X5 joint chain")
            parent = joint.find("child").get("link")
            origin = joint.find("origin")
            matrix = np.eye(4)
            matrix[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            matrix[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy"), sep=" ")
            ).as_matrix()
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self.chain.append((matrix, axis / np.linalg.norm(axis)))
        if parent != "link6":
            raise ValueError("expected X5 link6 tip")

    def forward(self, values):
        q = np.asarray(values, float)
        if q.ndim != 2 or q.shape[1] != 6 or not len(q) or not np.isfinite(q).all():
            raise ValueError("finite nonempty [T,6] X5 joints required")
        q = q * self.joint_signs
        transforms = np.tile(np.eye(4), (len(q), 1, 1))
        for i, (origin, axis) in enumerate(self.chain):
            motion = np.tile(np.eye(4), (len(q), 1, 1))
            motion[:, :3, :3] = Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
            transforms = transforms @ origin @ motion
        return transforms

    def convert_actions(self, actions):
        a = np.asarray(actions)
        if a.ndim != 2 or a.shape[1] != 14 or not len(a) or not np.isfinite(a).all():
            raise ValueError("finite nonempty [T,14] original Cosmos X5 actions required")
        return dict(
            left_link6=self.forward(a[:, :6]),
            right_link6=self.forward(a[:, 7:13]),
            grippers=a[:, [6, 13]].copy(),
        )


class SimulatorFK(_X5FK):
    """RoboDojo X5 in canonical recorded coordinates."""

    urdf = "simulator_x5.urdf"
    urdf_sha256 = "a31a0d3a957196ea42d216036db2fffdf7678f4f36f65f90a0b69c58daa8d7d0"


class CandidateAlohaFK(_X5FK):
    """Estimated ARX geometry, with unverified hardware identity."""

    urdf = "arx_x5.urdf"
    urdf_sha256 = "b74c5fcf81901767fad33906852ae3400fad739270bd004653110577be11a08d"
    joint_signs = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0])

    def convert_actions(self, actions):
        converted = super().convert_actions(actions)
        return dict(
            **converted,
            cosmos_actions=np.asarray(actions).copy(),
            provenance=dict(
                status="estimated_candidate",
                model="arx_x5_candidate",
                joint_signs=self.joint_signs.tolist(),
                length_unit="m",
                base_frame="base_link",
                tip_frame="link6",
                urdf_sha256=self.urdf_sha256,
                source="real-stanford/arx5-sdk@a8890c9bae94464abd1cb7c5e4da7c4a62104a3a",
                physical_device_verified=False,
                full_rig_calibrated=False,
                tip_is_calibrated_tcp=False,
                raw_action_representation_unchanged=True,
            ),
        )
