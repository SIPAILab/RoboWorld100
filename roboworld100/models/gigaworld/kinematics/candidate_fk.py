"""Estimated Aloha kinematics candidate, isolated from all existing training runs.

ARX X5 is a geometry hypothesis, not a verified hardware identity. The observed
joint convention is tested against RGB; raw Cosmos action arrays remain intact.
"""

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class CandidateAlohaFK:
    urdf_sha256 = "b74c5fcf81901767fad33906852ae3400fad739270bd004653110577be11a08d"
    joint_signs = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0])

    def __init__(self):
        path = Path(__file__).with_name("vendor") / "arx_x5.urdf"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.urdf_sha256:
            raise ValueError("pinned candidate URDF changed")
        tree = ET.parse(path).getroot()
        self.chain = []
        for i in range(1, 7):
            joint = tree.find(f"joint[@name='joint{i}']")
            origin = joint.find("origin")
            matrix = np.eye(4)
            matrix[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            matrix[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy"), sep=" ")
            ).as_matrix()
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self.chain.append((matrix, axis / np.linalg.norm(axis)))

    def forward(self, values):
        raw = np.asarray(values, float)
        if raw.ndim != 2 or raw.shape[1] != 6 or not len(raw) or not np.isfinite(raw).all():
            raise ValueError("finite nonempty [T,6] raw joint angles required")
        q = raw * self.joint_signs
        transforms = np.tile(np.eye(4), (len(q), 1, 1))
        for i, (origin, axis) in enumerate(self.chain):
            motion = np.tile(np.eye(4), (len(q), 1, 1))
            motion[:, :3, :3] = Rotation.from_rotvec(q[:, i, None] * axis).as_matrix()
            transforms = transforms @ origin @ motion
        return transforms

    def convert_actions(self, actions):
        raw = np.asarray(actions)
        if raw.ndim != 2 or raw.shape[1] != 14 or not len(raw) or not np.isfinite(raw).all():
            raise ValueError("finite nonempty [T,14] unnormalized Cosmos actions required")
        return dict(
            cosmos_actions=raw.copy(),
            left_link6=self.forward(raw[:, :6]),
            right_link6=self.forward(raw[:, 7:13]),
            grippers=raw[:, [6, 13]].copy(),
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
