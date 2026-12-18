"""Versioned candidates shared by training-cache and complete-rollout callers.

Only the unchanged original Cosmos action stream is an input. No images,
future measured poses, camera-to-head anchors or inferred hand joints enter.
"""

import copy
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from . import codec, finger_optical, flexiv_control
from .tianji_adapter import control_frame
from .x5 import CandidateAlohaFK, SimulatorFK

VERSIONS = {
    "aloha": "aloha_arx_candidate_custom_control_v2",
    "finger": "finger_optical_ds_custom_control_v2",
    "umi": "umi_single_relative_custom_control_v1",
    "simulator": "simulator_robodojo_x5_custom_control_v1",
}


@lru_cache(maxsize=1)
def _aloha_fk():
    return CandidateAlohaFK()


def aloha_poses(actions):
    return _dual_poses(_aloha_fk().convert_actions(actions))


@lru_cache(maxsize=1)
def _simulator_fk():
    return SimulatorFK()


def simulator_poses(actions):
    return _dual_poses(_simulator_fk().convert_actions(actions))


def _dual_poses(converted):
    result = []
    for i, name in enumerate(["left_link6", "right_link6"]):
        pose = converted[name]
        xyzw = Rotation.from_matrix(pose[:, :3, :3]).as_quat()
        wxyz = xyzw[:, [3, 0, 1, 2]]
        result.append(
            np.concatenate([pose[:, :3, 3], wxyz, converted["grippers"][:, i : i + 1]], axis=1)
        )
    return np.concatenate(result, axis=1)


def _training_actions(records):
    rows = list(records)
    if not rows or any(r.get("role") != "training" for r in rows):
        raise ValueError("only nonempty training records may fit candidate statistics")
    return (r["actions"] for r in rows)


def fit_aloha_stats(records):
    result = flexiv_control.fit_stats([aloha_poses(a) for a in _training_actions(records)])
    result.update(
        adapter_variant=VERSIONS["aloha"],
        fit_source="training_only",
        kinematics="ARX X5 candidate; base_link -> link6; meters/wxyz",
        urdf_sha256=CandidateAlohaFK.urdf_sha256,
        physical_device_verified=False,
        calibrated_tcp=False,
    )
    return result


def fit_simulator_stats(records):
    result = flexiv_control.fit_stats([simulator_poses(a) for a in _training_actions(records)])
    result.update(
        adapter_variant=VERSIONS["simulator"],
        fit_source="training_only",
        kinematics="RoboDojo X5; base_link -> link6; canonical joints; meters/wxyz",
        urdf_sha256=SimulatorFK.urdf_sha256,
        historical_asset_hash_recorded=False,
        calibrated_tcp=False,
        absolute_world_base_anchors_added=False,
    )
    return result


def fit_umi_stats(records):
    stats = codec.fit_stats([codec.integrate_actions("umi", a) for a in _training_actions(records)])
    stats.update(adapter_variant=VERSIONS["umi"], fit_source="training_only")
    return stats


class CandidateControl:
    def __init__(self, profile, actions, stats, resolution, calibration=None):
        if profile not in VERSIONS:
            raise ValueError(
                "unsupported profile; this adapter handles Aloha, Finger, UMI and Simulator"
            )
        self.profile = profile
        self.version = VERSIONS[profile]
        self.height, self.width = resolution
        self.transitions = len(actions)
        self.camera_rays = None
        if profile in ("aloha", "simulator"):
            fk_type = CandidateAlohaFK if profile == "aloha" else SimulatorFK
            if stats.get("adapter_variant") != self.version:
                raise ValueError(f"{profile} statistics variant must match the FK")
            if stats.get("urdf_sha256") != fk_type.urdf_sha256:
                raise ValueError(f"{profile} statistics have a different FK source")
            self.sequence = (aloha_poses if profile == "aloha" else simulator_poses)(actions)
            self.stats = copy.deepcopy(stats)
        elif profile == "umi":
            if stats.get("adapter_variant") != self.version or stats.get("profile") != "umi":
                raise ValueError("UMI statistics variant mismatch")
            self.sequence = codec.integrate_actions("umi", actions)
            self.stats = copy.deepcopy(stats)
            codec.normalization(stats, 4)
        else:
            if calibration is None or len(calibration) != 2:
                raise ValueError("two ordered recorded Finger camera calibrations required")
            for i, c in enumerate(calibration):
                expected = f"/robot{i + 1}/sensor/camera0/camera_info"
                if c.get("topic") != expected:
                    raise ValueError("camera order must be robot1, then robot2")
                if c.get("model") != "ds" or (c.get("width"), c.get("height")) != (1600, 1300):
                    raise ValueError("recorded Finger optical camera model/geometry mismatch")
            self.sequence, self.stats = finger_optical.prepare(actions, stats)
            self.camera_rays = [
                finger_optical.ds_rays(
                    self.height * 2 // 5,
                    self.width // 2,
                    c["height"],
                    c["width"],
                    tuple(c["parameters"]),
                )
                for c in calibration
            ]

    def frame(self, transition):
        if self.profile in ("aloha", "simulator"):
            return control_frame(self.sequence[transition], self.stats, self.height, self.width)
        return codec.render_frame(
            self.sequence,
            transition,
            self.stats,
            self.height,
            self.width,
            camera_rays=self.camera_rays,
        )

    def frames(self, start=0, count=None):
        """Training passes start/count=33. Full rollout omits both arguments."""
        indices = codec.transition_indices(self.transitions, start, count)
        return (self.frame(int(i)) for i in indices)
