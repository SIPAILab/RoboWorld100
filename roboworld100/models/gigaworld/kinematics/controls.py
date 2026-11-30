"""Versioned candidates shared by training-cache and complete-rollout callers.

Only the unchanged original Cosmos action stream is an input. No images,
future measured poses, camera-to-head anchors or inferred hand joints enter.
"""

import copy
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from . import finger_optical, flexiv_control, legacy_codec
from .candidate_fk import CandidateAlohaFK
from .simulator_fk import SimulatorFK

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


def fit_aloha_stats(records):
    rows = list(records)
    if not rows or any(r.get("role") != "training" for r in rows):
        raise ValueError("only nonempty training records may fit candidate statistics")
    result = flexiv_control.fit_stats([aloha_poses(r["actions"]) for r in rows])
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
    rows = list(records)
    if not rows or any(r.get("role") != "training" for r in rows):
        raise ValueError("only nonempty training records may fit candidate statistics")
    result = flexiv_control.fit_stats([simulator_poses(r["actions"]) for r in rows])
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


def umi_sequence(actions):
    a = np.asarray(actions, dtype=float)
    if a.ndim != 2 or a.shape[1] != 10 or not len(a) or not np.isfinite(a).all():
        raise ValueError("nonempty finite original Cosmos UMI10 actions required")
    rotations = legacy_codec.rotation_from_6d(a[:, 3:9])
    current = np.eye(4)
    poses = np.empty((len(a), 1, 4, 4))
    for i in range(len(a)):
        delta = np.eye(4)
        delta[:3, :3], delta[:3, 3] = rotations[i], a[i, :3]
        current = current @ delta
        poses[i, 0] = current
    return dict(profile="umi", roles=["wrist"], poses=poses, grippers=a[:, 9:10].copy())


def fit_umi_stats(records):
    rows = list(records)
    if not rows or any(r.get("role") != "training" for r in rows):
        raise ValueError("only nonempty training records may fit candidate statistics")
    stats = legacy_codec.fit_stats([umi_sequence(r["actions"]) for r in rows])
    stats.update(adapter_variant=VERSIONS["umi"], fit_source="training_only")
    return stats


class CandidateControl:
    def __init__(self, profile, actions, stats, calibration=None):
        if profile not in VERSIONS:
            raise ValueError(
                "unsupported profile; this adapter handles Aloha, Finger, UMI and Simulator"
            )
        self.profile = profile
        self.version = VERSIONS[profile]
        self.height, self.width, self.fps = {
            "aloha": (544, 640, 30),
            "finger": (528, 640, 15),
            "umi": (224, 224, 15),
            "simulator": (544, 640, 25),
        }[profile]
        self.raw_actions = np.asarray(actions).copy()
        self.raw_actions.setflags(write=False)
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
            self.sequence = umi_sequence(actions)
            self.stats = copy.deepcopy(stats)
            center, scale = np.asarray(stats["center"]), np.asarray(stats["scale"])
            if (
                center.shape != (4,)
                or scale.shape != (4,)
                or np.any(scale <= 0)
                or not np.isfinite(center).all()
                or not np.isfinite(scale).all()
            ):
                raise ValueError("invalid UMI normalization")
        else:
            if calibration is None or len(calibration) != 2:
                raise ValueError("two ordered recorded Finger camera calibrations required")
            for i, c in enumerate(calibration):
                expected = f"/robot{i + 1}/sensor/camera0/camera_info"
                if c.get("topic") != expected:
                    raise ValueError("camera order must be robot1, then robot2")
                if c.get("model") != "ds" or (c.get("width"), c.get("height")) != (1600, 1300):
                    raise ValueError("recorded Finger optical camera model/geometry mismatch")
            self.calibration = copy.deepcopy(calibration)
            self.sequence, self.stats = finger_optical.prepare(actions, stats)
            # Fail before training if the supplied camera has invalid rays.
            for c in self.calibration:
                finger_optical.ds_rays(
                    self.height * 2 // 5,
                    self.width // 2,
                    c["height"],
                    c["width"],
                    tuple(c["parameters"]),
                )

    def indices(self, start=0, frames=None):
        # Preserve the accepted existing first-control-repeat convention.
        return legacy_codec.transition_indices(len(self.raw_actions), start, frames)

    def frame(self, transition):
        if not isinstance(transition, (int, np.integer)) or not 0 <= transition < len(
            self.raw_actions
        ):
            raise ValueError("transition outside original action stream")
        if self.profile in ("aloha", "simulator"):
            import cv2

            raw = flexiv_control.render_frame(self.sequence[transition], self.stats)
            return cv2.resize(raw, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        if self.profile == "umi":
            values = legacy_codec.scalar_values(self.sequence)[transition]
            z = (values - np.asarray(self.stats["center"])) / np.asarray(self.stats["scale"])
            h, w = self.height, self.width
            rh = h * 2 // 5
            direction = legacy_codec.rays(rh, w) @ self.sequence["poses"][transition, 0, :3, :3].T
            frame = np.empty((h, w, 3), dtype=np.uint8)
            frame[:rh] = np.rint(np.clip((direction + 1) * 127.5, 0, 255)).astype(np.uint8)
            frame[rh : rh * 2] = legacy_codec.rgb_scalar(np.cross(z[:3], direction))
            pos_end = rh * 2 + max(4, h // 20)
            frame[rh * 2 : pos_end] = legacy_codec.rgb_scalar(z[:3])
            frame[pos_end:] = legacy_codec.rgb_scalar(z[3])
            return frame
        return finger_optical.render_frame(
            self.sequence,
            transition,
            self.stats,
            "optical_ds",
            self.calibration,
            self.height,
            self.width,
        )

    def frames(self, start=0, count=None):
        """Training passes start/count=33; full rollout omits both arguments."""
        return (self.frame(int(i)) for i in self.indices(start, count))

    def provenance(self):
        return dict(
            profile=self.profile,
            adapter_variant=self.version,
            resolution_wh=[self.width, self.height],
            fps=self.fps,
            original_actions_unchanged=True,
            extra_conditioning=[],
            rgb_control_layout="unchanged custom layout",
            physical_calibration_claimed=False,
            first_control="repeat first transition in the requested window",
            training_frames=33,
            training_transitions=32,
            stats_sha256=flexiv_control.stats_digest(self.stats),
            calibration_sha256=flexiv_control.stats_digest(self.calibration)
            if self.profile == "finger"
            else None,
        )
