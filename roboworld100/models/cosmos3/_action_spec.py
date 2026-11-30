# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from cosmos_framework.data.vfm.action.action_spec import (
    ActionSpec,
    DimType,
    Gripper,
    Joint,
    Pos,
    Rot,
    build_action_spec,
)


def _bimanual_action_spec() -> ActionSpec:
    return build_action_spec(
        Pos(prefix="left"),
        Rot("rot6d", prefix="left"),
        Gripper(prefix="left"),
        Pos(prefix="right"),
        Rot("rot6d", prefix="right"),
        Gripper(prefix="right"),
    )


def _aloha_bimanual_action_spec() -> ActionSpec:
    """Return Aloha's native 14D absolute joint-position action layout."""
    return build_action_spec(
        Joint(n=6, label="joint", prefix="left"),
        Gripper(prefix="left"),
        Joint(n=6, label="joint", prefix="right"),
        Gripper(prefix="right"),
    )


def _astribot_full_body_action_spec() -> ActionSpec:
    """Native 25D measured-state layout, with absolute coordinates unchanged.

    All non-gripper axes use frame differences for idle detection, including
    chassis translation; these are absolute states, not relative pose deltas.
    """
    names = [
        "chassis_x",
        "chassis_y",
        "chassis_yaw",
        "torso_lift",
        "torso_pitch",
        "torso_roll",
        "torso_yaw",
        *[f"left_arm_joint_{i}" for i in range(1, 8)],
        "left_gripper",
        *[f"right_arm_joint_{i}" for i in range(1, 8)],
        "right_gripper",
        "head_pan",
        "head_tilt",
    ]
    types = [DimType.JOINT] * 25
    types[14] = types[22] = DimType.GRIPPER
    return ActionSpec(names=names, types=types)


def _tianji_bimanual_action_spec() -> ActionSpec:
    """Return Tianji's official 16D joint/gripper action layout.

    Layout: left joints 0..6, left gripper, right joints 0..6, right gripper.
    """
    return build_action_spec(
        Joint(n=7, label="joint", prefix="left"),
        Gripper(prefix="left"),
        Joint(n=7, label="joint", prefix="right"),
        Gripper(prefix="right"),
    )


def _flexiv_relative_pose_action_spec() -> ActionSpec:
    """Return Flexiv's 16D local-delta-pose and absolute-gripper layout."""
    return build_action_spec(
        Pos(prefix="left"),
        Rot("quat_wxyz", prefix="left"),
        Gripper(prefix="left"),
        Pos(prefix="right"),
        Rot("quat_wxyz", prefix="right"),
        Gripper(prefix="right"),
    )


def das_ego_action_spec() -> ActionSpec:
    """Return the 57D DAS-Ego action layout.

    Layout:
        camera pose(9), right wrist pose(9), right fingertips xyz(15),
        left wrist pose(9), left fingertips xyz(15).
    """
    return build_action_spec(
        Pos(prefix="camera"),
        Rot("rot6d", prefix="camera"),
        Pos(prefix="right_wrist"),
        Rot("rot6d", prefix="right_wrist"),
        Pos(dim=15, prefix="right_fingertips"),
        Pos(prefix="left_wrist"),
        Rot("rot6d", prefix="left_wrist"),
        Pos(dim=15, prefix="left_fingertips"),
    )


def _action_spec_from_name(name: str | None) -> ActionSpec:
    normalized = (name or "das_gripper_bimanual").strip().lower().replace("-", "_")
    if normalized in {"das_gripper_bimanual", "das_gripper", "bimanual_gripper"}:
        return _bimanual_action_spec()
    if normalized in {"das_ego_57d", "das_ego", "ego"}:
        return das_ego_action_spec()
    if normalized in {"aloha_bimanual_joint", "aloha", "aloha_14d"}:
        return _aloha_bimanual_action_spec()
    if normalized in {"astribot_full_body_joint", "astribot", "astribot_25d"}:
        return _astribot_full_body_action_spec()
    if normalized in {"tianji_bimanual_joint", "tianji", "tianji_16d"}:
        return _tianji_bimanual_action_spec()
    if normalized in {"flexiv_relative_pose16", "flexiv_relpose16", "flexiv_16d"}:
        return _flexiv_relative_pose_action_spec()
    raise ValueError(
        "Unknown action spec {!r}; expected das_gripper_bimanual, das_ego_57d, "
        "aloha_bimanual_joint, tianji_bimanual_joint, flexiv_relative_pose16, or astribot_full_body_joint".format(
            name
        )
    )


def _umi_action_spec() -> ActionSpec:
    return build_action_spec(Pos(), Rot("rot6d"), Gripper())
