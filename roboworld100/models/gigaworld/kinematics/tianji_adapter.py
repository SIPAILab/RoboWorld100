"""Cosmos-aligned transitions -> absolute nominal EE poses -> RGB controls.

Inputs to FK are unnormalized radians. Position/gripper statistics are fitted
only on the frozen Cosmos training split, separately for each robot/task.
"""

import numpy as np

from .flexiv_control import render_frame
from .kinematics import PiperFK, UrdfFK, joint_array, matrix_to_wxyz

TIANJI_INDICES = [0, 1, 2, 3, 4, 5, 6, 28, 7, 8, 9, 10, 11, 12, 13, 29]
PROFILES = {
    "aloha": dict(width=14, height=544, fps=30, source="observation.state", alignment="next_state"),
    "tianji": dict(
        width=16,
        height=352,
        fps=10,
        source="action",
        alignment="current_command_t_conditions_video_transition_t_to_t_plus_1",
    ),
}


def select_cosmos_actions(robot, action, state):
    if robot == "aloha":
        return joint_array(state, 14)[1:].astype(np.float32)
    if robot == "tianji":
        return joint_array(action, 30)[:-1, TIANJI_INDICES].astype(np.float32)
    raise ValueError("unknown robot")


def validate_cosmos_episode(robot, actions, meta):
    if robot not in PROFILES:
        raise ValueError("unknown robot")
    p = PROFILES[robot]
    a = joint_array(actions, p["width"])
    if (
        meta.get("action_source") != p["source"]
        or meta.get("action_alignment") != p["alignment"]
        or meta.get("fps") != p["fps"]
        or meta.get("frames") != len(a) + 1
        or meta.get("action_shape") != list(a.shape)
        or meta.get("video_shape") != [len(a) + 1, p["height"], 640, 3]
    ):
        raise ValueError("Cosmos source/alignment/geometry contract mismatch")
    return a


def control_indices(transition_count, start=0, frames=None):
    frames = transition_count - start + 1 if frames is None else frames
    if transition_count < 1 or start < 0 or frames < 2 or start + frames - 1 > transition_count:
        raise ValueError("control window is outside transition sequence")
    return np.r_[start, np.arange(start, start + frames - 1)]


def to_eepose(robot, actions, urdf=None, dh_version=1):
    if robot not in PROFILES:
        raise ValueError("unknown robot")
    a = joint_array(actions, PROFILES[robot]["width"])
    poses = []
    for side in range(2):
        if robot == "aloha":
            q = a[:, side * 7 : side * 7 + 6]
            gripper = a[:, side * 7 + 6]
            fk = PiperFK(dh_version)
        else:
            if urdf is None:
                raise ValueError("Tianji URDF required")
            arm = "L" if side == 0 else "R"
            fk = UrdfFK(
                urdf, "robot_stand", "Link7_" + arm, [f"Joint{i}_{arm}" for i in range(1, 8)]
            )
            q = a[:, side * 8 : side * 8 + 7]
            gripper = a[:, side * 8 + 7]
        t = fk.forward(q)
        poses.append(
            np.concatenate([t[:, :3, 3], matrix_to_wxyz(t[:, :3, :3]), gripper[:, None]], axis=1)
        )
    return np.concatenate(poses, axis=1)


def control_frame(pose, stats, height, width=640):
    import cv2

    if height % 16 or width % 16:
        raise ValueError("dimensions must be divisible by 16")
    frame = render_frame(pose, stats)
    return (
        frame
        if (height, width) == (256, 640)
        else cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    )
