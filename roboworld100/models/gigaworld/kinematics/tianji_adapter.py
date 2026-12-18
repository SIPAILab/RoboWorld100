"""Cosmos-aligned transitions -> absolute nominal EE poses -> RGB controls.

Inputs to FK are unnormalized radians. Position/gripper statistics are fitted
only on the frozen Cosmos training split, separately for each robot/task.
"""

import numpy as np

from .flexiv_control import render_frame
from .kinematics import PiperFK, UrdfFK, joint_array, matrix_to_wxyz

WIDTHS = {"aloha": 14, "tianji": 16}


def to_eepose(robot, actions, urdf=None, dh_version=1):
    if robot not in WIDTHS:
        raise ValueError("unknown robot")
    a = joint_array(actions, WIDTHS[robot])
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
