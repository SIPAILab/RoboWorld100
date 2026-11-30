"""Tianji sensor and absolute-command interface at 10 Hz."""

import numpy as np

from roboworld100.data.contracts import compose_mosaic, tianji_action_16d

CAMERAS = ("left_eye", "right_eye", "left_wrist", "right_wrist")
FRAME_SHAPE = (352, 640, 3)


def compose_tianji_mosaic(*views):
    if len(views) != 4 or any(v.shape != (540, 960, 3) for v in views):
        raise ValueError("Expected four 540x960 RGB cameras in eye/eye/wrist/wrist order")
    return compose_mosaic("tianji", *views)


def validate_frame(frame):
    if frame.shape != FRAME_SHAPE or frame.dtype != np.uint8:
        raise ValueError("Expected one uint8 Tianji mosaic")
    return frame


def proprioception(raw):
    state = np.asarray(raw, dtype=np.float32)
    if state.shape == (30,):
        state = tianji_action_16d(state[None])[0]
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite 16D state or native 30D observation")
    return state.copy()


def initialized(state):
    return min(np.linalg.norm(state[:7]), np.linalg.norm(state[8:15])) > 1e-4


def policy_wrist_views(frame):
    wrists = validate_frame(frame)[182:350]
    return {
        name: np.pad(view, ((0, 12), (0, 0), (0, 0)), mode="edge")
        for name, view in zip(CAMERAS[2:], np.split(wrists, 2, axis=1))
    }


def validate_actions(actions, horizon):
    commands = np.array(actions, dtype=np.float32, copy=True)
    if commands.shape != (horizon, 16) or not np.isfinite(commands).all():
        raise ValueError(f"Expected {horizon} finite absolute Tianji commands")
    return commands
