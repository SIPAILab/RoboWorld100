"""Tianji sensor and absolute-command interface at 10 Hz."""

import hashlib
from pathlib import Path

import numpy as np

from roboworld100.data.adapters.lerobot import video_frames
from roboworld100.data.contracts import VIEW_NAMES, compose_mosaic, tianji_action_16d

CAMERAS = VIEW_NAMES["tianji"]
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


def frame_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def observation_hashes(frame, state):
    return dict(rgb_sha256=frame_hash(frame), state_sha256=frame_hash(state))


def horizons(total_steps, chunk=25):
    if total_steps < 1 or not 1 <= chunk <= 32:
        raise ValueError("Expected positive rollout length and a 1..32 step chunk")
    return [min(chunk, total_steps - i) for i in range(0, total_steps, chunk)]


def prepare_initial(read_state, read_views):
    """Inspect state 1 only when state 0 is uninitialized. Fetch RGB once."""
    for index in (0, 1):
        state = proprioception(read_state(index))
        if initialized(state):
            return index, compose_tianji_mosaic(*read_views(index)), state
    raise ValueError("Neither frame 0 nor frame 1 has two initialized arms")


def prepare_episode(parquet, episode_index, videos, output):
    """videos maps each camera to (local file, episode start time in seconds)."""
    import pyarrow.parquet as pq

    def state_at(index):
        table = pq.read_table(
            parquet,
            columns=["observation.state"],
            filters=[("episode_index", "=", episode_index), ("frame_index", "=", index)],
        )
        if len(table) != 1:
            raise ValueError(f"Missing or ambiguous state at frame {index}")
        return table["observation.state"][0].as_py()

    def views_at(index):
        for camera in CAMERAS:
            path, start = videos[camera]
            with video_frames(Path(path), start + index / 10, 1, (960, 540), scale=None) as frames:
                yield from frames

    index, frame, state = prepare_initial(state_at, views_at)
    with Path(output).open("xb") as stream:
        np.savez(stream, frame=frame, state=state)
    return dict(initial_npz=str(output), frame_index=index, **observation_hashes(frame, state))


def initial_state(raw):
    state = np.asarray(raw, dtype=np.float32)
    if state.shape != (16,) or not np.isfinite(state).all() or not initialized(state):
        raise ValueError("Expected initialized 16D proprioception")
    return state.copy()
