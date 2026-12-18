"""Canonical raw actions and RGB access; never change the selected frame timeline."""

from pathlib import Path

import numpy as np

from roboworld100.data.contracts import resize_canvas as cosmos_canvas


def actions(row, task):
    path = Path(row["episode_path"])
    sidecar = path.with_suffix(".actions.npy")
    if sidecar.exists():
        array = np.load(sidecar, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as archive:
            array = archive["actions"]
    if array.shape != (row["frames"] - 1, task["action_dim"]) or not np.isfinite(array).all():
        raise ValueError(f"action geometry mismatch: {path}")
    return array


def video_window(row, task, start, stop):
    path = Path(row["episode_path"])
    sidecar = path.with_suffix(".video.npy")
    if sidecar.exists():
        source = np.load(sidecar, mmap_mode="r", allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as archive:
            source = archive["video"]
    if len(source) != row["frames"]:
        raise ValueError("RGB timeline changed")
    return cosmos_canvas(source[start:stop].copy(), *task["resolution"])
