"""Select synchronized initial RGB and state before starting either simulator."""

import subprocess
from pathlib import Path

import numpy as np

from .adapter import CAMERAS, compose_tianji_mosaic, initialized, proprioception
from .bridge import observation_hashes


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
            rgb = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-threads",
                    "1",
                    "-ss",
                    f"{start + index / 10:.9f}",
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0",
                    "-frames:v",
                    "1",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ]
            )
            yield np.frombuffer(rgb, np.uint8).reshape(540, 960, 3)

    index, frame, state = prepare_initial(state_at, views_at)
    with Path(output).open("xb") as stream:
        np.savez(stream, frame=frame, state=state)
    return dict(initial_npz=str(output), frame_index=index, **observation_hashes(frame, state))
