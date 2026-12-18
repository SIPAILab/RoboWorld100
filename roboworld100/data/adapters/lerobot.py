"""LeRobot v3 shared-shard reads using explicit per-camera episode offsets."""

import subprocess
from contextlib import ExitStack, contextmanager

import numpy as np

from ..contracts import compose_mosaic
from .base import Source


def discover_lerobot(root):
    import pyarrow.parquet as pq

    sources = []
    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        columns = [name for name in pq.read_schema(path).names if not name.startswith("stats/")]
        for row in pq.read_table(path, columns=columns).to_pylist():
            source_id = row.get("source_filename") or str(row["episode_index"])
            sources.append(Source(str(source_id), root, row))
    return sorted(sources, key=lambda source: source.record["episode_index"])


def shard(root, kind, row, prefix, suffix):
    chunk = row[f"{prefix}/chunk_index"]
    file = row[f"{prefix}/file_index"]
    return root / kind / f"chunk-{chunk:03d}" / f"file-{file:03d}.{suffix}"


def read_rows(source, columns):
    import pyarrow.parquet as pq

    row = source.record
    path = shard(source.path, "data", row, "data", "parquet")
    table = pq.read_table(
        path,
        columns=["frame_index", *columns],
        filters=[("episode_index", "=", row["episode_index"])],
    )
    if not np.array_equal(table["frame_index"], np.arange(row["length"])):
        raise ValueError("incomplete or out-of-order frames in episode shard")
    return {key: np.asarray(table[key].to_pylist()) for key in columns}


@contextmanager
def video_frames(path, start, length, size, *, scale="lanczos"):
    """Stream a bounded FFmpeg span without retaining full-resolution camera arrays."""
    w, h = size
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "1",
        "-ss",
        f"{start:.9f}",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-frames:v",
        str(length),
        *(["-vf", f"scale={w}:{h}:flags={scale}"] if scale else []),
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:

        def frames():
            for _ in range(length):
                raw = process.stdout.read(w * h * 3)
                if len(raw) != w * h * 3:
                    raise ValueError(f"short video read from {path.name}")
                yield np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            if process.stdout.read(1):
                raise ValueError(f"unexpected frame dimensions in {path.name}")
            if process.wait() != 0:
                raise ValueError(f"video decoder failed for {path.name}")

        try:
            yield frames()
        finally:
            if process.poll() is None:
                process.kill()


def decode_video(path, start, length, size):
    with video_frames(path, start, length, size) as frames:
        return np.stack(list(frames))


def read_lerobot(source, adapter):
    row = source.record
    if row["length"] < 2:
        raise ValueError("an episode needs at least two frames")
    platform = adapter.platform
    columns = {
        "aloha": {"state": "observation.state"},
        "astribot": {"state": "observation.state"},
        "tianji": {"command": "action"},
        "flexiv": {
            "state": "observation.state",
            "command": "action",
            "action_is_valid": "action_is_valid",
        },
        "simulation": {
            "state": "observation.state",
            "command": "action",
            "observed_ns": "source.observation_timestamp_ns",
            "applied_ns": "source.action_applied_timestamp_ns",
        },
        "umi_single": {"pose": "source.tcp_pose", "width": "source.gripper_width"},
    }[platform]
    time_key = "source.episode_timestamp" if platform == "umi_single" else "timestamp"
    rows = read_rows(source, [*columns.values(), time_key])
    result = {key: rows[column] for key, column in columns.items()}
    ts = rows[time_key].reshape(-1)
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("invalid LeRobot timestamps")
    if platform != "umi_single" and not np.allclose(
        np.diff(ts), 1 / adapter.fps, rtol=0, atol=2e-5
    ):
        raise ValueError(f"{platform} timestamps disagree with {adapter.fps} Hz")
    result["timestamps_ns"] = np.rint(ts * 1e9).astype(np.int64)
    if platform == "simulation":
        result["timestamps_ns"] = np.arange(len(ts), dtype=np.int64) * 40_000_000
    elif platform == "umi_single":
        result["timestamp_seconds"] = ts
    sizes = {
        "aloha": [(640, 360), (320, 180), (320, 180)],
        "astribot": [(640, 360), (320, 180), (320, 180)],
        "simulation": [(480, 360), (240, 180), (240, 180)],
        "flexiv": [(1600, 1296)] * 2,
        "tianji": [(960, 540)] * 4,
        "umi_single": [(224, 224)],
    }
    with ExitStack() as stack:
        streams = []
        scale = {"simulation": "area", "umi_single": "area", "tianji": None, "flexiv": None}.get(
            platform, "lanczos"
        )
        for key, size in zip(adapter.views, sizes[platform], strict=True):
            prefix = f"videos/observation.images.{key}"
            path = shard(source.path, prefix, row, prefix, "mp4")
            stream = video_frames(
                path, row[f"{prefix}/from_timestamp"], row["length"], size, scale=scale
            )
            streams.append(stack.enter_context(stream))
        for index, frames in enumerate(zip(*streams, strict=True)):
            mosaic = compose_mosaic(platform, *frames)
            if index == 0:
                video = np.empty((row["length"], *mosaic.shape), np.uint8)
            video[index] = mosaic
    result["camera0" if platform == "umi_single" else "video"] = video
    return result
