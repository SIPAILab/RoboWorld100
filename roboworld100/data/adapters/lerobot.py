"""LeRobot v3 shared-shard and RoboWorld100 release reads."""

import json
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from ..contracts import compose_mosaic
from .base import Source

SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "eval": "eval",
    "evaluation": "eval",
    "long_rollout": "long_rollout",
}

_SCALED_SPECS = {
    "aloha": ([(640, 360), (320, 180), (320, 180)], "lanczos"),
    "astribot": ([(640, 360), (320, 180), (320, 180)], "lanczos"),
    "simulation": ([(480, 360), (240, 180), (240, 180)], "area"),
    "umi_single": ([(224, 224)], "area"),
}
_NATIVE_FALLBACK_SIZES = {
    "tianji": (960, 540),
    "flexiv": (1600, 1296),
    "gripper": (1600, 1300),
    "finger": (1600, 1300),
    "ego": (1600, 1300),
}


def normalize_release_split(value):
    key = str(value).strip().lower()
    if key not in SPLIT_ALIASES:
        raise ValueError(f"unsupported LeRobot split label: {value!r}")
    return SPLIT_ALIASES[key]


def is_lerobot_dataset(root):
    return (Path(root) / "meta" / "episodes").is_dir()


def is_release_lerobot(root):
    root = Path(root)
    if not is_lerobot_dataset(root):
        return False
    if (root / "meta" / "roboworld100.json").is_file():
        return True
    files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        return False
    import pyarrow.parquet as pq

    return "split" in pq.read_schema(files[0]).names


def _load_info(root):
    path = Path(root) / "meta" / "info.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _load_release_sources(root):
    path = Path(root) / "meta" / "roboworld100_sources.json"
    if not path.is_file():
        return {}
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        return {}
    return {
        int(item["episode_index"]): item
        for item in entries
        if isinstance(item, dict) and "episode_index" in item
    }


def discover_lerobot(root):
    import pyarrow.parquet as pq

    root = Path(root)
    release_sources = _load_release_sources(root)
    sources = []
    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        columns = [name for name in pq.read_schema(path).names if not name.startswith("stats/")]
        for row in pq.read_table(path, columns=columns).to_pylist():
            ep_idx = int(row["episode_index"])
            if ep_idx in release_sources:
                row["_release_source"] = release_sources[ep_idx]
            source_id = (
                row.get("source_episode_id") or row.get("source_filename") or str(ep_idx)
            )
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


def _has_view(row, key):
    return f"videos/observation.images.{key}/chunk_index" in row


def _resolve_view_keys(platform, row, canonical_views):
    if all(_has_view(row, key) for key in canonical_views):
        return tuple(canonical_views)
    if platform == "simulation":
        alt = ("cam_head", "cam_left_wrist", "cam_right_wrist")
        if all(_has_view(row, key) for key in alt):
            return alt
    elif platform == "flexiv":
        alt = ("left_gripper_camera_0", "right_gripper_camera_0")
        if all(_has_view(row, key) for key in alt):
            return alt
    return tuple(canonical_views)


def _video_spec(platform, view_keys, info):
    if platform in _SCALED_SPECS:
        return _SCALED_SPECS[platform]
    features = info.get("features", {}) if isinstance(info, dict) else {}
    fallback = _NATIVE_FALLBACK_SIZES[platform]
    if platform == "flexiv" and view_keys == (
        "left_gripper_camera_0",
        "right_gripper_camera_0",
    ):
        fallback = (640, 480)
    sizes = []
    for key in view_keys:
        shape = features.get(f"observation.images.{key}", {}).get("shape")
        if shape and len(shape) >= 2:
            sizes.append((int(shape[1]), int(shape[0])))
        else:
            sizes.append(fallback)
    return sizes, None


def _compose_streams(source, platform, view_keys, info):
    row = source.record
    sizes, scale = _video_spec(platform, view_keys, info)
    with ExitStack() as stack:
        streams = []
        for key, size in zip(view_keys, sizes, strict=True):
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
    return video


def _validate_clock(ts, fps, platform, *, uniform=True):
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("invalid LeRobot timestamps")
    if uniform and not np.allclose(np.diff(ts), 1 / fps, rtol=0, atol=2e-5):
        raise ValueError(f"{platform} timestamps disagree with {fps} Hz")


def read_lerobot(source, adapter):
    import pyarrow.parquet as pq

    row = source.record
    if row["length"] < 2:
        raise ValueError("an episode needs at least two frames")
    platform = adapter.platform
    data_path = shard(source.path, "data", row, "data", "parquet")
    schema_cols = set(pq.read_schema(data_path).names)
    view_keys = _resolve_view_keys(platform, row, adapter.views)
    info = _load_info(source.path)

    if "action_valid" in schema_cols:
        cols = ["action", "action_valid", "timestamp", "source_timestamp_ns", "source_frame_index"]
        if platform == "flexiv" and "action_is_valid" in schema_cols:
            cols.append("action_is_valid")
        rows = read_rows(source, cols)
        ts = rows["timestamp"].reshape(-1)
        _validate_clock(ts, adapter.fps, platform, uniform=True)
        valid = np.asarray(rows["action_valid"], dtype=bool).reshape(-1)
        if len(valid) != row["length"] or not valid[:-1].all() or bool(valid[-1]):
            raise ValueError("release LeRobot action_valid must be true before the terminal frame")
        if "action_is_valid" in rows and not np.all(np.asarray(rows["action_is_valid"]) > 0):
            raise ValueError("invalid Flexiv action row")
        raw_action = np.asarray(rows["action"], dtype=np.float32)
        if raw_action.shape != (row["length"], adapter.action_dim):
            raise ValueError(f"unexpected {platform} action shape {raw_action.shape}")
        actions = raw_action[:-1]
        if not np.isfinite(actions).all():
            raise ValueError("release LeRobot actions must be finite")
        times_ns = np.asarray(rows["source_timestamp_ns"], dtype=np.int64).reshape(-1)
        src_idx = np.asarray(rows["source_frame_index"], dtype=np.int64).reshape(-1)
        metadata = {}
        if platform == "ego":
            metadata["lerobot_episode_index"] = int(row["episode_index"])
        if view_keys != tuple(adapter.views):
            metadata["source_views"] = list(view_keys)
        result = dict(
            precomputed_actions=actions,
            timestamps_ns=times_ns,
            source_indices=src_idx,
            segment_id=int(row.get("segment_id", 0)),
            metadata=metadata,
            video=_compose_streams(source, platform, view_keys, info),
        )
        rel_src = row.get("_release_source")
        if isinstance(rel_src, dict):
            if "camera_calibration" in rel_src:
                result["camera_calibration"] = rel_src["camera_calibration"]
            if "gripper_range" in rel_src:
                result["gripper_range"] = [float(x) for x in rel_src["gripper_range"]]
        return result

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
    _validate_clock(ts, adapter.fps, platform, uniform=platform != "umi_single")
    result["timestamps_ns"] = np.rint(ts * 1e9).astype(np.int64)
    if platform == "simulation":
        result["timestamps_ns"] = np.arange(len(ts), dtype=np.int64) * 40_000_000
    elif platform == "umi_single":
        result["timestamp_seconds"] = ts
    video = _compose_streams(source, platform, view_keys, info)
    result["camera0" if platform == "umi_single" else "video"] = video
    return result
