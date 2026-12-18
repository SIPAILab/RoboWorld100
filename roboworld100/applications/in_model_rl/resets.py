# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Align exact-frame LeRobot resets to the world corpus and verify portable assets."""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import file_hash
from .control import select_tianji_action16
from .world_worker import atomic_savez

CAMERA_NAMES = ("left_eye", "right_eye", "left_wrist", "right_wrist")
MOSAIC_SHAPE = (352, 640, 3)


@dataclass(frozen=True)
class InitialObservation:
    episode_index: int
    frame_index: int
    frame: np.ndarray
    state: np.ndarray


def wrist_pair(frame):
    """Strip the two reflected rows and the 180-pixel eye row. Keep left before right."""
    if frame.shape != MOSAIC_SHAPE or frame.dtype != np.uint8:
        raise ValueError("expected RGB uint8 [352,640,3]")
    return np.ascontiguousarray(frame[182:350])


def _source_mosaic(root, metadata, offset):
    import cv2

    views = []
    for name in CAMERA_NAMES:
        prefix = f"videos/observation.images.{name}"
        chunk = int(metadata[f"{prefix}/chunk_index"])
        index = int(metadata[f"{prefix}/file_index"])
        timestamp = float(metadata[f"{prefix}/from_timestamp"]) + offset / 10.0
        video = root / prefix / f"chunk-{chunk:03d}/file-{index:03d}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        capture = cv2.VideoCapture(str(video))
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
            ok, bgr = capture.read()
        finally:
            capture.release()
        if not ok or bgr.shape != (540, 960, 3):
            raise RuntimeError(f"cannot decode reset frame at {timestamp}s from {video}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        views.append(cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA))
    eyes, wrists = np.hstack(views[:2]), np.hstack(views[2:])
    mosaic = np.vstack([eyes, wrists])[:-12]
    return np.pad(mosaic, ((2, 2), (0, 0), (0, 0)), mode="reflect")


def _source_rows(root, offset, episodes):
    """Verify corpus membership and frame continuity before selecting the exact reset."""
    import pyarrow.parquet as pq

    info = json.loads((root / "meta/info.json").read_text())
    if float(info["fps"]) != 10.0:
        raise ValueError("reset-state LeRobot corpus must run at 10Hz")

    all_rows = []
    for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet")):
        all_rows.extend(pq.read_table(path).to_pylist())
    has_splits = bool(all_rows) and any("split" in row for row in all_rows)
    if not has_splits and int(info["total_episodes"]) != 100:
        raise ValueError("reset-state LeRobot corpus must contain 100 episodes at 10Hz")

    metadata = {}
    for row in all_rows:
        if has_splits and str(row.get("split", "")).strip().lower() not in {"train", "training"}:
            continue
        ep = int(row["episode_index"])
        if ep in metadata:
            raise ValueError(f"duplicate source metadata for episode {ep}")
        metadata[ep] = row
    if set(metadata) != set(range(100)):
        raise ValueError("source image metadata must contain training episodes 0..99 exactly once")

    grouped = {ep: [] for ep in metadata}
    columns = ["episode_index", "frame_index", "timestamp", "observation.state"]
    for path in sorted((root / "data").glob("chunk-*/file-*.parquet")):
        for row in pq.read_table(path, columns=columns).to_pylist():
            ep = int(row["episode_index"])
            if ep in grouped:
                grouped[ep].append(row)

    selected = {}
    for ep, rows in grouped.items():
        rows.sort(key=lambda row: int(row["frame_index"]))
        if not rows or any(int(row["frame_index"]) != i for i, row in enumerate(rows)):
            raise ValueError(f"reset-state episode {ep} has non-contiguous frame indices")
        states = select_tianji_action16([row["observation.state"] for row in rows])
        if states.shape != (len(rows), 16):
            raise ValueError(f"invalid reset states for episode {ep}")
        if ep >= episodes:
            continue
        if offset >= len(rows):
            raise ValueError(f"episode {ep} does not contain exact frame {offset}")
        state = states[offset]
        timestamp = float(rows[offset]["timestamp"])
        if (
            not np.isfinite(timestamp)
            or min(np.linalg.norm(state[:7]), np.linalg.norm(state[8:15])) < 1e-4
        ):
            raise ValueError(f"invalid reset state or timestamp for episode {ep} frame {offset}")
        selected[ep] = metadata[ep], state, round(timestamp * 1_000_000_000)
    return selected


def _check_alignment(path, offset, source_ns):
    with np.load(path, allow_pickle=False) as data:
        video = data["video"]
        if (
            video.ndim != 4
            or video.shape[1:] != MOSAIC_SHAPE
            or video.dtype != np.uint8
            or data["actions"].shape != (len(video) - 1, 16)
            or offset >= len(video)
        ):
            raise ValueError(f"invalid processed Tianji episode or reset offset in {path}")
        world_ns = int(data["timestamps_ns"][offset])
        if abs(source_ns - world_ns) > 1_000_000:
            raise ValueError(
                f"reset image/state timestamp mismatch in {path}: {world_ns} != {source_ns}"
            )


def prepare(source_dataset, world_data, output, episodes=100, offset=25):
    if not 1 <= episodes <= 100 or offset < 0:
        raise ValueError("Expected 1–100 episodes and a nonnegative offset")
    if output.exists():
        raise FileExistsError("use a new output directory")
    world_root = Path(world_data)
    if (world_root / "episodes").is_dir():
        world = [world_root / f"episodes/episode_{ep:06d}.npz" for ep in range(100)]
    elif (world_root / "train").is_dir():
        world = [world_root / f"train/episode_{ep:06d}_000/episode.npz" for ep in range(100)]
    else:
        world = [world_root / f"episodes/episode_{ep:06d}.npz" for ep in range(100)]
    for path in world:
        if not path.is_file():
            raise FileNotFoundError(f"Cosmos reset corpus is incomplete: {path}")
    source = Path(source_dataset)
    rows = _source_rows(source, offset, episodes)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        out = Path(tmp) / "resets"
        out.mkdir()
        hashes = {}
        for ep in range(episodes):
            metadata, state, source_ns = rows[ep]
            _check_alignment(world[ep], offset, source_ns)
            path = out / f"episode_{ep:03d}.npz"
            atomic_savez(
                path,
                episode_index=np.int64(ep),
                frame_index=np.int64(offset),
                frame=_source_mosaic(source, metadata, offset),
                state=state,
            )
            hashes[path.name] = file_hash(path)
        manifest = out / "manifest.json"
        payload = dict(schema="reset-images-state-v1", offset=offset, files=hashes)
        manifest.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        digest = file_hash(manifest)
        out.rename(output)
    return {"reset_manifest_sha256": digest, "episodes": episodes}


class ResetProvider:
    def __init__(self, cfg):
        self.root = Path(cfg.tianji.paths.reset_dir)
        self.offset = int(cfg.tianji.reset_offset)
        self.allowed = set(cfg.tianji.train_episodes) | set(cfg.tianji.eval_episodes)
        manifest = self.root / "manifest.json"
        if file_hash(manifest) != cfg.assets.reset_manifest_sha256:
            raise ValueError("reset manifest identity mismatch")
        self.hashes = json.loads(manifest.read_text())["files"]

    def load(self, episode_index):
        if episode_index not in self.allowed:
            raise ValueError("episode outside configured split")
        name = f"episode_{episode_index:03d}.npz"
        path = self.root / name
        if file_hash(path) != self.hashes[name]:
            raise ValueError("reset hash mismatch")
        with np.load(path, allow_pickle=False) as data:
            frame, state = data["frame"].copy(), data["state"].astype(np.float32)
            index = int(data["frame_index"])
            episode = int(data["episode_index"])
        if episode != episode_index or index != self.offset:
            raise ValueError("reset alignment mismatch")
        if frame.shape != MOSAIC_SHAPE or frame.dtype != np.uint8:
            raise ValueError("expected RGB uint8 [352,640,3]")
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("expected finite physical state [16]")
        return InitialObservation(
            episode_index=episode, frame_index=index, frame=frame, state=state
        )
