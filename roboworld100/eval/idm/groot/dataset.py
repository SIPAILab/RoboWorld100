"""Dense temporal DAS dataset for GR00T-Dreams inverse dynamics."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roboworld100.third_party import ensure_third_party_import

VISUAL_TOKENS_PER_IMAGE = 16
DEFAULT_MAX_SEQUENCE_LENGTH = 112


def required_visual_capacity(
    *, view_rows: int, view_cols: int, time_steps: int = 2
) -> tuple[int, int]:
    """Return image slots and visual sequence length for all input times."""
    if view_rows < 1 or view_cols < 1 or time_steps < 2:
        raise ValueError("view rows/columns must be positive and time steps at least two")
    image_count = time_steps * view_rows * view_cols
    sequence_length = max(
        DEFAULT_MAX_SEQUENCE_LENGTH,
        image_count * VISUAL_TOKENS_PER_IMAGE,
    )
    return image_count, sequence_length


@dataclass(frozen=True)
class Episode:
    task: str
    source_mcap: str
    video_path: Path
    actions_path: Path
    num_frames: int


def split_grid_views(frame: np.ndarray, *, rows: int, cols: int) -> np.ndarray:
    """Split a composite RGB frame into row-major semantic camera views."""
    if frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError(f"expected RGB frame [H,W,3], got {frame.shape}")
    if rows < 1 or cols < 1:
        raise ValueError("view rows and columns must be positive")
    height, width = frame.shape[:2]
    if height % rows or width % cols:
        raise ValueError(f"frame {height}x{width} is not divisible by view grid {rows}x{cols}")
    tile_height = height // rows
    tile_width = width // cols
    return np.stack(
        [
            frame[
                row * tile_height : (row + 1) * tile_height,
                col * tile_width : (col + 1) * tile_width,
            ]
            for row in range(rows)
            for col in range(cols)
        ],
        axis=0,
    )


def _read_manifest(path: Path) -> list[Episode]:
    episodes: list[Episode] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") not in {"train", "val", "training"}:
            raise ValueError(
                f"{path}:{line_number}: adjacent IDM manifests must derive from training data"
            )
        episode = Episode(
            task=str(row["task"]),
            source_mcap=str(row["source_mcap"]),
            video_path=path.parent / row["video_path"],
            actions_path=path.parent / row["actions_path"],
            num_frames=int(row["num_frames"]),
        )
        if episode.num_frames < 2:
            raise ValueError(f"{path}:{line_number}: num_frames must be at least 2")
        episodes.append(episode)
    if not episodes:
        raise ValueError(f"empty manifest: {path}")
    return episodes


class DASAdjacentIDMDataset:
    """Recover an action chunk from dense observations or its two endpoints."""

    def __init__(
        self,
        manifest_path: str | Path,
        stats_path: str | Path,
        *,
        view_rows: int,
        view_cols: int,
        horizon: int = 1,
        observation_mode: str = "dense",
        sample_stride: int = 1,
        max_windows_per_episode: int | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.episodes = _read_manifest(self.manifest_path)
        self.view_rows = int(view_rows)
        self.view_cols = int(view_cols)
        self.horizon = int(horizon)
        self.observation_mode = str(observation_mode)
        self.sample_stride = int(sample_stride)
        if self.view_rows < 1 or self.view_cols < 1 or self.horizon < 1 or self.sample_stride < 1:
            raise ValueError("view grid, horizon, and sample stride must be positive")
        if self.observation_mode not in {"dense", "endpoints"}:
            raise ValueError("observation mode must be either 'dense' or 'endpoints'")

        stats = json.loads(Path(stats_path).read_text())
        self.q01 = np.asarray(stats["q01"], dtype=np.float32)
        self.q99 = np.asarray(stats["q99"], dtype=np.float32)
        if self.q01.shape != (20,) or self.q99.shape != (20,):
            raise ValueError(f"expected 20D q01/q99, got {self.q01.shape}/{self.q99.shape}")
        self.scale = np.maximum(self.q99 - self.q01, np.float32(1e-6))

        self.windows: list[tuple[int, int]] = []
        for episode_index, episode in enumerate(self.episodes):
            starts = np.arange(
                0,
                episode.num_frames - self.horizon,
                self.sample_stride,
                dtype=np.int64,
            )
            if max_windows_per_episode is not None and len(starts) > max_windows_per_episode:
                selected = np.linspace(
                    0, len(starts) - 1, num=max_windows_per_episode, dtype=np.int64
                )
                starts = starts[selected]
            self.windows.extend((episode_index, int(start)) for start in starts)
        if not self.windows:
            raise ValueError(f"no {self.horizon}-step windows in {self.manifest_path}")

        self._arrays: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._max_open_episodes = 32
        self.transform = None

    def _build_transform(self):
        # Import lazily so dataset inspection and unit tests do not initialize
        # the SigLIP processor or contact the model hub.
        ensure_third_party_import("groot-dreams", "gr00t")

        from gr00t.data.schema import EmbodimentTag
        from gr00t.model.transforms_idm import GR00TIDMTransform

        time_steps = 2 if self.observation_mode == "endpoints" else self.horizon + 1
        image_count, sequence_length = required_visual_capacity(
            view_rows=self.view_rows,
            view_cols=self.view_cols,
            time_steps=time_steps,
        )
        return GR00TIDMTransform(
            training=True,
            max_action_dim=32,
            action_horizon=self.horizon,
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            max_num_images_per_sequence=image_count,
            max_sequence_length=sequence_length,
        )

    def __len__(self) -> int:
        return len(self.windows)

    def _open_episode(self, episode_index: int) -> tuple[np.ndarray, np.ndarray]:
        arrays = self._arrays.get(episode_index)
        if arrays is None:
            episode = self.episodes[episode_index]
            video = np.load(episode.video_path, mmap_mode="r", allow_pickle=False)
            actions = np.load(episode.actions_path, mmap_mode="r", allow_pickle=False)
            if video.ndim != 4 or video.shape[-1] != 3 or video.dtype != np.uint8:
                raise ValueError(
                    f"{episode.video_path}: expected uint8 [T,H,W,3], got {video.shape}"
                )
            if actions.ndim != 2 or actions.shape[1] != 20:
                raise ValueError(f"{episode.actions_path}: expected [T-1,20], got {actions.shape}")
            if video.shape[0] != actions.shape[0] + 1:
                raise ValueError(
                    f"{episode.source_mcap}: frame/action mismatch {video.shape[0]}/{actions.shape[0]}"
                )
            arrays = (video, actions)
            self._arrays[episode_index] = arrays
            if len(self._arrays) > self._max_open_episodes:
                _, evicted = self._arrays.popitem(last=False)
                for array in evicted:
                    mmap = getattr(array, "_mmap", None)
                    if mmap is not None:
                        mmap.close()
        else:
            self._arrays.move_to_end(episode_index)
        return arrays

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        episode_index, start = self.windows[index]
        video, actions = self._open_episode(episode_index)
        offsets = (
            (0, self.horizon) if self.observation_mode == "endpoints" else range(self.horizon + 1)
        )
        observation_video = np.stack(
            [
                split_grid_views(
                    video[start + offset],
                    rows=self.view_rows,
                    cols=self.view_cols,
                )
                for offset in offsets
            ],
            axis=0,
        )
        action = np.asarray(actions[start : start + self.horizon], dtype=np.float32)
        action = 2.0 * (action - self.q01) / self.scale - 1.0
        action = np.clip(action, -1.0, 1.0).astype(np.float32, copy=False)
        if self.transform is None:
            self.transform = self._build_transform()
        return self.transform({"video": observation_video, "action": action})
