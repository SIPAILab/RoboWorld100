"""Source and export interface shared by raw readers and array transforms."""

import json
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..contracts import MODEL_SIZE, VIEW_NAMES, compose_mosaic, validate_episode


@dataclass
class Source:
    episode_id: str
    path: Path
    record: dict = field(default_factory=dict)


@dataclass
class Episode:
    video: np.ndarray
    actions: np.ndarray
    timestamps_ns: np.ndarray
    source_episode_id: str
    source_indices: np.ndarray
    segment_id: int = 0
    metadata: dict = field(default_factory=dict)


class PlatformDataAdapter(ABC):
    platform: str
    action_dim: int
    fps: int

    @property
    def views(self):
        return VIEW_NAMES[self.platform]

    def discover(self, root):
        from .lerobot import discover_lerobot

        return discover_lerobot(Path(root))

    def read(self, source, config):
        from .lerobot import read_lerobot

        return read_lerobot(source, self)

    @abstractmethod
    def actions(self, fields, config):
        """Return one native-dimensional action per transition."""

    def transform(self, fields, source_episode_id, config=None):
        config = {} if config is None else config
        times = np.asarray(fields["timestamps_ns"])
        raw_actions = (
            fields["precomputed_actions"]
            if "precomputed_actions" in fields
            else self.actions(fields, config)
        )
        actions = np.asarray(raw_actions, dtype=np.float32)
        video = fields.get("video")
        if video is None:
            views = [fields[key] for key in self.views]
            if any(len(view) != len(times) for view in views):
                raise ValueError("camera frame counts disagree with timestamps")
            video = np.stack(
                [compose_mosaic(self.platform, *frames) for frames in zip(*views, strict=True)]
            )
        validate_episode(video, actions, times, self.action_dim)
        yield Episode(
            video,
            actions,
            times,
            str(source_episode_id),
            fields.get("source_indices", np.arange(len(times))),
            segment_id=int(fields.get("segment_id", 0)),
            metadata=dict(fields.get("metadata", {})),
        )

    def convert(self, source, config):
        yield from self.transform(self.read(source, config), source.episode_id, config)

    def export(self, episode, directory, split):
        """Publish one complete directory containing episode.npz and metadata.json."""
        validate_episode(episode.video, episode.actions, episode.timestamps_ns, self.action_dim)
        directory = Path(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        if directory.exists():
            raise FileExistsError(directory)
        indices = np.asarray(episode.source_indices)
        if (
            indices.shape != episode.timestamps_ns.shape
            or indices.dtype.kind not in "iu"
            or np.any(indices[1:] <= indices[:-1])
        ):
            raise ValueError("source frame indices must increase")
        metadata = dict(
            episode.metadata,
            platform=self.platform,
            source_episode_id=episode.source_episode_id,
            segment_id=episode.segment_id,
            split=split,
            fps=self.fps,
            frames=len(indices),
            action_dim=self.action_dim,
            views=self.views,
            video_shape=list(episode.video.shape),
            model_resolution=MODEL_SIZE[self.platform],
        )
        with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
            staged = Path(staging) / "episode"
            staged.mkdir()
            np.savez_compressed(
                staged / "episode.npz",
                video=episode.video,
                actions=episode.actions,
                timestamps_ns=episode.timestamps_ns,
                source_frame_indices=indices,
            )
            (staged / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            staged.rename(directory)


class NextStateAdapter(PlatformDataAdapter):
    def actions(self, fields, config):
        state = np.asarray(fields["state"], dtype=np.float32)
        if (
            state.shape != (len(fields["timestamps_ns"]), self.action_dim)
            or not np.isfinite(state).all()
        ):
            raise ValueError("invalid measured state matrix")
        return state[1:]
