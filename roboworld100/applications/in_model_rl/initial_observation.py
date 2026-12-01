from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .exchange import atomic_savez, load_complete_npz
from .mosaic import CAMERA_NAMES, compose_tianji_mosaic
from .types import InitialObservation


def select_first_valid_state(
    frame_indices: np.ndarray,
    states: np.ndarray,
    *,
    joint_norm_epsilon: float = 1e-4,
    minimum_frame_index: int = 0,
) -> tuple[int, np.ndarray]:
    frame_indices = np.asarray(frame_indices)
    states = np.asarray(states, dtype=np.float32)
    if frame_indices.ndim != 1 or states.shape != (len(frame_indices), 16):
        raise ValueError(
            f"expected frame indices [N] and states [N,16], got {frame_indices.shape}, {states.shape}"
        )
    if len(frame_indices) == 0 or not np.isfinite(states).all():
        raise ValueError("state sequence must be non-empty and finite")
    if minimum_frame_index < 0:
        raise ValueError("minimum_frame_index must be non-negative")
    for row in np.argsort(frame_indices):
        if int(frame_indices[row]) < minimum_frame_index:
            continue
        state = states[row]
        if (
            np.linalg.norm(state[:7]) >= joint_norm_epsilon
            and np.linalg.norm(state[8:15]) >= joint_norm_epsilon
        ):
            return int(frame_indices[row]), state.copy()
    raise ValueError(
        "episode contains no initialized left/right joint state at or after "
        f"frame {minimum_frame_index}"
    )


class LeRobotInitialObservationProvider:
    """Reads Tianji reset observations without modifying the source dataset."""

    def __init__(self, dataset_root: str | Path, cache_dir: str | Path, expected_task: str):
        self.dataset_root = Path(dataset_root)
        self.cache_dir = Path(cache_dir)
        self.expected_task = expected_task
        info = json.loads((self.dataset_root / "meta/info.json").read_text(encoding="utf-8"))
        if int(info["total_episodes"]) != 100 or float(info["fps"]) != 10.0:
            raise ValueError("Tianji policy dataset must contain 100 episodes at 10Hz")
        self.fps = float(info["fps"])

    def _episode_row(self, episode_index: int) -> dict:
        import pyarrow.parquet as pq

        rows: list[dict] = []
        for path in sorted((self.dataset_root / "meta/episodes").glob("chunk-*/file-*.parquet")):
            rows.extend(
                pq.read_table(path, filters=[("episode_index", "=", episode_index)]).to_pylist()
            )
        if len(rows) != 1:
            raise ValueError(
                f"expected one metadata row for episode {episode_index}, got {len(rows)}"
            )
        return rows[0]

    def _state(self, row: dict) -> tuple[int, np.ndarray]:
        import pyarrow.parquet as pq

        episode_index = int(row["episode_index"])
        chunk = int(row["data/chunk_index"])
        file_index = int(row["data/file_index"])
        data_path = self.dataset_root / f"data/chunk-{chunk:03d}/file-{file_index:03d}.parquet"
        rows = pq.read_table(
            data_path,
            columns=["episode_index", "frame_index", "observation.state"],
            filters=[("episode_index", "=", episode_index)],
        ).to_pylist()
        return select_first_valid_state(
            np.asarray([item["frame_index"] for item in rows], dtype=np.int64),
            np.asarray([item["observation.state"] for item in rows], dtype=np.float32),
        )

    @staticmethod
    def _decode(video: Path, timestamp: float) -> np.ndarray:
        import cv2

        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"cannot open Tianji video: {video}")
        try:
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok:
            raise RuntimeError(f"cannot decode Tianji video at {timestamp:.6f}s: {video}")
        result = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if result.shape != (540, 960, 3):
            raise ValueError(f"decoded frame has invalid shape {result.shape}: {video}")
        return result

    def _build(self, episode_index: int) -> InitialObservation:
        row = self._episode_row(episode_index)
        tasks = tuple(str(item).strip() for item in row["tasks"])
        if tasks != (self.expected_task,):
            raise ValueError(f"episode {episode_index} task mismatch: {tasks}")
        frame_index, state = self._state(row)
        views: dict[str, np.ndarray] = {}
        for name in CAMERA_NAMES:
            prefix = f"videos/observation.images.{name}"
            chunk = int(row[f"{prefix}/chunk_index"])
            file_index = int(row[f"{prefix}/file_index"])
            timestamp = float(row[f"{prefix}/from_timestamp"]) + frame_index / self.fps
            video = (
                self.dataset_root
                / f"videos/observation.images.{name}/chunk-{chunk:03d}/file-{file_index:03d}.mp4"
            )
            views[name] = self._decode(video, timestamp)
        return InitialObservation(
            episode_index=episode_index,
            frame_index=frame_index,
            frame=compose_tianji_mosaic(views),
            state=state,
        )

    def load(self, episode_index: int) -> InitialObservation:
        if not 0 <= int(episode_index) < 100:
            raise ValueError(f"episode {episode_index} outside [0,100)")
        cache = self.cache_dir / f"episode_{int(episode_index):03d}.npz"
        payload = load_complete_npz(cache)
        if payload is None:
            result = self._build(int(episode_index))
            atomic_savez(
                cache,
                episode_index=np.int64(result.episode_index),
                frame_index=np.int64(result.frame_index),
                frame=result.frame,
                state=result.state,
            )
            return result
        result = InitialObservation(
            episode_index=int(payload["episode_index"]),
            frame_index=int(payload["frame_index"]),
            frame=payload["frame"],
            state=payload["state"].astype(np.float32),
        )
        if result.episode_index != int(episode_index):
            raise ValueError(f"reset cache episode mismatch in {cache}")
        return result


class CosmosEpisodeInitialObservationProvider:
    """Loads reset state/image pairs from the processed 100-episode Cosmos corpus."""

    def __init__(
        self,
        dataset_root: str | Path,
        cache_dir: str | Path,
        *,
        minimum_frame_index: int = 0,
        compatibility_id: str = "legacy-reset-v1",
        state_dataset_root: str | Path | None = None,
        image_dataset_root: str | Path | None = None,
        state_column_indices: tuple[int, ...] | None = None,
        exact_frame_index: int | None = None,
    ):
        self.dataset_root = Path(dataset_root)
        self.episodes_dir = self.dataset_root / "episodes"
        self.cache_dir = Path(cache_dir)
        self.minimum_frame_index = int(minimum_frame_index)
        self.compatibility_id = str(compatibility_id)
        self.state_dataset_root = Path(state_dataset_root) if state_dataset_root else None
        self.image_dataset_root = Path(image_dataset_root) if image_dataset_root else None
        self.state_column_indices = (
            tuple(int(item) for item in state_column_indices)
            if state_column_indices is not None
            else None
        )
        self.exact_frame_index = int(exact_frame_index) if exact_frame_index is not None else None
        self._state_rows: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        self._episode_metadata: dict[int, dict] | None = None
        if self.minimum_frame_index < 0 or not self.compatibility_id:
            raise ValueError("invalid reset offset compatibility contract")
        if self.exact_frame_index is not None and self.exact_frame_index < self.minimum_frame_index:
            raise ValueError("exact reset frame cannot precede the minimum reset frame")
        if self.state_column_indices is not None:
            from .config import TIANJI_ACTION16_SOURCE_COLUMNS

            if self.state_column_indices != TIANJI_ACTION16_SOURCE_COLUMNS:
                raise ValueError("reset-state 30D-to-16D mapping is incompatible")
        expected = [self.episodes_dir / f"episode_{index:06d}.npz" for index in range(100)]
        missing = [path for path in expected if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Cosmos reset corpus is incomplete; first missing episode: {missing[0]}"
            )
        if self.state_dataset_root is not None:
            info = json.loads(
                (self.state_dataset_root / "meta/info.json").read_text(encoding="utf-8")
            )
            if int(info["total_episodes"]) != 100 or float(info["fps"]) != 10.0:
                raise ValueError("reset-state LeRobot corpus must contain 100 episodes at 10Hz")
        if (
            self.image_dataset_root is not None
            and self.image_dataset_root != self.state_dataset_root
        ):
            raise ValueError("schema-8 reset images and states must come from one source dataset")

    def _load_episode_metadata(self) -> dict[int, dict]:
        if self._episode_metadata is not None:
            return self._episode_metadata
        if self.image_dataset_root is None:
            raise RuntimeError("no source image dataset is configured")
        import pyarrow.parquet as pq

        rows: dict[int, dict] = {}
        for path in sorted(
            (self.image_dataset_root / "meta/episodes").glob("chunk-*/file-*.parquet")
        ):
            for row in pq.read_table(path).to_pylist():
                episode = int(row["episode_index"])
                if episode in rows:
                    raise ValueError(f"duplicate source metadata for episode {episode}")
                rows[episode] = row
        if set(rows) != set(range(100)):
            raise ValueError("source image metadata must contain episodes 0..99 exactly once")
        self._episode_metadata = rows
        return rows

    def _load_source_frame(self, episode_index: int, frame_index: int) -> np.ndarray:
        import cv2

        from .mosaic import CAMERA_NAMES, compose_tianji_mosaic

        assert self.image_dataset_root is not None
        row = self._load_episode_metadata()[episode_index]
        views = {}
        for name in CAMERA_NAMES:
            prefix = f"videos/observation.images.{name}"
            chunk = int(row[f"{prefix}/chunk_index"])
            file_index = int(row[f"{prefix}/file_index"])
            timestamp = float(row[f"{prefix}/from_timestamp"]) + frame_index / 10.0
            video_path = (
                self.image_dataset_root
                / f"videos/observation.images.{name}/chunk-{chunk:03d}/file-{file_index:03d}.mp4"
            )
            if not video_path.is_file():
                raise FileNotFoundError(video_path)
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"cannot open source reset video {video_path}")
            try:
                capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
                ok, bgr = capture.read()
            finally:
                capture.release()
            if not ok or bgr.shape != (540, 960, 3):
                raise RuntimeError(
                    f"cannot decode exact source frame {frame_index} for {episode_index}/{name}"
                )
            views[name] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return compose_tianji_mosaic(views)

    def _load_state_dataset(self) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self._state_rows is not None:
            return self._state_rows
        if self.state_dataset_root is None:
            raise RuntimeError("no reset-state dataset is configured")
        import pyarrow.parquet as pq

        grouped: dict[int, list[tuple[int, float, np.ndarray]]] = {
            index: [] for index in range(100)
        }
        paths = sorted((self.state_dataset_root / "data").glob("chunk-*/file-*.parquet"))
        if not paths:
            raise FileNotFoundError("reset-state LeRobot parquet files are missing")
        for path in paths:
            table = pq.read_table(
                path,
                columns=["episode_index", "frame_index", "timestamp", "observation.state"],
            )
            for row in table.to_pylist():
                grouped[int(row["episode_index"])].append(
                    (
                        int(row["frame_index"]),
                        float(row["timestamp"]),
                        np.asarray(row["observation.state"], dtype=np.float32),
                    )
                )
        result: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for episode, rows in grouped.items():
            rows.sort(key=lambda item: item[0])
            indices = np.asarray([item[0] for item in rows], dtype=np.int64)
            timestamps = np.asarray([item[1] for item in rows], dtype=np.float64)
            states = np.asarray([item[2] for item in rows], dtype=np.float32)
            if self.state_column_indices is not None:
                from .actions import select_tianji_action16

                states = select_tianji_action16(states, self.state_column_indices)
            if not len(rows) or not np.array_equal(indices, np.arange(len(rows))):
                raise ValueError(f"reset-state episode {episode} has non-contiguous frame indices")
            if states.shape != (len(rows), 16) or not np.isfinite(states).all():
                raise ValueError(f"reset-state episode {episode} has invalid states")
            result[episode] = indices, timestamps, states
        self._state_rows = result
        return result

    def _build(self, episode_index: int) -> InitialObservation:
        source = self.episodes_dir / f"episode_{episode_index:06d}.npz"
        with np.load(source, allow_pickle=False) as payload:
            video = payload["video"]
            actions = np.asarray(payload["actions"], dtype=np.float32)
            if video.ndim != 4 or video.shape[1:] != (352, 640, 3) or video.dtype != np.uint8:
                raise ValueError(
                    f"invalid processed Tianji video in {source}: {video.dtype} {video.shape}"
                )
            if actions.shape != (len(video) - 1, 16):
                raise ValueError(f"invalid processed Tianji actions in {source}: {actions.shape}")
            if self.state_dataset_root is None:
                if self.exact_frame_index is None:
                    frame_index, state = select_first_valid_state(
                        np.arange(len(actions)),
                        actions,
                        minimum_frame_index=self.minimum_frame_index,
                    )
                else:
                    frame_index = self.exact_frame_index
                    if frame_index >= len(actions):
                        raise ValueError(
                            f"Cosmos episode {episode_index} does not contain exact frame {frame_index}"
                        )
                    state = actions[frame_index]
                    if state.shape != (16,) or not np.isfinite(state).all():
                        raise ValueError(
                            f"Cosmos episode {episode_index} frame {frame_index} is invalid"
                        )
            else:
                indices, timestamps, states = self._load_state_dataset()[episode_index]
                if self.exact_frame_index is None:
                    frame_index, state = select_first_valid_state(
                        indices,
                        states,
                        minimum_frame_index=self.minimum_frame_index,
                    )
                else:
                    frame_index = self.exact_frame_index
                    matches = np.flatnonzero(indices == frame_index)
                    if len(matches) != 1:
                        raise ValueError(
                            f"reset-state episode {episode_index} does not contain exact frame {frame_index}"
                        )
                    state = states[int(matches[0])]
                    if (
                        state.shape != (16,)
                        or not np.isfinite(state).all()
                        or np.linalg.norm(state[:7]) < 1e-4
                        or np.linalg.norm(state[8:15]) < 1e-4
                    ):
                        raise ValueError(
                            f"reset-state episode {episode_index} frame {frame_index} is invalid"
                        )
                if frame_index >= len(video):
                    raise ValueError(
                        f"reset frame {frame_index} is outside Cosmos episode {episode_index}"
                    )
                source_ns = int(round(float(timestamps[frame_index]) * 1_000_000_000))
                world_ns = int(payload["timestamps_ns"][frame_index])
                if abs(source_ns - world_ns) > 1_000_000:
                    raise ValueError(
                        f"reset image/state timestamp mismatch for episode {episode_index}: "
                        f"{world_ns} != {source_ns}"
                    )
            frame = (
                self._load_source_frame(episode_index, frame_index)
                if self.image_dataset_root is not None
                else np.ascontiguousarray(video[frame_index])
            )
        return InitialObservation(episode_index, frame_index, frame, state)

    def load(self, episode_index: int) -> InitialObservation:
        if not 0 <= int(episode_index) < 100:
            raise ValueError(f"episode {episode_index} outside [0,100)")
        cache_tag = (
            __import__("hashlib").sha256(self.compatibility_id.encode("utf-8")).hexdigest()[:12]
        )
        cache = self.cache_dir / f"episode_{int(episode_index):03d}.{cache_tag}.npz"
        payload = load_complete_npz(cache)
        if payload is None:
            result = self._build(int(episode_index))
            atomic_savez(
                cache,
                episode_index=np.int64(result.episode_index),
                frame_index=np.int64(result.frame_index),
                frame=result.frame,
                state=result.state,
                reset_minimum_frame_index=np.int64(self.minimum_frame_index),
                exact_frame_index=np.int64(
                    self.exact_frame_index if self.exact_frame_index is not None else -1
                ),
                compatibility_id=np.array(self.compatibility_id),
                state_source=np.array(
                    "lerobot_observation.state"
                    if self.state_dataset_root is not None
                    else "cosmos_actions"
                ),
                image_source=np.array(
                    "lerobot_four_camera_frame"
                    if self.image_dataset_root is not None
                    else "cosmos_processed_mosaic"
                ),
            )
            return result
        result = InitialObservation(
            episode_index=int(payload["episode_index"]),
            frame_index=int(payload["frame_index"]),
            frame=payload["frame"],
            state=payload["state"].astype(np.float32),
        )
        cached_compatibility = str(payload.get("compatibility_id", np.array("")).item())
        cached_minimum = int(payload.get("reset_minimum_frame_index", np.int64(-1)))
        cached_state_source = str(payload.get("state_source", np.array("")).item())
        cached_image_source = str(payload.get("image_source", np.array("")).item())
        cached_exact = int(payload.get("exact_frame_index", np.int64(-1)))
        expected_exact = self.exact_frame_index if self.exact_frame_index is not None else -1
        expected_state_source = (
            "lerobot_observation.state" if self.state_dataset_root is not None else "cosmos_actions"
        )
        expected_image_source = (
            "lerobot_four_camera_frame"
            if self.image_dataset_root is not None
            else "cosmos_processed_mosaic"
        )
        if (
            cached_compatibility != self.compatibility_id
            or cached_minimum != self.minimum_frame_index
            or cached_state_source != expected_state_source
            or (
                self.image_dataset_root is not None and cached_image_source != expected_image_source
            )
            or result.frame_index < self.minimum_frame_index
            or cached_exact != expected_exact
            or (self.exact_frame_index is not None and result.frame_index != self.exact_frame_index)
        ):
            raise ValueError(f"incompatible reset cache: {cache}")
        if result.episode_index != int(episode_index):
            raise ValueError(f"reset cache episode mismatch in {cache}")
        return result


class ArrayInitialObservationProvider:
    def __init__(self, observations: dict[int, InitialObservation]):
        self.observations = dict(observations)

    def load(self, episode_index: int) -> InitialObservation:
        try:
            source = self.observations[int(episode_index)]
        except KeyError as exc:
            raise ValueError(f"no initial observation for episode {episode_index}") from exc
        return InitialObservation(
            episode_index=source.episode_index,
            frame_index=source.frame_index,
            frame=source.frame.copy(),
            state=source.state.copy(),
        )
