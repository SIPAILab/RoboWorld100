"""LeRobot output for already synchronized Ego6 hand-pose frames.

This module deliberately does not depend on the MCAP or hand-pose pipeline.  A
caller supplies one episode as an iterable of prepared records, which keeps the
export boundary small and avoids circular imports.  LeRobot itself is imported
only when :func:`export_lerobot_dataset` is called.
"""

from __future__ import annotations

import importlib
import math
import shutil
from collections.abc import Iterable, Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_REPO_ID = "local/roboworld100-ego"
DEFAULT_TASK = "ego hand trajectory"
DEFAULT_ROBOT_TYPE = "ego"
CAMERA_COUNT = 6

IMAGE_KEYS = tuple(f"observation.images.camera{index}" for index in range(CAMERA_COUNT))
MAIN_IMAGE_KEY = "observation.images.main"

CAMERA_POSITION_KEY = "observation.state.camera_position"
CAMERA_ROTATION_KEY = "observation.state.camera_rotation"
HAND_RIGHT_POSITION_KEY = "observation.state.hand_right_cam"
HAND_LEFT_POSITION_KEY = "observation.state.hand_left_cam"
HAND_RIGHT_ROTATION_KEY = "observation.state.hand_right_cam_rotation"
HAND_LEFT_ROTATION_KEY = "observation.state.hand_left_cam_rotation"


def _pose_names(prefix: str) -> tuple[str, ...]:
    return tuple(
        [f"{prefix}.{axis}" for axis in "xyz"] + [f"{prefix}.rot6d.{index}" for index in range(6)]
    )


def _point_names(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}.{axis}" for axis in "xyz")


# Cosmos' human-hand action convention:
# camera(9), right wrist(9), right fingertips(15), left wrist(9), left fingertips(15).
ACTION_NAMES = (
    *_pose_names("camera"),
    *_pose_names("right_wrist"),
    *(
        name
        for finger in ("thumb", "index", "middle", "ring", "pinky")
        for name in _point_names(f"right_{finger}_tip")
    ),
    *_pose_names("left_wrist"),
    *(
        name
        for finger in ("thumb", "index", "middle", "ring", "pinky")
        for name in _point_names(f"left_{finger}_tip")
    ),
)

CAMERA_POSITION_NAMES = ("x", "y", "z")
CAMERA_ROTATION_NAMES = ("qx", "qy", "qz", "qw")
HAND_POSITION_NAMES = tuple(f"joint{joint}.{axis}" for joint in range(21) for axis in "xyz")
HAND_ROTATION_NAMES = tuple(
    f"joint{joint}.{component}" for joint in range(21) for component in ("qx", "qy", "qz", "qw")
)

STATE_NAMES = {
    CAMERA_POSITION_KEY: CAMERA_POSITION_NAMES,
    CAMERA_ROTATION_KEY: CAMERA_ROTATION_NAMES,
    HAND_RIGHT_POSITION_KEY: HAND_POSITION_NAMES,
    HAND_LEFT_POSITION_KEY: HAND_POSITION_NAMES,
    HAND_RIGHT_ROTATION_KEY: HAND_ROTATION_NAMES,
    HAND_LEFT_ROTATION_KEY: HAND_ROTATION_NAMES,
}

_STATE_DIMS = {
    CAMERA_POSITION_KEY: 3,
    CAMERA_ROTATION_KEY: 4,
    HAND_RIGHT_POSITION_KEY: 63,
    HAND_LEFT_POSITION_KEY: 63,
    HAND_RIGHT_ROTATION_KEY: 84,
    HAND_LEFT_ROTATION_KEY: 84,
}


def make_lerobot_features(
    camera_shapes: Mapping[str, tuple[int, int, int]], *, use_videos: bool = True
) -> dict[str, dict[str, Any]]:
    """Build LeRobot features from six HWC camera shapes.

    ``camera_shapes`` is keyed by either ``camera0`` ... ``camera5`` or the
    corresponding canonical ``observation.images.camera*`` feature name.
    LeRobot image feature shapes are emitted as CHW, while frame image values
    remain HWC arrays as required by ``LeRobotDataset.add_frame``.
    """

    normalized_shapes: dict[str, tuple[int, int, int]] = {}
    for index, feature_key in enumerate(IMAGE_KEYS):
        short_key = f"camera{index}"
        if feature_key in camera_shapes:
            shape = camera_shapes[feature_key]
        elif short_key in camera_shapes:
            shape = camera_shapes[short_key]
        else:
            raise ValueError(f"Missing image shape for {short_key}.")
        if len(shape) != 3 or shape[2] != 3 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError(f"{short_key} must have a positive HWC RGB shape, got {shape}.")
        normalized_shapes[feature_key] = tuple(int(value) for value in shape)

    features: dict[str, dict[str, Any]] = {
        "action": {
            "dtype": "float32",
            "shape": (57,),
            "names": list(ACTION_NAMES),
        }
    }
    image_dtype = "video" if use_videos else "image"
    for feature_key in IMAGE_KEYS:
        height, width, channels = normalized_shapes[feature_key]
        features[feature_key] = {
            "dtype": image_dtype,
            "shape": (channels, height, width),
            "names": ["channels", "height", "width"],
        }

    main_shape = normalized_shapes[IMAGE_KEYS[2]]
    height, width, channels = main_shape
    features[MAIN_IMAGE_KEY] = {
        "dtype": image_dtype,
        "shape": (channels, height, width),
        "names": ["channels", "height", "width"],
    }
    for key, size in _STATE_DIMS.items():
        features[key] = {
            "dtype": "float32",
            "shape": (size,),
            "names": list(STATE_NAMES[key]),
        }
    return features


def _load_lerobot_dataset_class() -> type[Any]:
    errors: list[ImportError] = []
    for module_name in (
        "lerobot.datasets.lerobot_dataset",
        "lerobot.common.datasets.lerobot_dataset",
    ):
        try:
            module = importlib.import_module(module_name)
            return module.LeRobotDataset
        except ImportError as error:
            errors.append(error)
    raise RuntimeError(
        "Missing LeRobot. Install it in this Python environment (for example, "
        "`pip install lerobot`) before exporting."
    ) from errors[-1]


def _record_value(record: Mapping[str, Any], key: str) -> Any:
    if key in record:
        return record[key]
    state = record.get("state")
    if isinstance(state, Mapping):
        short_key = key.removeprefix("observation.state.")
        if key in state:
            return state[key]
        if short_key in state:
            return state[short_key]
    raise KeyError(key)


def _image_value(record: Mapping[str, Any], camera_index: int) -> Any:
    feature_key = IMAGE_KEYS[camera_index]
    short_key = f"camera{camera_index}"
    if feature_key in record:
        return record[feature_key]
    if short_key in record:
        return record[short_key]

    images = record.get("images")
    if isinstance(images, Mapping):
        for key in (feature_key, short_key, camera_index, str(camera_index)):
            if key in images:
                return images[key]
    elif isinstance(images, (list, tuple)) and len(images) == CAMERA_COUNT:
        return images[camera_index]
    raise KeyError(feature_key)


def _float32_vector(value: Any, size: int, key: str, frame_index: int) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != (size,):
        raise ValueError(
            f"Frame {frame_index} field {key!r} must have shape {(size,)}, got {array.shape}."
        )
    if array.dtype.kind not in "fiu":
        raise TypeError(
            f"Frame {frame_index} field {key!r} must be a real numeric array, "
            f"got dtype {array.dtype}."
        )
    if not np.isfinite(array).all():
        raise ValueError(f"Frame {frame_index} field {key!r} contains non-finite values.")
    return array.astype(np.float32, copy=False)


def _prepare_frame(
    record: Mapping[str, Any],
    frame_index: int,
    *,
    task: str,
    main_camera: int,
    expected_shapes: Mapping[str, tuple[int, int, int]] | None,
) -> tuple[dict[str, Any], dict[str, tuple[int, int, int]]]:
    if not isinstance(record, Mapping):
        raise TypeError(f"Frame {frame_index} must be a mapping, got {type(record).__name__}.")

    try:
        action = record["action"]
    except KeyError as error:
        raise ValueError(f"Frame {frame_index} is missing required field 'action'.") from error

    prepared: dict[str, Any] = {
        "action": _float32_vector(action, 57, "action", frame_index),
        "task": task,
    }
    shapes: dict[str, tuple[int, int, int]] = {}
    for camera_index, feature_key in enumerate(IMAGE_KEYS):
        try:
            image = _image_value(record, camera_index)
        except KeyError as error:
            raise ValueError(
                f"Frame {frame_index} is missing image camera{camera_index}."
            ) from error
        if not isinstance(image, np.ndarray):
            raise TypeError(
                f"Frame {frame_index} image camera{camera_index} must be a numpy array."
            )
        if image.dtype != np.uint8:
            raise TypeError(
                f"Frame {frame_index} image camera{camera_index} must have dtype uint8, "
                f"got {image.dtype}."
            )
        if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] <= 0 or image.shape[1] <= 0:
            raise ValueError(
                f"Frame {frame_index} image camera{camera_index} must be non-empty HWC RGB, "
                f"got shape {image.shape}."
            )
        shape = tuple(int(value) for value in image.shape)
        if expected_shapes is not None and shape != expected_shapes[feature_key]:
            raise ValueError(
                f"Frame {frame_index} image camera{camera_index} changed shape from "
                f"{expected_shapes[feature_key]} to {shape}."
            )
        prepared[feature_key] = image
        shapes[feature_key] = shape
    prepared[MAIN_IMAGE_KEY] = prepared[IMAGE_KEYS[main_camera]]

    for key, size in _STATE_DIMS.items():
        try:
            value = _record_value(record, key)
        except KeyError as error:
            raise ValueError(f"Frame {frame_index} is missing required field {key!r}.") from error
        prepared[key] = _float32_vector(value, size, key, frame_index)
    return prepared, shapes


def _remove_existing_output(root: Path, overwrite: bool) -> None:
    if not (root.exists() or root.is_symlink()):
        return
    if not overwrite:
        raise FileExistsError(
            f"Output path already exists: {root}. Pass overwrite=True to replace it."
        )
    if root.resolve(strict=False) == Path(root.anchor):
        raise ValueError(f"Refusing to overwrite filesystem root: {root}.")
    if root.is_symlink() or root.is_file():
        root.unlink()
    else:
        shutil.rmtree(root)


def export_lerobot_episodes(
    episodes: Iterable[Iterable[Mapping[str, Any]]],
    output_dir: str | Path,
    *,
    fps: int | float,
    repo_id: str = DEFAULT_REPO_ID,
    task: str = DEFAULT_TASK,
    robot_type: str = DEFAULT_ROBOT_TYPE,
    main_camera: int = 2,
    use_videos: bool = True,
    overwrite: bool = False,
    image_writer_processes: int = 0,
    image_writer_threads: int = 4,
    batch_encoding_size: int = 1,
    video_codec: str = "h264",
) -> Any:
    """Write prepared episodes and return the ``LeRobotDataset`` instance.

    Each record must contain ``action`` and the canonical image/state feature
    keys.  As a convenience, images may instead be supplied under ``images`` as
    a six-item sequence or camera-keyed mapping, and state values may be placed
    in a ``state`` mapping using names without the ``observation.state.`` prefix.
    All numeric vectors are checked for shape/finiteness and stored as float32.
    Images must be HWC RGB uint8 arrays and retain a fixed per-camera resolution.
    Empty episodes are skipped; every non-empty input episode gets one
    ``save_episode`` call so gaps never bridge episode boundaries.
    """

    if (
        isinstance(fps, bool)
        or not isinstance(fps, Real)
        or not math.isfinite(float(fps))
        or fps <= 0
    ):
        raise ValueError(f"fps must be a finite positive number, got {fps!r}.")
    if not float(fps).is_integer():
        raise ValueError(f"LeRobot export requires an integer fps, got {fps!r}.")
    fps = int(fps)
    if (
        isinstance(main_camera, bool)
        or not isinstance(main_camera, int)
        or not 0 <= main_camera < CAMERA_COUNT
    ):
        raise ValueError(f"main_camera must be an integer from 0 to 5, got {main_camera!r}.")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be a non-empty string.")
    if isinstance(episodes, Mapping):
        raise TypeError("episodes must be an iterable of episode iterables.")

    episodes_iterator = iter(episodes)
    first_episode_index = -1
    first_records: Any = None
    first_frame: dict[str, Any] | None = None
    camera_shapes: dict[str, tuple[int, int, int]] | None = None
    for first_episode_index, episode in enumerate(episodes_iterator):
        if isinstance(episode, Mapping):
            raise TypeError(
                f"Episode {first_episode_index} must be an iterable of frame mappings, "
                "not one mapping."
            )
        records = iter(episode)
        try:
            first_record = next(records)
        except StopIteration:
            continue
        first_frame, camera_shapes = _prepare_frame(
            first_record,
            0,
            task=task,
            main_camera=main_camera,
            expected_shapes=None,
        )
        first_records = records
        break
    if first_frame is None or camera_shapes is None:
        raise ValueError("Cannot export an empty episode collection.")

    features = make_lerobot_features(camera_shapes, use_videos=use_videos)
    # main can select any camera, including one with a different resolution.
    main_height, main_width, main_channels = camera_shapes[IMAGE_KEYS[main_camera]]
    features[MAIN_IMAGE_KEY]["shape"] = (main_channels, main_height, main_width)

    dataset_class = _load_lerobot_dataset_class()
    root = Path(output_dir).expanduser()
    _remove_existing_output(root, overwrite)
    root.parent.mkdir(parents=True, exist_ok=True)

    dataset = dataset_class.create(
        repo_id=repo_id,
        root=root,
        fps=fps,
        robot_type=robot_type,
        features=features,
        use_videos=use_videos,
        image_writer_processes=image_writer_processes,
        image_writer_threads=image_writer_threads,
        batch_encoding_size=batch_encoding_size,
        vcodec=video_codec,
    )

    def add_episode(
        episode_index: int,
        initial_frame: dict[str, Any],
        remaining_records: Iterable[Mapping[str, Any]],
    ) -> None:
        dataset.add_frame(initial_frame)
        for frame_index, record in enumerate(remaining_records, start=1):
            try:
                prepared, _ = _prepare_frame(
                    record,
                    frame_index,
                    task=task,
                    main_camera=main_camera,
                    expected_shapes=camera_shapes,
                )
            except (TypeError, ValueError) as error:
                raise type(error)(f"Episode {episode_index}: {error}") from error
            dataset.add_frame(prepared)
        dataset.save_episode()

    add_episode(first_episode_index, first_frame, first_records)
    for episode_index, episode in enumerate(episodes_iterator, start=first_episode_index + 1):
        if isinstance(episode, Mapping):
            raise TypeError(
                f"Episode {episode_index} must be an iterable of frame mappings, not one mapping."
            )
        records = iter(episode)
        try:
            first_record = next(records)
        except StopIteration:
            continue
        try:
            episode_first_frame, _ = _prepare_frame(
                first_record,
                0,
                task=task,
                main_camera=main_camera,
                expected_shapes=camera_shapes,
            )
        except (TypeError, ValueError) as error:
            raise type(error)(f"Episode {episode_index}: {error}") from error
        add_episode(episode_index, episode_first_frame, records)
    dataset.finalize()
    return dataset


def export_lerobot_dataset(
    frames: Iterable[Mapping[str, Any]],
    output_dir: str | Path,
    *,
    fps: int | float,
    repo_id: str = DEFAULT_REPO_ID,
    task: str = DEFAULT_TASK,
    robot_type: str = DEFAULT_ROBOT_TYPE,
    main_camera: int = 2,
    use_videos: bool = True,
    overwrite: bool = False,
    image_writer_processes: int = 0,
    image_writer_threads: int = 4,
    batch_encoding_size: int = 1,
    video_codec: str = "h264",
) -> Any:
    """Write one prepared episode; see :func:`export_lerobot_episodes`."""

    if isinstance(frames, Mapping):
        raise TypeError("frames must be an iterable of frame mappings, not one mapping.")
    return export_lerobot_episodes(
        [frames],
        output_dir,
        fps=fps,
        repo_id=repo_id,
        task=task,
        robot_type=robot_type,
        main_camera=main_camera,
        use_videos=use_videos,
        overwrite=overwrite,
        image_writer_processes=image_writer_processes,
        image_writer_threads=image_writer_threads,
        batch_encoding_size=batch_encoding_size,
        video_codec=video_codec,
    )


export_episode = export_lerobot_dataset


__all__ = [
    "ACTION_NAMES",
    "CAMERA_POSITION_NAMES",
    "CAMERA_ROTATION_NAMES",
    "HAND_POSITION_NAMES",
    "HAND_ROTATION_NAMES",
    "STATE_NAMES",
    "export_episode",
    "export_lerobot_dataset",
    "export_lerobot_episodes",
    "make_lerobot_features",
]
