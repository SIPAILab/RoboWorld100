"""Stream synchronized Ego episodes to LeRobot, preserving capture gaps."""

from __future__ import annotations

import importlib
import shutil
from collections.abc import Iterable, Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from .action_representation import (
    CAMERA_POSITION_KEY,
    CAMERA_ROTATION_KEY,
    HAND_LEFT_POSITION_KEY,
    HAND_LEFT_ROTATION_KEY,
    HAND_RIGHT_POSITION_KEY,
    HAND_RIGHT_ROTATION_KEY,
)

DEFAULT_REPO_ID = "local/roboworld100-ego"
DEFAULT_TASK = "ego hand trajectory"
DEFAULT_ROBOT_TYPE = "ego"
CAMERA_COUNT = 6

IMAGE_KEYS = tuple(f"observation.images.camera{index}" for index in range(CAMERA_COUNT))
MAIN_IMAGE_KEY = "observation.images.main"


def _pose_names(prefix):
    return [f"{prefix}.{axis}" for axis in "xyz"] + [f"{prefix}.rot6d.{i}" for i in range(6)]


def _hand_names(side):
    tips = [
        f"{side}_{finger}_tip.{axis}"
        for finger in ("thumb", "index", "middle", "ring", "pinky")
        for axis in "xyz"
    ]
    return _pose_names(f"{side}_wrist") + tips


ACTION_NAMES = (*_pose_names("camera"), *_hand_names("right"), *_hand_names("left"))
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


def make_lerobot_features(camera_shapes, *, use_videos=True, main_camera=2):
    """Frame images are HWC. LeRobot metadata uses CHW."""
    features = {"action": dict(dtype="float32", shape=(57,), names=list(ACTION_NAMES))}
    for i, key in enumerate(IMAGE_KEYS):
        shape = camera_shapes.get(key, camera_shapes.get(f"camera{i}"))
        if shape is None or len(shape) != 3 or shape[2] != 3 or min(shape) < 1:
            raise ValueError(f"Missing or invalid HWC shape for camera{i}")
        height, width, channels = shape
        features[key] = dict(
            dtype="video" if use_videos else "image",
            shape=(channels, height, width),
            names=["channels", "height", "width"],
        )
    features[MAIN_IMAGE_KEY] = features[IMAGE_KEYS[main_camera]].copy()
    for key, names in STATE_NAMES.items():
        features[key] = dict(dtype="float32", shape=(len(names),), names=list(names))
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


def _prepare_frame(record, task, main_camera, shapes):
    frame = {"task": task}
    images = record.get("images", record)
    for i, key in enumerate(IMAGE_KEYS):
        if isinstance(images, Mapping):
            keys = (key, f"camera{i}", i, str(i))
            image = next((images[k] for k in keys if k in images), None)
        else:
            image = images[i]
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise ValueError(f"Missing or invalid uint8 camera{i} image")
        if shapes and image.shape != shapes[key]:
            raise ValueError(f"camera{i} changed resolution")
        frame[key] = image
    frame[MAIN_IMAGE_KEY] = frame[IMAGE_KEYS[main_camera]]
    state = record.get("state", record)
    for key, names in (("action", ACTION_NAMES), *STATE_NAMES.items()):
        short = key.removeprefix("observation.state.")
        value = record.get(key, state.get(key, state.get(short)))
        array = np.asarray(value)
        if (
            array.shape != (len(names),)
            or array.dtype.kind not in "fiu"
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Expected {len(names)} finite values for {key}")
        frame[key] = array.astype(np.float32, copy=False)
    return frame


def _remove_existing_output(root: Path, overwrite: bool) -> None:
    if not (root.exists() or root.is_symlink()):
        return
    if not overwrite:
        raise FileExistsError(
            f"Output path already exists: {root}. Pass overwrite=True to replace it."
        )
    if root.resolve() == Path(root.resolve().anchor):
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
    """Create the dataset on the first valid frame, saving each nonempty run once."""
    if (
        isinstance(fps, bool)
        or not isinstance(fps, Real)
        or fps <= 0
        or not float(fps).is_integer()
    ):
        raise ValueError("LeRobot export requires a positive integer FPS")
    if type(main_camera) is not int or main_camera not in range(CAMERA_COUNT):
        raise ValueError("Expected main camera 0..5")
    if not task.strip():
        raise ValueError("Expected a task label")

    def create(camera_shapes):
        features = make_lerobot_features(
            camera_shapes, use_videos=use_videos, main_camera=main_camera
        )
        dataset_class = _load_lerobot_dataset_class()
        root = Path(output_dir).expanduser()
        _remove_existing_output(root, overwrite)
        root.parent.mkdir(parents=True, exist_ok=True)

        return dataset_class.create(
            repo_id=repo_id,
            root=root,
            fps=int(fps),
            robot_type=robot_type,
            features=features,
            use_videos=use_videos,
            image_writer_processes=image_writer_processes,
            image_writer_threads=image_writer_threads,
            batch_encoding_size=batch_encoding_size,
            vcodec=video_codec,
        )

    dataset = shapes = None
    for records in episodes:
        has_frames = False
        for record in records:
            frame = _prepare_frame(record, task, main_camera, shapes)
            if dataset is None:
                shapes = {key: frame[key].shape for key in IMAGE_KEYS}
                dataset = create(shapes)
            dataset.add_frame(frame)
            has_frames = True
        if has_frames:
            dataset.save_episode()
    if dataset is None:
        raise ValueError("Cannot export an empty episode collection")
    dataset.finalize()
    return dataset


def export_lerobot_dataset(frames, output_dir, **options):
    return export_lerobot_episodes([frames], output_dir, **options)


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
