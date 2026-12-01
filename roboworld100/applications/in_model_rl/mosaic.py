from __future__ import annotations

from collections.abc import Mapping

import numpy as np

CAMERA_NAMES = ("left_eye", "right_eye", "left_wrist", "right_wrist")
DETECTION_VIEW_MODES = ("mosaic", *CAMERA_NAMES)
SOURCE_SHAPE = (540, 960, 3)
MOSAIC_SHAPE = (352, 640, 3)
WRIST_VIEW_SHAPE = (168, 320, 3)
WRIST_PAIR_SHAPE = (168, 640, 3)


def _resize_area(image: np.ndarray, width: int = 320, height: int = 180) -> np.ndarray:
    try:
        import cv2

        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    except ImportError:
        # Tests and metadata-only commands do not require OpenCV. This deterministic
        # nearest-neighbour path is not used by the production Cosmos worker.
        y = np.linspace(0, image.shape[0] - 1, height).astype(np.int64)
        x = np.linspace(0, image.shape[1] - 1, width).astype(np.int64)
        return image[y[:, None], x[None, :]]


def compose_tianji_mosaic(views: Mapping[str, np.ndarray]) -> np.ndarray:
    missing = set(CAMERA_NAMES) - set(views)
    if missing:
        raise ValueError(f"missing Tianji camera views: {sorted(missing)}")
    resized: dict[str, np.ndarray] = {}
    for name in CAMERA_NAMES:
        image = np.asarray(views[name])
        if image.shape != SOURCE_SHAPE or image.dtype != np.uint8:
            raise ValueError(
                f"{name} must be uint8 {SOURCE_SHAPE}, got {image.dtype} {image.shape}"
            )
        resized[name] = _resize_area(image)
    top = np.concatenate((resized["left_eye"], resized["right_eye"]), axis=1)
    bottom = np.concatenate((resized["left_wrist"], resized["right_wrist"]), axis=1)
    unpadded = np.concatenate((top, bottom), axis=0)[:-12]
    mosaic = np.pad(unpadded, ((2, 2), (0, 0), (0, 0)), mode="reflect")
    if mosaic.shape != MOSAIC_SHAPE:
        raise AssertionError(f"unexpected mosaic shape {mosaic.shape}")
    return np.ascontiguousarray(mosaic)


def compose_detection_frame(views: Mapping[str, np.ndarray], mode: str = "mosaic") -> np.ndarray:
    """Build one RoboMeter frame while keeping its fixed 352x640 input contract."""

    if mode not in DETECTION_VIEW_MODES:
        raise ValueError(f"unsupported detection view mode {mode!r}")
    if mode == "mosaic":
        return compose_tianji_mosaic(views)
    if mode not in views:
        raise ValueError(f"missing Tianji camera view: {mode}")
    image = np.asarray(views[mode])
    if image.shape != SOURCE_SHAPE or image.dtype != np.uint8:
        raise ValueError(f"{mode} must be uint8 {SOURCE_SHAPE}, got {image.dtype} {image.shape}")
    frame = _resize_area(image, width=MOSAIC_SHAPE[1], height=MOSAIC_SHAPE[0])
    return np.ascontiguousarray(frame)


def split_tianji_mosaic(frame: np.ndarray) -> dict[str, np.ndarray]:
    frame = np.asarray(frame)
    if frame.shape != MOSAIC_SHAPE or frame.dtype != np.uint8:
        raise ValueError(f"mosaic must be uint8 {MOSAIC_SHAPE}, got {frame.dtype} {frame.shape}")
    unpadded = frame[2:350]
    return {
        "left_eye": np.ascontiguousarray(unpadded[:180, :320]),
        "right_eye": np.ascontiguousarray(unpadded[:180, 320:]),
        "left_wrist": np.ascontiguousarray(unpadded[180:, :320]),
        "right_wrist": np.ascontiguousarray(unpadded[180:, 320:]),
    }


def compose_wrist_pair_from_mosaic(frame: np.ndarray) -> np.ndarray:
    """Extract the exact left-then-right wrist pixels from a Tianji mosaic."""

    views = split_tianji_mosaic(frame)
    pair = np.concatenate((views["left_wrist"], views["right_wrist"]), axis=1)
    if pair.shape != WRIST_PAIR_SHAPE:
        raise AssertionError(f"unexpected wrist-pair shape {pair.shape}")
    return np.ascontiguousarray(pair)


def split_wrist_pair(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split one left-then-right wrist pair without resizing either camera."""

    value = np.asarray(frame)
    if value.shape != WRIST_PAIR_SHAPE or value.dtype != np.uint8:
        raise ValueError(
            f"wrist pair must be uint8 {WRIST_PAIR_SHAPE}, got {value.dtype} {value.shape}"
        )
    width = WRIST_VIEW_SHAPE[1]
    return np.ascontiguousarray(value[:, :width]), np.ascontiguousarray(value[:, width:])


def normalize_policy_view(view: np.ndarray) -> np.ndarray:
    view = np.asarray(view)
    if view.dtype == np.uint8:
        return view.astype(np.float32) / 255.0
    result = view.astype(np.float32, copy=False)
    if not np.isfinite(result).all() or result.min() < 0 or result.max() > 1:
        raise ValueError("policy view must be finite and in [0,1]")
    return result
