"""Six-camera Ultralytics hand detector with isolated tracker state."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from os import PathLike
from typing import Any

import numpy as np

from .tracking import BBoxDetection, select_frame_detections

CAMERA_NAMES = tuple(f"camera{index}" for index in range(6))
EXPECTED_CLASS_NAMES = {0: "left", 1: "right"}
DEFAULT_CONFIDENCE = 0.3

ModelFactory = Callable[[str], Any]


def _load_ultralytics_model(weights: str) -> Any:
    """Import Ultralytics only when a real model is requested."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on inference extra
        raise RuntimeError(
            "Ultralytics is required for hand detection; install the inference extra"
        ) from exc
    return YOLO(weights)


def _class_names(model: Any) -> dict[int, str]:
    names = model.names
    if isinstance(names, Mapping):
        try:
            return {int(class_id): name for class_id, name in names.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError("detector class names must be exactly 0=left, 1=right") from exc
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)):
        return dict(enumerate(names))
    raise ValueError("detector class names must be exactly 0=left, 1=right")


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _result_rows(result: Any) -> np.ndarray:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return np.empty((0, 7), dtype=np.float64)

    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    confidence = _to_numpy(boxes.conf).reshape(-1)
    class_id = _to_numpy(boxes.cls).reshape(-1)
    if not (len(xyxy) == len(confidence) == len(class_id)):
        raise ValueError("Ultralytics result contains inconsistent box arrays")

    track_ids = getattr(boxes, "id", None)
    if track_ids is None:
        ids = np.full(len(xyxy), np.nan, dtype=np.float64)
    else:
        ids = _to_numpy(track_ids).reshape(-1)
        if len(ids) != len(xyxy):
            raise ValueError("Ultralytics result contains inconsistent track IDs")
    return np.column_stack((xyxy, confidence, class_id, ids)).astype(np.float64, copy=False)


class SixCameraHandDetector:
    """Run one persistent Ultralytics tracker per Ego6 camera.

    A separate model instance is created for every camera because Ultralytics
    keeps tracker state on the model predictor. This prevents track IDs and
    temporal state from leaking between camera streams.
    """

    def __init__(
        self,
        weights: str | PathLike[str],
        *,
        conf: float = DEFAULT_CONFIDENCE,
        device: str | int | None = None,
        camera_names: Sequence[str] = CAMERA_NAMES,
        model_factory: ModelFactory | None = None,
    ) -> None:
        if len(camera_names) != 6 or len(set(camera_names)) != 6:
            raise ValueError("exactly six unique camera names are required")
        if not 0.0 <= conf <= 1.0:
            raise ValueError("conf must be between zero and one")

        self.conf = float(conf)
        self.device = device
        self.camera_names = tuple(camera_names)
        factory = model_factory or _load_ultralytics_model
        weight_path = str(weights)
        self._models: dict[str, Any] = {}
        for name in self.camera_names:
            model = factory(weight_path)
            if _class_names(model) != EXPECTED_CLASS_NAMES:
                raise ValueError("detector class names must be exactly 0=left, 1=right")
            self._models[name] = model

    def detect(
        self, camera_name: str, image: Any
    ) -> tuple[BBoxDetection | None, BBoxDetection | None]:
        """Track and select the best left and right hand for one camera frame."""
        try:
            model = self._models[camera_name]
        except KeyError as exc:
            raise KeyError(f"unknown camera {camera_name!r}") from exc

        track_kwargs = dict(
            source=image,
            conf=self.conf,
            persist=True,
            verbose=False,
            classes=[0, 1],
        )
        if self.device is not None:
            track_kwargs["device"] = self.device
        results = model.track(**track_kwargs)
        iterator = iter(results)
        result = next(iterator, None)
        if result is None:
            rows = np.empty((0, 7), dtype=np.float64)
        else:
            rows = _result_rows(result)
        return select_frame_detections(rows)


__all__ = [
    "CAMERA_NAMES",
    "DEFAULT_CONFIDENCE",
    "SixCameraHandDetector",
]
