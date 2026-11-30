"""Six-camera reprojection visualization and MP4 output.

The rendering functions in this module deliberately consume arrays rather than
capture or inference objects.  A world-space point is always transformed by the
full inverse of ``T_world_camera`` before it is passed to the original Double
Sphere camera model.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import DoubleSphereCamera, invert_rigid, transform_points

CAMERA_COUNT = 6
SIDE_NAMES = ("left", "right")
MOSAIC_CAMERA_LAYOUT = ((1, 4), (2, 3), (0, 5))

# wrist, then four joints for each of thumb, index, middle, ring, and pinky.
HAND_SKELETON = tuple(
    edge
    for start in (1, 5, 9, 13, 17)
    for edge in (
        (0, start),
        (start, start + 1),
        (start + 1, start + 2),
        (start + 2, start + 3),
    )
)

_PREDICTION_COLORS = ((0, 210, 255), (80, 230, 80))  # BGR: left, right
_GT_COLORS = ((255, 120, 255), (255, 190, 40))
_SOURCE_NAMES = {0: "missing", 1: "raw", 2: "repaired"}


def _opencv() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on runtime dependency
        raise RuntimeError("OpenCV is required for visualization and MP4 output") from exc
    return cv2


def project_world_points(
    camera: DoubleSphereCamera,
    transform_world_camera: np.ndarray,
    points_world: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points through ``world -> camera -> Double Sphere``.

    ``transform_world_camera`` maps camera coordinates into world coordinates.
    Invalid input points, points outside the Double Sphere projection domain, and
    points outside the sensor all receive a false validity flag.  Model-valid
    pixels outside the image remain in ``pixels`` for diagnostics.
    """

    transform = np.asarray(transform_world_camera, dtype=np.float64)
    points = np.asarray(points_world, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"transform_world_camera must have shape (4, 4), got {transform.shape}")
    if points.ndim < 1 or points.shape[-1] != 3:
        raise ValueError(f"points_world must end in three coordinates, got {points.shape}")

    finite = np.all(np.isfinite(points), axis=-1)
    safe_points = np.where(finite[..., None], points, 0.0)
    camera_points = transform_points(invert_rigid(transform), safe_points)
    camera_points = np.where(finite[..., None], camera_points, np.array([0.0, 0.0, 1.0]))
    pixels, model_valid = camera.project(camera_points)
    valid = finite & model_valid & camera.in_image(pixels)
    pixels = np.where(finite[..., None] & model_valid[..., None], pixels, np.nan)
    return pixels, valid


def _as_side_array(value: Any, trailing_shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value)
    expected = (2, *trailing_shape)
    if array.shape != expected:
        raise ValueError(f"{name} must have shape {expected}, got {array.shape}")
    return array


def _boxes(value: Any | None, name: str) -> np.ndarray:
    if value is None:
        return np.full((2, CAMERA_COUNT, 4), np.nan, dtype=np.float64)
    return _as_side_array(value, (CAMERA_COUNT, 4), name).astype(np.float64, copy=False)


def _source_text(value: Any) -> str:
    try:
        numeric = int(value)
    except (TypeError, ValueError, OverflowError):
        return str(value)
    return _SOURCE_NAMES.get(numeric, str(numeric))


def _metric_text(value: Any | None, side: int, camera_index: int | None = None) -> str:
    if value is None:
        return "n/a"
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        selected = array.reshape(1)
    elif array.shape[0] == 2:
        selected = array[side]
        if camera_index is not None and np.ndim(selected) > 0:
            if np.shape(selected)[0] != CAMERA_COUNT:
                raise ValueError("per-camera metrics must have shape (2, 6)")
            selected = selected[camera_index]
        selected = np.ravel(selected)
    else:
        raise ValueError("per-hand metrics must be scalar or have first dimension 2")
    finite = selected[np.isfinite(selected)]
    return f"{float(finite.mean()):.3f}" if finite.size else "n/a"


def _scaled_point(point: np.ndarray, scale_x: float, scale_y: float) -> tuple[int, int]:
    return int(round(float(point[0]) * scale_x)), int(round(float(point[1]) * scale_y))


def _draw_dashed_line(
    image: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
    color: tuple[int, int, int],
    *,
    thickness: int = 1,
    dash_length: float = 7.0,
) -> None:
    cv2 = _opencv()
    delta = np.asarray(end, dtype=np.float64) - np.asarray(start, dtype=np.float64)
    length = float(np.linalg.norm(delta))
    if length < 1.0:
        return
    direction = delta / length
    offset = 0.0
    while offset < length:
        dash_end = min(offset + dash_length, length)
        first = np.rint(np.asarray(start) + direction * offset).astype(int)
        second = np.rint(np.asarray(start) + direction * dash_end).astype(int)
        cv2.line(image, tuple(first), tuple(second), color, thickness, cv2.LINE_AA)
        offset += dash_length * 2.0


def _draw_hand(
    image: np.ndarray,
    pixels: np.ndarray,
    visible: np.ndarray,
    color: tuple[int, int, int],
    scale_x: float,
    scale_y: float,
    *,
    dashed: bool,
) -> None:
    cv2 = _opencv()
    locations = [
        _scaled_point(point, scale_x, scale_y) if np.all(np.isfinite(point)) else (0, 0)
        for point in pixels
    ]
    thickness = max(1, int(round(min(scale_x, scale_y) * 2.0)))
    for first, second in HAND_SKELETON:
        if not (visible[first] and visible[second]):
            continue
        if dashed:
            _draw_dashed_line(
                image, locations[first], locations[second], color, thickness=thickness
            )
        else:
            cv2.line(image, locations[first], locations[second], color, thickness, cv2.LINE_AA)
    for index, location in enumerate(locations):
        if visible[index]:
            cv2.circle(image, location, max(1, thickness + 1), color, -1, cv2.LINE_AA)


def _draw_box(
    image: np.ndarray,
    box: np.ndarray,
    color: tuple[int, int, int],
    scale_x: float,
    scale_y: float,
    *,
    thickness: int,
) -> bool:
    cv2 = _opencv()
    if box.shape != (4,) or not np.all(np.isfinite(box)) or box[2] <= box[0] or box[3] <= box[1]:
        return False
    first = _scaled_point(box[:2], scale_x, scale_y)
    second = _scaled_point(box[2:], scale_x, scale_y)
    cv2.rectangle(image, first, second, color, thickness, cv2.LINE_AA)
    return True


def render_mosaic_frame(
    frames_bgr: Sequence[np.ndarray],
    cameras: Sequence[DoubleSphereCamera],
    transforms_world_camera: Sequence[np.ndarray],
    joints_world: np.ndarray,
    *,
    raw_bboxes: np.ndarray | None = None,
    clean_bboxes: np.ndarray | None = None,
    bbox_source: np.ndarray | None = None,
    valid: np.ndarray | Sequence[bool] = (True, True),
    view_counts: np.ndarray | Sequence[int] = (0, 0),
    timestamp_ns: int = 0,
    relative_error: np.ndarray | float | None = None,
    in_bbox_ratio: np.ndarray | float | None = None,
    gt_joints_world: np.ndarray | None = None,
    tile_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Render a half-resolution, two-column by three-row BGR mosaic.

    Rows contain ``(camera1, camera4)``, ``(camera2, camera3)``, and
    ``(camera0, camera5)``. Input arrays remain indexed by camera ID, so the
    fixed display layout does not change projection or annotation semantics.

    Array conventions are ``joints_world[side, 21, xyz]``,
    ``*_bboxes[side, camera, xyxy]``, and ``bbox_source[side, camera]``.
    Prediction skeletons are solid; optional ground truth is overlaid using
    different colors and dashed bones.
    """

    cv2 = _opencv()

    if (
        len(frames_bgr) != CAMERA_COUNT
        or len(cameras) != CAMERA_COUNT
        or len(transforms_world_camera) != CAMERA_COUNT
    ):
        raise ValueError("exactly six frames, cameras, and camera transforms are required")

    joints = _as_side_array(joints_world, (21, 3), "joints_world").astype(np.float64, copy=False)
    gt_joints = None
    if gt_joints_world is not None:
        gt_joints = _as_side_array(gt_joints_world, (21, 3), "gt_joints_world").astype(
            np.float64, copy=False
        )
    raw = _boxes(raw_bboxes, "raw_bboxes")
    clean = raw if clean_bboxes is None else _boxes(clean_bboxes, "clean_bboxes")
    sources = (
        np.zeros((2, CAMERA_COUNT), dtype=np.int8)
        if bbox_source is None
        else _as_side_array(bbox_source, (CAMERA_COUNT,), "bbox_source")
    )
    hand_valid = _as_side_array(valid, (), "valid").astype(bool, copy=False)
    counts = _as_side_array(view_counts, (), "view_counts")

    normalized_frames: list[np.ndarray] = []
    for index, frame in enumerate(frames_bgr):
        image = np.asarray(frame)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"frame {index} must be an HxWx3 BGR array, got {image.shape}")
        if image.dtype != np.uint8:
            raise ValueError(f"frame {index} must have dtype uint8, got {image.dtype}")
        normalized_frames.append(image)

    source_height, source_width = normalized_frames[0].shape[:2]
    if any(frame.shape[:2] != (source_height, source_width) for frame in normalized_frames):
        raise ValueError("all six source frames must have the same width and height")
    if source_width < 2 or source_height < 2:
        raise ValueError("source frames must be at least 2x2 pixels")
    tile_width = source_width // 2
    tile_height = source_height // 2
    if tile_size is not None:
        requested_size = tuple(map(int, tile_size))
        if requested_size != (tile_width, tile_height):
            raise ValueError(
                "tile_size must equal exactly half the source frame size "
                f"{(tile_width, tile_height)}, got {requested_size}"
            )

    rendered: list[np.ndarray] = []
    for camera_index, (frame, camera, transform) in enumerate(
        zip(normalized_frames, cameras, transforms_world_camera, strict=True)
    ):
        tile = cv2.resize(frame, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        scale_x = tile_width / float(camera.width)
        scale_y = tile_height / float(camera.height)

        # A dim outline preserves the detector output when a repaired box is used.
        for side in range(2):
            _draw_box(
                tile,
                raw[side, camera_index],
                (130, 130, 130),
                scale_x,
                scale_y,
                thickness=1,
            )
            source = _source_text(sources[side, camera_index])
            clean_color = _PREDICTION_COLORS[side]
            if source == "repaired":
                clean_color = tuple(int(channel * 0.75) for channel in clean_color)
            _draw_box(
                tile,
                clean[side, camera_index],
                clean_color,
                scale_x,
                scale_y,
                thickness=2,
            )

        for side in range(2):
            if hand_valid[side]:
                pixels, visible = project_world_points(camera, transform, joints[side])
                _draw_hand(
                    tile,
                    pixels,
                    visible,
                    _PREDICTION_COLORS[side],
                    scale_x,
                    scale_y,
                    dashed=False,
                )
            if gt_joints is not None and np.any(np.all(np.isfinite(gt_joints[side]), axis=-1)):
                pixels, visible = project_world_points(camera, transform, gt_joints[side])
                _draw_hand(
                    tile,
                    pixels,
                    visible,
                    _GT_COLORS[side],
                    scale_x,
                    scale_y,
                    dashed=True,
                )

        font_scale = max(0.34, min(tile_width / 900.0, tile_height / 700.0))
        line_height = max(13, int(round(22 * font_scale)))
        text_lines = [
            f"camera{camera_index}  t={int(timestamp_ns)} ns",
            (
                f"L valid={int(hand_valid[0])} views={int(counts[0])} "
                f"src={_source_text(sources[0, camera_index])} "
                f"err={_metric_text(relative_error, 0)} "
                f"in-box={_metric_text(in_bbox_ratio, 0, camera_index)}"
            ),
            (
                f"R valid={int(hand_valid[1])} views={int(counts[1])} "
                f"src={_source_text(sources[1, camera_index])} "
                f"err={_metric_text(relative_error, 1)} "
                f"in-box={_metric_text(in_bbox_ratio, 1, camera_index)}"
            ),
        ]
        for line_index, label in enumerate(text_lines):
            y = 15 + line_index * line_height
            cv2.putText(
                tile,
                label,
                (5, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                tile,
                label,
                (5, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
        rendered.append(tile)

    return np.vstack(
        [
            np.hstack([rendered[camera_index] for camera_index in row])
            for row in MOSAIC_CAMERA_LAYOUT
        ]
    )


class MP4Sink:
    """Lazy ffmpeg H.264 MP4 writer with atomic destination replacement."""

    def __init__(
        self,
        path: str | Path,
        *,
        fps: float = 30.0,
        frame_size: tuple[int, int] | None = None,
        crf: int = 23,
        ffmpeg: str = "ffmpeg",
    ) -> None:
        if fps <= 0 or not np.isfinite(fps):
            raise ValueError("fps must be finite and positive")
        if frame_size is not None and (len(frame_size) != 2 or min(frame_size) <= 0):
            raise ValueError("frame_size must contain positive width and height")
        if not isinstance(crf, int) or not 0 <= crf <= 51:
            raise ValueError("crf must be an integer in [0, 51]")
        if not ffmpeg:
            raise ValueError("ffmpeg executable must be non-empty")
        self.path = Path(path)
        self.fps = float(fps)
        self.frame_size = None if frame_size is None else tuple(map(int, frame_size))
        self.crf = crf
        self.ffmpeg = str(ffmpeg)
        self._process: subprocess.Popen[bytes] | None = None
        self._temporary_path: Path | None = None

    def _open(self, frame_size: tuple[int, int]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.path.parent,
            prefix=f".{self.path.stem}.",
            suffix=".tmp.mp4",
            delete=False,
        ) as temporary:
            self._temporary_path = Path(temporary.name)
        width, height = frame_size
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            f"{self.fps:g}",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self._temporary_path),
        ]
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            self._remove_temporary()
            raise RuntimeError(
                f"ffmpeg executable {self.ffmpeg!r} was not found; install ffmpeg "
                "with the libx264 encoder to write visualization MP4 files"
            ) from exc
        except OSError as exc:
            self._remove_temporary()
            raise RuntimeError(f"could not start ffmpeg for {self.path}: {exc}") from exc
        self.frame_size = frame_size

    def _remove_temporary(self) -> None:
        if self._temporary_path is not None:
            self._temporary_path.unlink(missing_ok=True)
            self._temporary_path = None

    @staticmethod
    def _read_stderr(process: subprocess.Popen[bytes]) -> str:
        if process.stderr is None:
            return ""
        payload = process.stderr.read()
        return payload.decode("utf-8", errors="replace").strip()

    def _failure(self, returncode: int, stderr: str) -> RuntimeError:
        detail = stderr or "no diagnostic output"
        return RuntimeError(
            f"ffmpeg failed to encode {self.path} (exit {returncode}). "
            f"Ensure the libx264 encoder is available. ffmpeg said: {detail}"
        )

    def write(self, frame_bgr: np.ndarray) -> None:
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("video frames must be HxWx3 uint8 BGR arrays")
        actual_size = (int(frame.shape[1]), int(frame.shape[0]))
        if self.frame_size is None:
            self._open(actual_size)
        elif actual_size != self.frame_size:
            raise ValueError(f"video frame size {actual_size} does not match {self.frame_size}")
        elif self._process is None:
            self._open(self.frame_size)
        assert self._process is not None and self._process.stdin is not None
        try:
            self._process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError) as exc:
            process = self._process
            stderr = self._read_stderr(process)
            returncode = process.wait()
            self._process = None
            self._remove_temporary()
            raise self._failure(returncode, stderr) from exc

    def close(self) -> None:
        if self._process is None:
            return
        process = self._process
        self._process = None
        assert process.stdin is not None
        process.stdin.close()
        stderr = self._read_stderr(process)
        returncode = process.wait()
        if returncode != 0:
            self._remove_temporary()
            raise self._failure(returncode, stderr)
        if self._temporary_path is None or not self._temporary_path.is_file():
            self._remove_temporary()
            raise RuntimeError(f"ffmpeg completed without producing {self.path}")
        self._temporary_path.replace(self.path)
        self._temporary_path = None

    def _abort(self) -> None:
        if self._process is not None:
            process = self._process
            self._process = None
            try:
                process.terminate()
            except OSError:
                pass
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            self._read_stderr(process)
            process.wait()
        self._remove_temporary()

    def __enter__(self) -> "MP4Sink":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self._abort()


# Descriptive aliases for callers that prefer the longer names.
render_six_camera_mosaic = render_mosaic_frame
MosaicVideoSink = MP4Sink


__all__ = [
    "CAMERA_COUNT",
    "HAND_SKELETON",
    "MOSAIC_CAMERA_LAYOUT",
    "MP4Sink",
    "MosaicVideoSink",
    "project_world_points",
    "render_mosaic_frame",
    "render_six_camera_mosaic",
]
