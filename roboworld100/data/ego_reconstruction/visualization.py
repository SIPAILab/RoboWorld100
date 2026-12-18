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

import cv2
import numpy as np

from .geometry import DoubleSphereCamera, invert_rigid, transform_points

CAMERA_COUNT = 6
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
    finite = np.all(np.isfinite(points), axis=-1)
    safe_points = np.where(finite[..., None], points, 0.0)
    camera_points = transform_points(invert_rigid(transform), safe_points)
    camera_points = np.where(finite[..., None], camera_points, np.array([0.0, 0.0, 1.0]))
    pixels, model_valid = camera.project(camera_points)
    valid = finite & model_valid & camera.in_image(pixels)
    pixels = np.where(finite[..., None] & model_valid[..., None], pixels, np.nan)
    return pixels, valid


def _metric_text(value, side, camera_index=None):
    if value is None:
        return "n/a"
    selected = np.asarray(value, dtype=np.float64)
    if selected.ndim:
        selected = selected[side]
    if camera_index is not None and np.ndim(selected):
        selected = selected[camera_index]
    finite = np.ravel(selected)
    finite = finite[np.isfinite(finite)]
    return f"{float(finite.mean()):.3f}" if finite.size else "n/a"


def _scaled_point(point: np.ndarray, scale_x: float, scale_y: float) -> tuple[int, int]:
    return int(round(float(point[0]) * scale_x)), int(round(float(point[1]) * scale_y))


def _draw_dashed_line(image, start, end, color, thickness=1, dash_length=7.0):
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


def _draw_hand(image, pixels, visible, color, scale_x, scale_y, *, dashed):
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


def _draw_box(image, box, color, scale_x, scale_y, thickness):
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
    """Draw camera pairs (1,4), (2,3), (0,5) at half resolution."""
    if len(frames_bgr) != CAMERA_COUNT:
        raise ValueError("exactly six camera frames are required")
    height, width, channels = frames_bgr[0].shape
    if (
        channels != 3
        or min(width, height) < 2
        or any(f.shape != frames_bgr[0].shape or f.dtype != np.uint8 for f in frames_bgr)
    ):
        raise ValueError("expected aligned uint8 BGR images")
    tile_width, tile_height = width // 2, height // 2
    if tile_size is not None and tuple(tile_size) != (tile_width, tile_height):
        raise ValueError("expected half-resolution tiles")
    raw = np.full((2, 6, 4), np.nan) if raw_bboxes is None else raw_bboxes
    clean = raw if clean_bboxes is None else clean_bboxes
    sources = np.zeros((2, 6), dtype=int) if bbox_source is None else bbox_source
    rendered: list[np.ndarray] = []
    for camera_index, (frame, camera, transform) in enumerate(
        zip(frames_bgr, cameras, transforms_world_camera, strict=True)
    ):
        tile = cv2.resize(frame, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        scale_x = tile_width / float(camera.width)
        scale_y = tile_height / float(camera.height)

        labels = [f"camera{camera_index}  t={int(timestamp_ns)} ns"]
        for side, color in enumerate(_PREDICTION_COLORS):
            i = side, camera_index
            source = _SOURCE_NAMES.get(sources[i], str(sources[i]))
            _draw_box(tile, raw[i], (130, 130, 130), scale_x, scale_y, 1)
            if source == "repaired":
                color = tuple(int(channel * 0.75) for channel in color)
            _draw_box(tile, clean[i], color, scale_x, scale_y, 2)
            labels.append(
                f"{'LR'[side]} valid={int(valid[side])} views={int(view_counts[side])} "
                f"src={source} err={_metric_text(relative_error, side)} "
                f"in-box={_metric_text(in_bbox_ratio, side, camera_index)}"
            )

        for side in range(2):
            if valid[side]:
                points = project_world_points(camera, transform, joints_world[side])
                _draw_hand(tile, *points, _PREDICTION_COLORS[side], scale_x, scale_y, dashed=False)
            if gt_joints_world is not None:
                points = project_world_points(camera, transform, gt_joints_world[side])
                _draw_hand(tile, *points, _GT_COLORS[side], scale_x, scale_y, dashed=True)

        scale = max(0.34, min(tile_width / 900.0, tile_height / 700.0))
        line_height = max(13, int(round(22 * scale)))
        for line, label in enumerate(labels):
            position = (5, 15 + line * line_height)
            for gray, thickness in ((0, 3), (245, 1)):
                cv2.putText(
                    tile,
                    label,
                    position,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    (gray,) * 3,
                    thickness,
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

    def __init__(self, path, *, fps=30.0, frame_size=None, crf=23, ffmpeg="ffmpeg"):
        if not 0 < fps < np.inf or not 0 <= crf <= 51:
            raise ValueError("expected positive finite FPS and CRF in [0, 51]")
        self.path = Path(path)
        self.fps, self.crf, self.ffmpeg = fps, crf, ffmpeg
        self.frame_size = tuple(frame_size) if frame_size else None
        self._process = None

    def _open(self, width, height):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=self.path.parent, suffix=".tmp.mp4", delete=False
        ) as out:
            self._temporary = Path(out.name)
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
            str(self._temporary),
        ]
        # File-backed stderr cannot block a long-running encoder on a full pipe.
        self._log = tempfile.TemporaryFile(dir=self.path.parent)
        try:
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=self._log)
        except OSError:
            self._temporary.unlink(missing_ok=True)
            self._log.close()
            raise
        self.frame_size = width, height

    def write(self, frame_bgr):
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("video frames must be HxWx3 uint8 BGR arrays")
        size = frame.shape[1], frame.shape[0]
        if self.frame_size and size != self.frame_size:
            raise ValueError(f"video frame size {size} does not match {self.frame_size}")
        if self._process is None:
            self._open(*size)
        try:
            self._process.stdin.write(frame.tobytes())
        except OSError:
            self._finish(abort=True)
            raise

    def _finish(self, abort=False):
        process, self._process = self._process, None
        if process is None:
            return
        try:
            if abort:
                process.terminate()
            try:
                process.stdin.close()
            finally:
                process.wait()
            if not abort:
                if process.returncode or not self._temporary.stat().st_size:
                    self._log.seek(0)
                    raise RuntimeError(
                        f"ffmpeg failed to encode {self.path}: {self._log.read().decode(errors='replace')}"
                    )
                self._temporary.replace(self.path)
        finally:
            self._log.close()
            self._temporary.unlink(missing_ok=True)

    def close(self):
        self._finish()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._finish(abort=exc_type is not None)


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
