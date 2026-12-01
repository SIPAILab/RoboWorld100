from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .video import write_h264_mp4

PLOT_HEIGHT = 220


def select_random_episode_indices(
    start: int,
    stop: int,
    count: int,
    seed: int,
) -> tuple[int, ...]:
    candidates = np.arange(int(start), int(stop), dtype=np.int64)
    if count <= 0 or count > len(candidates):
        raise ValueError(f"count must be inside [1,{len(candidates)}], got {count}")
    selected = np.random.default_rng(int(seed)).choice(candidates, size=int(count), replace=False)
    return tuple(int(value) for value in selected)


def random_episode_candidate_order(
    start: int,
    stop: int,
    count: int,
    seed: int,
) -> tuple[int, ...]:
    """Return the requested sample followed by deterministic replacement candidates."""
    candidates = np.arange(int(start), int(stop), dtype=np.int64)
    if count <= 0 or count > len(candidates):
        raise ValueError(f"count must be inside [1,{len(candidates)}], got {count}")
    rng = np.random.default_rng(int(seed))
    requested = rng.choice(candidates, size=int(count), replace=False)
    requested_set = {int(value) for value in requested}
    remaining = np.asarray(
        [int(value) for value in candidates if int(value) not in requested_set],
        dtype=np.int64,
    )
    replacements = rng.permutation(remaining)
    return tuple(int(value) for value in np.concatenate((requested, replacements)))


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _curve_point(raw_step: int, value: float, *, width: int, max_steps: int) -> tuple[int, int]:
    left, right, top, bottom = 55, 20, 42, 34
    plot_width = width - left - right
    plot_height = PLOT_HEIGHT - top - bottom
    x = left + round(np.clip(raw_step / max_steps, 0.0, 1.0) * plot_width)
    y = top + round((1.0 - np.clip(value, 0.0, 1.0)) * plot_height)
    return int(x), int(y)


def current_outcome_label(
    current_raw_step: int,
    final_raw_step: int,
    *,
    terminated: bool,
    truncated: bool,
) -> str:
    if current_raw_step < final_raw_step:
        return "running"
    if terminated:
        return "success"
    if truncated:
        return "timeout"
    return "running"


def render_curve_frame(
    frame: np.ndarray,
    *,
    wrist_pair: np.ndarray | None = None,
    curve_raw_steps: Sequence[int],
    progress: Sequence[float],
    success_probability: Sequence[float],
    current_raw_step: int,
    max_steps: int,
    episode_index: int,
    terminated: bool,
    truncated: bool,
    success_threshold: float,
    detection_signal: str = "success_probability",
    detection_family: str = "all_consecutive",
    detection_window: int = 2,
    detection_required: int = 2,
    minimum_raw_step: int = 25,
) -> np.ndarray:
    import cv2

    image = np.asarray(frame)
    if image.shape != (352, 640, 3) or image.dtype != np.uint8:
        raise ValueError(
            f"diagnostic frame must be uint8[352,640,3], got {image.dtype}{image.shape}"
        )
    if not (len(curve_raw_steps) == len(progress) == len(success_probability)):
        raise ValueError("curve steps, progress, and success probability must have equal lengths")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    width = image.shape[1]
    panel = np.full((PLOT_HEIGHT, width, 3), 245, dtype=np.uint8)
    left, right, top, bottom = 55, 20, 42, 34
    x0, x1 = left, width - right
    y0, y1 = top, PLOT_HEIGHT - bottom
    progress_color = (220, 105, 20)
    success_color = (35, 45, 220)
    cv2.rectangle(panel, (x0, y0), (x1, y1), (45, 45, 45), 1)
    for value in (0.0, 0.5, 0.9, 1.0):
        _, y = _curve_point(0, value, width=width, max_steps=max_steps)
        cv2.line(panel, (x0, y), (x1, y), (185, 185, 185), 1, cv2.LINE_AA)
        cv2.putText(
            panel, f"{value:.1f}", (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (45, 45, 45), 1
        )
    threshold_color = progress_color if detection_signal == "progress" else success_color
    _, threshold_y = _curve_point(0, success_threshold, width=width, max_steps=max_steps)
    cv2.line(panel, (x0, threshold_y), (x1, threshold_y), threshold_color, 1, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"T {success_threshold:.3f}",
        (4, threshold_y - 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.30,
        threshold_color,
        1,
    )
    for raw_step in range(0, max_steps + 1, 50):
        x, _ = _curve_point(raw_step, 0.0, width=width, max_steps=max_steps)
        cv2.line(panel, (x, y1), (x, y1 + 4), (45, 45, 45), 1)
        cv2.putText(
            panel, str(raw_step), (x - 10, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (45, 45, 45), 1
        )

    def draw_curve(values: Sequence[float], color: tuple[int, int, int]) -> None:
        visible = [
            (step, value)
            for step, value in zip(curve_raw_steps, values)
            if int(step) <= int(current_raw_step)
        ]
        points = np.asarray(
            [
                _curve_point(step, float(value), width=width, max_steps=max_steps)
                for step, value in visible
            ],
            dtype=np.int32,
        )
        if len(points) >= 2:
            cv2.polylines(panel, [points], False, color, 2, cv2.LINE_AA)
        for point in points:
            cv2.circle(panel, tuple(int(value) for value in point), 3, color, -1, cv2.LINE_AA)

    draw_curve(progress, progress_color)
    draw_curve(success_probability, success_color)
    marker_x, _ = _curve_point(current_raw_step, 0.0, width=width, max_steps=max_steps)
    cv2.line(panel, (marker_x, y0), (marker_x, y1), (20, 20, 20), 2, cv2.LINE_AA)

    latest = int(np.searchsorted(np.asarray(curve_raw_steps), current_raw_step, side="right") - 1)
    latest_progress = "n/a" if latest < 0 else f"{float(progress[latest]):.3f}"
    latest_success = "n/a" if latest < 0 else f"{float(success_probability[latest]):.3f}"
    if (detection_signal, detection_family, detection_window, detection_required) != (
        "success_probability",
        "all_consecutive",
        2,
        2,
    ):
        raise ValueError("video detector must match the Tianji consecutive-two contract")
    from .detector import ConsecutiveDetector

    detector = ConsecutiveDetector()
    for index in range(latest + 1):
        detector.update(float(success_probability[index]), int(curve_raw_steps[index]))
    detector_fired = detector.fired
    detector_status = (
        "FIRED (latched)" if detector_fired else "waiting"
    ) + f" streak={detector.streak}/2"
    final_raw_step = max((int(value) for value in curve_raw_steps), default=0)
    outcome = current_outcome_label(
        current_raw_step,
        final_raw_step,
        terminated=terminated,
        truncated=truncated,
    )
    cv2.putText(
        panel,
        f"Episode {episode_index:03d} | t={current_raw_step / 10.0:05.1f}s | step={current_raw_step:03d} | {outcome}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    cv2.line(panel, (355, 18), (383, 18), progress_color, 3, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"progress {latest_progress}",
        (389, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        progress_color,
        1,
    )
    cv2.line(panel, (500, 18), (528, 18), success_color, 3, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"success {latest_success}",
        (534, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        success_color,
        1,
    )
    cv2.putText(
        panel,
        f"detector {detection_signal}/{detection_family}: {detector_status}",
        (10, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (35, 130, 35) if detector_fired else (70, 70, 70),
        1,
        cv2.LINE_AA,
    )

    video_bgr = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR)
    visual_rows = [panel, video_bgr]
    if wrist_pair is not None:
        pair = np.asarray(wrist_pair)
        if pair.shape != (168, 640, 3) or pair.dtype != np.uint8:
            raise ValueError(
                f"diagnostic wrist pair must be uint8[168,640,3], got {pair.dtype}{pair.shape}"
            )
        pair_bgr = cv2.cvtColor(np.ascontiguousarray(pair), cv2.COLOR_RGB2BGR)
        cv2.putText(
            pair_bgr,
            "POLICY + ROBOMETER: left_wrist | right_wrist",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        visual_rows.append(pair_bgr)
    return np.concatenate(visual_rows, axis=0)


def save_curve_video(
    path: str | Path,
    frames: np.ndarray,
    *,
    wrist_pair_frames: np.ndarray | None = None,
    curve_raw_steps: Sequence[int],
    progress: Sequence[float],
    success_probability: Sequence[float],
    fps: int,
    max_steps: int,
    episode_index: int,
    terminated: bool,
    truncated: bool,
    success_threshold: float,
    detection_signal: str = "success_probability",
    detection_family: str = "all_consecutive",
    detection_window: int = 2,
    detection_required: int = 2,
    minimum_raw_step: int = 25,
) -> None:
    value = np.asarray(frames)
    if value.ndim != 4 or value.shape[1:] != (352, 640, 3) or value.dtype != np.uint8:
        raise ValueError(f"video frames must be uint8[T,352,640,3], got {value.dtype}{value.shape}")
    destination = Path(path)
    pair_frames = None if wrist_pair_frames is None else np.asarray(wrist_pair_frames)
    if pair_frames is not None and (
        pair_frames.shape != (len(value), 168, 640, 3) or pair_frames.dtype != np.uint8
    ):
        raise ValueError("wrist_pair_frames must be uint8[T,168,640,3] aligned with mosaic frames")

    def rendered_frames():
        for frame_index, frame in enumerate(value):
            yield render_curve_frame(
                frame,
                wrist_pair=None if pair_frames is None else pair_frames[frame_index],
                curve_raw_steps=curve_raw_steps,
                progress=progress,
                success_probability=success_probability,
                current_raw_step=min(frame_index, max_steps),
                max_steps=max_steps,
                episode_index=episode_index,
                terminated=terminated,
                truncated=truncated,
                success_threshold=success_threshold,
                detection_signal=detection_signal,
                detection_family=detection_family,
                detection_window=detection_window,
                detection_required=detection_required,
                minimum_raw_step=minimum_raw_step,
            )

    write_h264_mp4(
        destination,
        rendered_frames(),
        fps=fps,
        width=640,
        height=352 + PLOT_HEIGHT + (168 if pair_frames is not None else 0),
        input_pixel_format="bgr24",
    )
