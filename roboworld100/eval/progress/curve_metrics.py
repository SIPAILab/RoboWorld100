"""Agreed Robometer temporal sampling and curve-distance arithmetic; standard library only."""

from __future__ import annotations

import math
from statistics import mean


def endpoint_indices(frame_count: int, fps: float, interval_seconds: float = 2.0) -> list[int]:
    if (
        frame_count < 1
        or not math.isfinite(fps)
        or fps <= 0
        or not math.isfinite(interval_seconds)
        or interval_seconds <= 0
    ):
        raise ValueError("Positive frame count, FPS, and interval are required")
    step = max(1, round(fps * interval_seconds))
    return sorted(set(range(0, frame_count, step)) | {frame_count - 1})


def prefix_indices(endpoint: int, max_frames: int = 8) -> list[int]:
    if endpoint < 0 or max_frames < 2:
        raise ValueError("Nonnegative endpoint and max_frames >= 2 are required")
    count = min(max_frames, endpoint + 1)
    return [0] if count == 1 else [round(i * endpoint / (count - 1)) for i in range(count)]


def curve_mae(times, gt_values, pred_values) -> float:
    t, gt, pred = [list(map(float, values)) for values in (times, gt_values, pred_values)]
    if not t or len(t) != len(gt) or len(t) != len(pred):
        raise ValueError("Curves and timestamps must have the same nonzero length")
    if not all(math.isfinite(x) for x in t + gt + pred):
        raise ValueError("All values must be finite")
    if t[0] < 0 or any(b <= a for a, b in zip(t, t[1:])):
        raise ValueError("Timestamps must be nonnegative and strictly increasing")
    if any(x < 0 or x > 1 for x in gt + pred):
        raise ValueError("Robometer scores must lie in [0, 1]")
    difference = [abs(a - b) for a, b in zip(gt, pred)]
    if len(t) == 1:
        return difference[0]
    area = sum((b - a) * (u + v) / 2 for a, b, u, v in zip(t, t[1:], difference, difference[1:]))
    return area / (t[-1] - t[0])


def similarity_score(error: float) -> float:
    if not math.isfinite(error) or not 0 <= error <= 1:
        raise ValueError("Curve error must lie in [0, 1]")
    return 100 * (1 - error)


def mean_episode_mae(errors) -> float:
    values = list(errors)
    if not values or any(not math.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError("At least one finite episode error in [0,1] is required")
    return mean(values)


def compare_records(gt: dict, pred: dict) -> dict:
    """Compare verified result JSONs from one run, not unaligned videos."""
    if gt.get("episode_id") != pred.get("episode_id"):
        raise ValueError("Episode IDs differ")
    if gt.get("protocol") != pred.get("protocol"):
        raise ValueError("Protocols differ; audit the inputs before comparing")
    a, b = gt["scores"], pred["scores"]
    if len(a) != len(b) or not a:
        raise ValueError("Scoring grids have different lengths or are empty")
    for x, y in zip(a, b):
        if not math.isclose(x["time_seconds"], y["time_seconds"], rel_tol=0, abs_tol=1e-7):
            raise ValueError("Timestamps differ; no automatic time warping is applied")
        for key in ["frame_index", "context_frame_indices"]:
            if x[key] != y[key]:
                raise ValueError(f"Mismatched {key}")
    times = [x["time_seconds"] for x in a]
    result = {"episode_id": gt.get("episode_id"), "scoring_points": len(times)}
    for field, label in [("progress", "progress"), ("success_probability", "success")]:
        error = curve_mae(times, [x[field] for x in a], [y[field] for y in b])
        result[f"{label}_curve_mae"] = error
        result[f"{label}_similarity_score"] = similarity_score(error)
        result[f"{label}_terminal_absolute_difference"] = abs(a[-1][field] - b[-1][field])
    return result


def segmented_score(curves):
    """Each tuple contains local times, GT progress and generated progress."""
    weighted = 0.0
    duration = 0.0
    errors = []
    for times, gt, pred in curves:
        error = curve_mae(times, gt, pred)
        span = times[-1] - times[0]
        errors.append(error)
        weighted += span * error
        duration += span
    if not errors:
        raise ValueError("No progress segments")
    return similarity_score(weighted / duration if duration else mean(errors))
