"""Three-stage stability metrics for a continuously generated video trajectory.

Positive degradation means worse late-stage performance. Components retain their
original units; they are never combined into an arbitrary overall stability score.
"""

from __future__ import annotations

import numpy as np

HIGHER_IS_BETTER = frozenset({"psnr", "ssim", "progress_similarity_score"})


def _aligned(*series, minimum=1, dtype=None):
    arrays = [np.asarray(a, dtype=dtype) for a in series]
    shape = arrays[0].shape
    if (
        len(shape) != 1
        or shape[0] < minimum
        or any(a.shape != shape or not np.isfinite(a).all() for a in arrays)
    ):
        raise ValueError(f"Expected aligned finite 1-D arrays of length >= {minimum}")
    return arrays


def third_edges(duration: float) -> np.ndarray:
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("A trajectory must have positive finite duration.")
    return np.linspace(0.0, float(duration), 4)


def stage_ids(times, duration: float) -> np.ndarray:
    """Half-open thirds; include the last endpoint in the last third."""
    times = np.asarray(times, dtype=float)
    edges = third_edges(duration)
    if not np.isfinite(times).all() or (times < 0).any() or (times > duration + 1e-9).any():
        raise ValueError("Times must lie within the trajectory.")
    return np.searchsorted(edges[1:-1], times, side="right")


def degradation(stages, metric: str) -> float:
    values = np.asarray(stages, dtype=float)
    if values.shape != (3,) or not np.isfinite(values).all():
        raise ValueError("Degradation requires three finite stage scores.")
    sign = -1 if metric in HIGHER_IS_BETTER else 1
    return float(sign * (values[2] - values[0]))


def progress_stages(times, gt, pred, duration: float) -> dict:
    """Integrate the original absolute-error polyline separately over thirds.

    Interpolate the *absolute errors*, matching the original trapezoid estimator.
    Do not re-query the evaluator using cropped/restarted video prefixes.
    """
    times, gt, pred = _aligned(times, gt, pred, minimum=2, dtype=float)
    if not (np.diff(times) > 0).all():
        raise ValueError("Progress timestamps must strictly increase")
    if any(scores.min() < 0 or scores.max() > 1 for scores in (gt, pred)):
        raise ValueError("Progress values must be within [0, 1].")
    if not np.isclose(times[0], 0, atol=1e-9, rtol=0) or not np.isclose(
        times[-1], duration, atol=1e-8, rtol=0
    ):
        raise ValueError("Progress curves must include both trajectory endpoints.")
    edges = third_edges(duration)
    errors = np.abs(gt - pred)
    scores = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.r_[lo, times[(times > lo) & (times < hi)], hi]
        y = np.interp(x, times, errors)
        integral = np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2)
        scores.append(float(100 * (1 - integral / (hi - lo))))
    whole = 100 * (1 - np.sum(np.diff(times) * (errors[1:] + errors[:-1]) / 2) / duration)
    if not np.isclose(np.mean(scores), whole, atol=1e-10, rtol=0):
        raise AssertionError("Thirds must preserve the original time integral.")
    return dict(
        stages=scores,
        degradation=degradation(scores, "progress_similarity_score"),
        whole=float(whole),
    )


def window_stages(starts, ends, values, frames: int, fps: float) -> dict:
    """Assign original fixed-gap IDM windows by their midpoint; never re-window."""
    starts, ends, values = _aligned(starts, ends, values)
    if (
        not 0 < fps < np.inf
        or (starts < 0).any()
        or (ends >= frames).any()
        or (ends <= starts).any()
    ):
        raise ValueError("Invalid window endpoints or FPS.")
    if (starts[1:] <= starts[:-1]).any():
        raise ValueError("Window starts must be strictly increasing.")
    ids = stage_ids((starts + ends) / (2 * fps), (frames - 1) / fps)
    counts = [int(np.sum(ids == i)) for i in range(3)]
    if min(counts) == 0:
        raise ValueError("Each third must contain at least one valid window.")
    means = [float(values[ids == i].mean()) for i in range(3)]
    return dict(stages=means, counts=counts, degradation=float(means[2] - means[0]))


def pixel_stages(frame_mae, frame_mse, frame_ssim=None) -> dict:
    """PSNR uses the MSE of a whole third, not mean per-frame PSNR."""
    inputs = {"mae": frame_mae, "mse": frame_mse}
    if frame_ssim is not None:
        inputs["ssim"] = frame_ssim
    arrays = dict(zip(inputs, _aligned(*inputs.values(), minimum=3, dtype=float)))
    if arrays["mae"].min() < 0 or arrays["mse"].min() < 0:
        raise ValueError("Pixel errors must be nonnegative.")
    count = len(arrays["mae"])
    ids = stage_ids(np.arange(count), count - 1)
    out = {}
    for metric, values in arrays.items():
        stages = [float(values[ids == i].mean()) for i in range(3)]
        out[metric] = dict(stages=stages, degradation=degradation(stages, metric))
    if min(out["mse"]["stages"]) == 0:
        # Preserve exact-match semantics instead of silently clipping PSNR.
        psnr = [float(-10 * np.log10(v)) if v > 0 else None for v in out["mse"]["stages"]]
        out["psnr"] = dict(stages=psnr, degradation=None, status="infinite_exact_match_stage")
    else:
        psnr = [-10 * np.log10(v) for v in out["mse"]["stages"]]
        out["psnr"] = dict(stages=psnr, degradation=degradation(psnr, "psnr"), status="finite")
    return dict(metrics=out, frame_counts=[int(np.sum(ids == i)) for i in range(3)])


def streaming_pixel_stages(gt, pred):
    from ..paired_io import validate_arrays
    from ..video_metrics import frame_errors, frame_ssim, psnr

    validate_arrays(gt, pred)
    if len(gt) < 3:
        raise ValueError("Three stages require at least three frames")
    sums = np.zeros((3, 3), dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    for stage, a, b in zip(stage_ids(np.arange(len(gt)), len(gt) - 1), gt, pred):
        sums[stage] += (*frame_errors(a, b), frame_ssim(a, b))
        counts[stage] += 1
    metrics = {}
    means = sums / counts[:, None]
    for name, values in zip(
        ("mae", "mse", "ssim", "psnr"), [*means.T, [psnr(m) for m in means[:, 1]]]
    ):
        metrics[name] = dict(
            stages=list(map(float, values)),
            degradation=degradation(values, name) if np.isfinite(values).all() else None,
        )
    return dict(metrics=metrics, frame_counts=counts.tolist())
