"""Independent, array-only evaluation for recovered Ego6 hand poses.

This module deliberately has no dependency on capture readers or inference code.  The
caller aligns prediction and ground-truth samples and supplies ``synchronized`` to
identify frames that have the required camera/VIO data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SIDE_NAMES = ("left", "right")
MIDDLE_FINGERTIP_INDEX = 12
WRIST_INDEX = 0


@dataclass(frozen=True)
class _CaptureSamples:
    name: str
    denominator: np.ndarray
    predicted: np.ndarray
    mpjpe: np.ndarray
    relative_error: np.ndarray
    wrist_error: np.ndarray
    global_translation_error: np.ndarray
    pa_mpjpe: np.ndarray
    rotation_geodesic: np.ndarray | None
    detector_covered: np.ndarray | None


def _as_mask(value: Any, shape: tuple[int, int], field: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{field} must have shape {shape}, got {array.shape}")
    return array.astype(bool, copy=False)


def _synchronization_mask(value: Any | None, shape: tuple[int, int]) -> np.ndarray:
    if value is None:
        return np.ones(shape, dtype=bool)
    array = np.asarray(value)
    if array.shape == (shape[0],):
        array = np.broadcast_to(array[:, None], shape)
    if array.shape != shape:
        raise ValueError(
            f"synchronized must have shape {(shape[0],)} or {shape}, got {array.shape}"
        )
    return array.astype(bool, copy=False)


def _detector_mask(value: Any | None, shape: tuple[int, int]) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value)
    expected = (*shape, 6)
    if array.shape != expected:
        raise ValueError(f"detected_view_mask must have shape {expected}, got {array.shape}")
    if array.dtype != np.bool_:
        raise ValueError("detected_view_mask must have boolean dtype")
    return array


def _validate_detector_thresholds(
    detector_min_views: Any, detector_coverage_min: Any
) -> tuple[int, float]:
    if isinstance(detector_min_views, (bool, np.bool_)) or not isinstance(
        detector_min_views, (int, np.integer)
    ):
        raise ValueError("detector_min_views must be an integer between 1 and 6")
    min_views = int(detector_min_views)
    if not 1 <= min_views <= 6:
        raise ValueError("detector_min_views must be an integer between 1 and 6")

    if isinstance(detector_coverage_min, (bool, np.bool_)):
        raise ValueError("detector_coverage_min must be a finite number between 0 and 1")
    try:
        coverage_min = float(detector_coverage_min)
    except (TypeError, ValueError) as error:
        raise ValueError("detector_coverage_min must be a finite number between 0 and 1") from error
    if not np.isfinite(coverage_min) or not 0.0 <= coverage_min <= 1.0:
        raise ValueError("detector_coverage_min must be a finite number between 0 and 1")
    return min_views, coverage_min


def _joints(value: Any, shape: tuple[int, int], field: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    expected = (*shape, 21, 3)
    if array.shape != expected:
        raise ValueError(f"{field} must have shape {expected}, got {array.shape}")
    return array


def _orientations(value: Any | None, shape: tuple[int, int], field: str) -> np.ndarray | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.shape == (*shape, 1, 3, 3):
        array = array[..., 0, :, :]
    expected = (*shape, 3, 3)
    if array.shape != expected:
        raise ValueError(
            f"{field} must have shape {expected} or {(*shape, 1, 3, 3)}, got {array.shape}"
        )
    return array


def compute_relative_errors(predicted: Any, target: Any) -> np.ndarray:
    """Compute the acceptance metric for aligned ``[...,21,3]`` hands."""
    pred = np.asarray(predicted, dtype=np.float64)
    gt = np.asarray(target, dtype=np.float64)
    if pred.shape != gt.shape or pred.shape[-2:] != (21, 3):
        raise ValueError("predicted and target must have equal [...,21,3] shapes")
    mpjpe = np.linalg.norm(pred - gt, axis=-1).mean(axis=-1)
    hand_length = np.linalg.norm(
        gt[..., MIDDLE_FINGERTIP_INDEX, :] - gt[..., WRIST_INDEX, :], axis=-1
    )
    output = np.full(mpjpe.shape, np.nan, dtype=np.float64)
    np.divide(mpjpe, hand_length, out=output, where=hand_length > 0)
    return output


def _pa_mpjpe(predicted: np.ndarray, target: np.ndarray) -> float:
    """Similarity-Procrustes aligned MPJPE for one pair of hands."""
    pred_centered = predicted - predicted.mean(axis=0, keepdims=True)
    target_centered = target - target.mean(axis=0, keepdims=True)
    pred_energy = float(np.sum(pred_centered * pred_centered))
    if pred_energy <= np.finfo(np.float64).eps:
        return float(np.linalg.norm(predicted - target, axis=-1).mean())

    u, singular_values, vt = np.linalg.svd(pred_centered.T @ target_centered)
    correction = np.ones(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        correction[-1] = -1.0
    rotation = (u * correction) @ vt
    scale = float(np.dot(singular_values, correction) / pred_energy)
    aligned = scale * pred_centered @ rotation + target.mean(axis=0, keepdims=True)
    return float(np.linalg.norm(aligned - target, axis=-1).mean())


def _rotation_errors(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    relative = np.swapaxes(predicted, -1, -2) @ target
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(cosine)


def _prepare_capture(
    name: str,
    *,
    pred_valid: Any,
    pred_joints_3d: Any,
    gt_valid: Any,
    gt_joints_3d: Any,
    synchronized: Any | None = None,
    detected_view_mask: Any | None = None,
    detector_min_views: int = 2,
    pred_global_orient: Any | None = None,
    gt_global_orient: Any | None = None,
) -> _CaptureSamples:
    raw_gt_valid = np.asarray(gt_valid)
    if raw_gt_valid.ndim != 2 or raw_gt_valid.shape[1] != 2:
        raise ValueError(f"gt_valid must have shape (N, 2), got {raw_gt_valid.shape}")
    shape = (raw_gt_valid.shape[0], 2)
    gt_mask = _as_mask(raw_gt_valid, shape, "gt_valid")
    pred_mask = _as_mask(pred_valid, shape, "pred_valid")
    sync_mask = _synchronization_mask(synchronized, shape)
    detector_mask = _detector_mask(detected_view_mask, shape)
    gt = _joints(gt_joints_3d, shape, "gt_joints_3d")
    pred = _joints(pred_joints_3d, shape, "pred_joints_3d")

    denominator = gt_mask & sync_mask
    detector_covered = None
    if detector_mask is not None:
        detector_covered = denominator & (
            np.count_nonzero(detector_mask, axis=-1) >= detector_min_views
        )
    gt_finite = np.all(np.isfinite(gt), axis=(-2, -1))
    if np.any(denominator & ~gt_finite):
        raise ValueError("synchronized valid ground truth must contain only finite joints")

    hand_length = np.linalg.norm(
        gt[..., MIDDLE_FINGERTIP_INDEX, :] - gt[..., WRIST_INDEX, :], axis=-1
    )
    invalid_length = denominator & (~np.isfinite(hand_length) | (hand_length <= 0.0))
    if np.any(invalid_length):
        raise ValueError("synchronized valid ground truth must have a positive hand length")

    pred_finite = np.all(np.isfinite(pred), axis=(-2, -1))
    predicted = denominator & pred_mask & pred_finite
    difference = np.linalg.norm(pred - gt, axis=-1)
    mpjpe = difference.mean(axis=-1)
    wrist_error = difference[..., WRIST_INDEX]
    relative_error = compute_relative_errors(pred, gt)
    relative_error[~denominator] = np.nan
    # Handtracking has no MANO model-origin translation. Its world-space wrist
    # is the only valid global root reference; comparing MANO ``transl`` to it
    # would introduce the shape/pose-dependent MANO origin offset.
    global_translation_error = wrist_error.copy()
    global_translation_error[~predicted] = np.nan

    pa_mpjpe = np.full(shape, np.nan, dtype=np.float64)
    for frame, side in np.argwhere(predicted):
        pa_mpjpe[frame, side] = _pa_mpjpe(pred[frame, side], gt[frame, side])

    pred_orient = _orientations(pred_global_orient, shape, "pred_global_orient")
    gt_orient = _orientations(gt_global_orient, shape, "gt_global_orient")
    if (pred_orient is None) != (gt_orient is None):
        raise ValueError("pred_global_orient and gt_global_orient must be supplied together")
    rotation_geodesic = None
    if pred_orient is not None and gt_orient is not None:
        rotation_geodesic = np.full(shape, np.nan, dtype=np.float64)
        rotation_finite = np.all(np.isfinite(pred_orient), axis=(-2, -1)) & np.all(
            np.isfinite(gt_orient), axis=(-2, -1)
        )
        rotation_mask = predicted & rotation_finite
        rotation_geodesic[rotation_mask] = _rotation_errors(
            pred_orient[rotation_mask], gt_orient[rotation_mask]
        )

    return _CaptureSamples(
        name=str(name),
        denominator=denominator,
        predicted=predicted,
        mpjpe=mpjpe,
        relative_error=relative_error,
        wrist_error=wrist_error,
        global_translation_error=global_translation_error,
        pa_mpjpe=pa_mpjpe,
        rotation_geodesic=rotation_geodesic,
        detector_covered=detector_covered,
    )


def _stats(values: np.ndarray) -> dict[str, int | float | None]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None}
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "p95": float(np.percentile(finite, 95)),
    }


def _group_metrics(
    samples: list[_CaptureSamples],
    side: int | None,
    *,
    coverage_min: float,
    detector_coverage_min: float,
    relative_error_max: float,
    relative_error_success_rate_min: float,
) -> dict[str, Any]:
    if side is None:
        denominator = np.concatenate([item.denominator.reshape(-1) for item in samples])
        predicted = np.concatenate([item.predicted.reshape(-1) for item in samples])
        select = lambda value: value.reshape(-1)  # noqa: E731
    else:
        denominator = np.concatenate([item.denominator[:, side] for item in samples])
        predicted = np.concatenate([item.predicted[:, side] for item in samples])
        select = lambda value: value[:, side]  # noqa: E731

    gt_count = int(np.count_nonzero(denominator))
    pred_count = int(np.count_nonzero(predicted))
    coverage = float(pred_count / gt_count) if gt_count else None

    mpjpe = np.concatenate([select(item.mpjpe) for item in samples])[predicted]
    relative = np.concatenate([select(item.relative_error) for item in samples])[predicted]
    wrist = np.concatenate([select(item.wrist_error) for item in samples])[predicted]
    global_translation = np.concatenate(
        [select(item.global_translation_error) for item in samples]
    )[predicted]
    pa = np.concatenate([select(item.pa_mpjpe) for item in samples])[predicted]
    success_count = int(np.count_nonzero(relative <= relative_error_max))
    success_rate = float(success_count / pred_count) if pred_count else None

    relative_stats = _stats(relative)
    relative_stats.update(
        {
            "threshold": float(relative_error_max),
            "success_count": success_count,
            "success_rate": success_rate,
        }
    )
    result: dict[str, Any] = {
        "gt_hand_frames": gt_count,
        "predicted_hand_frames": pred_count,
        "coverage": coverage,
        "world_mpjpe_m": _stats(mpjpe),
        "wrist_error_m": _stats(wrist),
        "global_translation_error_m": _stats(global_translation),
        "global_translation_reference": "predicted wrist to GT wrist",
        "pa_mpjpe_m": _stats(pa),
        "relative_error": relative_stats,
        "coverage_passed": coverage >= coverage_min if coverage is not None else False,
        "relative_error_passed": (
            success_rate >= relative_error_success_rate_min if success_rate is not None else False
        ),
    }
    applicable_results = [result["coverage_passed"], result["relative_error_passed"]]

    detector_samples = [item for item in samples if item.detector_covered is not None]
    if detector_samples:
        detector_arrays: list[np.ndarray] = []
        for item in detector_samples:
            assert item.detector_covered is not None
            detector_arrays.append(item.detector_covered)
        if side is None:
            detector_denominator = np.concatenate(
                [item.denominator.reshape(-1) for item in detector_samples]
            )
            detector_covered = np.concatenate([array.reshape(-1) for array in detector_arrays])
        else:
            detector_denominator = np.concatenate(
                [item.denominator[:, side] for item in detector_samples]
            )
            detector_covered = np.concatenate([array[:, side] for array in detector_arrays])
        detector_gt_count = int(np.count_nonzero(detector_denominator))
        detector_count = int(np.count_nonzero(detector_covered))
        detector_coverage = float(detector_count / detector_gt_count) if detector_gt_count else None
        detector_passed = (
            detector_coverage >= detector_coverage_min if detector_coverage is not None else False
        )
        result.update(
            {
                "detector_hand_frames": detector_count,
                "detector_coverage": detector_coverage,
                "detector_coverage_passed": detector_passed,
            }
        )
        applicable_results.append(detector_passed)

    result["passed"] = all(applicable_results)

    if any(item.rotation_geodesic is not None for item in samples):
        rotation = np.concatenate(
            [
                select(item.rotation_geodesic)
                if item.rotation_geodesic is not None
                else np.full(select(item.mpjpe).shape, np.nan, dtype=np.float64)
                for item in samples
            ]
        )[predicted]
        result["rotation_geodesic_rad"] = _stats(rotation)
    return result


def _capture_result(
    samples: _CaptureSamples,
    *,
    coverage_min: float,
    detector_coverage_min: float,
    relative_error_max: float,
    relative_error_success_rate_min: float,
) -> dict[str, Any]:
    grouped = {
        side_name: _group_metrics(
            [samples],
            side_index,
            coverage_min=coverage_min,
            detector_coverage_min=detector_coverage_min,
            relative_error_max=relative_error_max,
            relative_error_success_rate_min=relative_error_success_rate_min,
        )
        for side_index, side_name in enumerate(SIDE_NAMES)
    }
    overall = _group_metrics(
        [samples],
        None,
        coverage_min=coverage_min,
        detector_coverage_min=detector_coverage_min,
        relative_error_max=relative_error_max,
        relative_error_success_rate_min=relative_error_success_rate_min,
    )
    return {
        "capture": samples.name,
        "sides": grouped,
        "overall": overall,
        "passed": all(item["passed"] for item in [*grouped.values(), overall]),
    }


def _failures(
    capture: str, result: Mapping[str, Any], thresholds: Mapping[str, float | int]
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    groups = {**result["sides"], "overall": result["overall"]}
    for side, group in groups.items():
        if group["coverage_passed"] is False:
            failures.append(
                {
                    "capture": capture,
                    "side": side,
                    "type": "coverage",
                    "value": group["coverage"],
                    "threshold": thresholds["coverage_min"],
                }
            )
        if group["relative_error_passed"] is False:
            failures.append(
                {
                    "capture": capture,
                    "side": side,
                    "type": "relative_error_success_rate",
                    "value": group["relative_error"]["success_rate"],
                    "threshold": thresholds["relative_error_success_rate_min"],
                    "relative_error_max": thresholds["relative_error_max"],
                }
            )
        if group.get("detector_coverage_passed") is False:
            failures.append(
                {
                    "capture": capture,
                    "side": side,
                    "type": "detector_coverage",
                    "value": group["detector_coverage"],
                    "threshold": thresholds["detector_coverage_min"],
                    "detector_min_views": thresholds["detector_min_views"],
                }
            )
    return failures


def evaluate_capture(
    name: str,
    *,
    pred_valid: Any,
    pred_joints_3d: Any,
    gt_valid: Any,
    gt_joints_3d: Any,
    synchronized: Any | None = None,
    detected_view_mask: Any | None = None,
    pred_global_orient: Any | None = None,
    gt_global_orient: Any | None = None,
    coverage_min: float = 0.95,
    relative_error_max: float = 0.10,
    relative_error_success_rate_min: float = 0.95,
    detector_min_views: int = 2,
    detector_coverage_min: float = 0.90,
) -> dict[str, Any]:
    """Evaluate one aligned capture without reading inference or GT sources."""
    detector_min_views, detector_coverage_min = _validate_detector_thresholds(
        detector_min_views, detector_coverage_min
    )
    samples = _prepare_capture(
        name,
        pred_valid=pred_valid,
        pred_joints_3d=pred_joints_3d,
        gt_valid=gt_valid,
        gt_joints_3d=gt_joints_3d,
        synchronized=synchronized,
        detected_view_mask=detected_view_mask,
        detector_min_views=detector_min_views,
        pred_global_orient=pred_global_orient,
        gt_global_orient=gt_global_orient,
    )
    return _capture_result(
        samples,
        coverage_min=coverage_min,
        detector_coverage_min=detector_coverage_min,
        relative_error_max=relative_error_max,
        relative_error_success_rate_min=relative_error_success_rate_min,
    )


def evaluate_dataset(
    captures: Mapping[str, Mapping[str, Any]],
    *,
    coverage_min: float = 0.95,
    relative_error_max: float = 0.10,
    relative_error_success_rate_min: float = 0.95,
    detector_min_views: int = 2,
    detector_coverage_min: float = 0.90,
) -> dict[str, Any]:
    """Evaluate captures and return a fully JSON-serializable acceptance report."""
    if not captures:
        raise ValueError("captures must not be empty")
    detector_min_views, detector_coverage_min = _validate_detector_thresholds(
        detector_min_views, detector_coverage_min
    )
    has_detector_masks = any(
        data.get("detected_view_mask") is not None for data in captures.values()
    )
    if has_detector_masks and any(
        data.get("detected_view_mask") is None for data in captures.values()
    ):
        raise ValueError("detected_view_mask must be supplied for every capture or for none")
    thresholds: dict[str, float | int] = {
        "coverage_min": float(coverage_min),
        "relative_error_max": float(relative_error_max),
        "relative_error_success_rate_min": float(relative_error_success_rate_min),
    }
    if has_detector_masks:
        thresholds.update(
            {
                "detector_min_views": detector_min_views,
                "detector_coverage_min": detector_coverage_min,
            }
        )
    samples: list[_CaptureSamples] = []
    capture_results: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    for name, data in captures.items():
        sample = _prepare_capture(
            name,
            pred_valid=data["pred_valid"],
            pred_joints_3d=data["pred_joints_3d"],
            gt_valid=data["gt_valid"],
            gt_joints_3d=data["gt_joints_3d"],
            synchronized=data.get("synchronized"),
            detected_view_mask=data.get("detected_view_mask"),
            detector_min_views=detector_min_views,
            pred_global_orient=data.get("pred_global_orient"),
            gt_global_orient=data.get("gt_global_orient"),
        )
        result = _capture_result(
            sample,
            coverage_min=float(coverage_min),
            detector_coverage_min=detector_coverage_min,
            relative_error_max=float(relative_error_max),
            relative_error_success_rate_min=float(relative_error_success_rate_min),
        )
        samples.append(sample)
        capture_results[str(name)] = result
        failures.extend(_failures(str(name), result, thresholds))

    side_results = {
        side_name: _group_metrics(
            samples,
            side_index,
            coverage_min=float(coverage_min),
            detector_coverage_min=detector_coverage_min,
            relative_error_max=float(relative_error_max),
            relative_error_success_rate_min=float(relative_error_success_rate_min),
        )
        for side_index, side_name in enumerate(SIDE_NAMES)
    }
    overall_result = _group_metrics(
        samples,
        None,
        coverage_min=float(coverage_min),
        detector_coverage_min=detector_coverage_min,
        relative_error_max=float(relative_error_max),
        relative_error_success_rate_min=float(relative_error_success_rate_min),
    )
    aggregate = {"sides": side_results, "overall": overall_result}
    failures.extend(_failures("overall", aggregate, thresholds))
    return {
        "schema_version": 1,
        "thresholds": thresholds,
        "captures": capture_results,
        "aggregate": aggregate,
        "failures": failures,
        "passed": len(failures) == 0,
    }


def write_metrics_json(metrics: Mapping[str, Any], path: str | Path) -> None:
    """Write a standards-compliant metrics report (NaN/Infinity are rejected)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False)
    destination.write_text(serialized + "\n", encoding="utf-8")


def acceptance_passed(metrics: Mapping[str, Any]) -> bool:
    """Return the process-level acceptance decision for CLI callers."""
    return bool(metrics.get("passed", False))


__all__ = [
    "SIDE_NAMES",
    "MIDDLE_FINGERTIP_INDEX",
    "WRIST_INDEX",
    "acceptance_passed",
    "evaluate_capture",
    "evaluate_dataset",
    "write_metrics_json",
]
