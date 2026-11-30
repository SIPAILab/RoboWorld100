"""YOLO bbox selection and conservative temporal repair."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import numpy as np


class BBoxSource(IntEnum):
    MISSING = 0
    RAW = 1
    REPAIRED = 2


@dataclass(frozen=True)
class BBoxDetection:
    xyxy: np.ndarray
    confidence: float
    class_id: int
    track_id: int | None = None


def bbox_iou(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    top_left = np.maximum(a[:2], b[:2])
    bottom_right = np.minimum(a[2:], b[2:])
    size = np.maximum(bottom_right - top_left, 0.0)
    intersection = float(size[0] * size[1])
    areas = np.maximum(a[2:] - a[:2], 0.0), np.maximum(b[2:] - b[:2], 0.0)
    union = float(np.prod(areas[0]) + np.prod(areas[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def select_frame_detections(
    rows: np.ndarray,
    *,
    overlap_iou: float = 0.7,
) -> tuple[BBoxDetection | None, BBoxDetection | None]:
    """Select highest confidence left/right detections from YOLO rows.

    Rows are ``x1,y1,x2,y2,confidence,class_id[,track_id]``. Class 0 is
    left and class 1 is right. Near-identical opposite-handed boxes are
    treated as a handedness conflict and only the stronger one survives.
    """
    data = np.asarray(rows, dtype=np.float64)
    if data.size == 0:
        return None, None
    if data.ndim != 2 or data.shape[1] < 6:
        raise ValueError("detections must have at least six columns")
    selected: list[BBoxDetection | None] = [None, None]
    for side in (0, 1):
        candidates = data[data[:, 5].astype(int) == side]
        if candidates.size == 0:
            continue
        row = candidates[int(np.argmax(candidates[:, 4]))]
        track_id = int(row[6]) if row.size > 6 and np.isfinite(row[6]) else None
        selected[side] = BBoxDetection(row[:4].copy(), float(row[4]), side, track_id)
    left, right = selected
    if left is not None and right is not None and bbox_iou(left.xyxy, right.xyxy) >= overlap_iou:
        if left.confidence >= right.confidence:
            right = None
        else:
            left = None
    return left, right


def clean_bbox_sequence(
    boxes: Sequence[np.ndarray | None],
    *,
    max_gap: int = 2,
    max_center_motion_ratio: float = 1.5,
) -> tuple[list[np.ndarray | None], list[BBoxSource]]:
    """Linearly repair only short, bounded, geometrically plausible gaps."""
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative")
    cleaned = [None if box is None else np.asarray(box, dtype=np.float64).copy() for box in boxes]
    sources = [BBoxSource.MISSING if box is None else BBoxSource.RAW for box in boxes]
    index = 0
    while index < len(cleaned):
        if cleaned[index] is not None:
            index += 1
            continue
        start = index
        while index < len(cleaned) and cleaned[index] is None:
            index += 1
        stop = index
        gap = stop - start
        # Never extrapolate boundaries or bridge a long occlusion.
        if start == 0 or stop == len(cleaned) or gap > max_gap:
            continue
        before = cleaned[start - 1]
        after = cleaned[stop]
        assert before is not None and after is not None
        before_size = np.maximum(before[2:] - before[:2], 1e-6)
        after_size = np.maximum(after[2:] - after[:2], 1e-6)
        scale_ratio = np.maximum(after_size / before_size, before_size / after_size)
        before_center = (before[:2] + before[2:]) * 0.5
        after_center = (after[:2] + after[2:]) * 0.5
        motion_ratio = np.linalg.norm(after_center - before_center) / max(
            float(np.linalg.norm((before_size + after_size) * 0.5)), 1e-6
        )
        if np.any(scale_ratio > 2.0) or motion_ratio > max_center_motion_ratio:
            continue
        for offset in range(gap):
            weight = (offset + 1.0) / (gap + 1.0)
            cleaned[start + offset] = before * (1.0 - weight) + after * weight
            sources[start + offset] = BBoxSource.REPAIRED
    return cleaned, sources
