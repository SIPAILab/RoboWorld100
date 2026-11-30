"""Timestamp synchronization helpers."""

from __future__ import annotations

import numpy as np


def nearest_unique_indices(
    anchors_ns: np.ndarray,
    source_ns: np.ndarray,
    *,
    max_delta_ns: int = 1_000_000,
) -> np.ndarray:
    """Match sorted anchors to nearest source timestamps within a tolerance.

    Each source item is consumed at most once. Values outside the source's
    temporal extent are never extended to a boundary frame. Missing matches
    are represented by ``-1``.
    """
    anchors = np.asarray(anchors_ns, dtype=np.int64)
    source = np.asarray(source_ns, dtype=np.int64)
    if anchors.ndim != 1 or source.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    if np.any(np.diff(anchors) < 0) or np.any(np.diff(source) < 0):
        raise ValueError("timestamps must be sorted")
    if max_delta_ns < 0:
        raise ValueError("max_delta_ns must be non-negative")

    result = np.full(anchors.shape, -1, dtype=np.int64)
    used = np.zeros(source.shape, dtype=bool)
    for anchor_index, anchor in enumerate(anchors):
        insertion = int(np.searchsorted(source, anchor))
        candidates: list[tuple[int, int]] = []
        for source_index in (insertion - 1, insertion):
            if 0 <= source_index < source.size and not used[source_index]:
                delta = abs(int(source[source_index]) - int(anchor))
                if delta <= max_delta_ns:
                    candidates.append((delta, source_index))
        if candidates:
            _, best = min(candidates)
            result[anchor_index] = best
            used[best] = True
    return result


def synchronize_topics(
    anchor_ns: np.ndarray,
    topic_timestamps: dict[str, np.ndarray],
    *,
    max_delta_ns: int = 1_000_000,
) -> dict[str, np.ndarray]:
    return {
        topic: nearest_unique_indices(anchor_ns, timestamps, max_delta_ns=max_delta_ns)
        for topic, timestamps in topic_timestamps.items()
    }
