"""Recover maximal acquisition-time runs with valid synchronized observations."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    source_episode_id: str
    segment_id: int
    rows: np.ndarray
    source_indices: np.ndarray
    timestamps_ns: np.ndarray


def split_segments(
    source_episode_id,
    timestamps_ns,
    *,
    images_valid,
    vio_valid,
    hand_valid,
    pose_fields=(),
    source_indices=None,
    episode_ids=None,
    max_gap_ns=100_000_000,
):
    times = np.asarray(timestamps_ns)
    if times.ndim != 1 or times.dtype.kind not in "iu" or np.any(times[1:] <= times[:-1]):
        raise ValueError("acquisition timestamps must increase")
    n = len(times)
    if max_gap_ns <= 0:
        raise ValueError("maximum gap must be positive")
    indices = np.arange(n) if source_indices is None else np.asarray(source_indices)
    ids = np.zeros(n, dtype=int) if episode_ids is None else np.asarray(episode_ids)
    if (
        indices.shape != (n,)
        or indices.dtype.kind not in "iu"
        or np.any(indices[1:] <= indices[:-1])
        or ids.shape != (n,)
    ):
        raise ValueError("invalid source frame or episode mapping")
    images, vio, hands = map(np.asarray, (images_valid, vio_valid, hand_valid))
    if images.shape not in ((n,), (n, 6)) or vio.shape != (n,) or hands.shape != (n, 2):
        raise ValueError("validity masks must match the camera/VIO/hand timeline")
    if n < 2:
        return []
    valid = vio.astype(bool) & hands.all(axis=1) & images.reshape(n, -1).all(axis=1)
    for field in pose_fields:
        array = np.asarray(field)
        if array.shape[0] != n:
            raise ValueError("pose field does not match timeline")
        valid &= np.isfinite(array).reshape(n, -1).all(axis=1)
    rows = np.flatnonzero(valid)
    breaks = (
        (np.diff(rows) != 1)
        | (np.diff(indices[rows]) != 1)
        | (np.diff(times[rows]) > max_gap_ns)
        | (ids[rows[1:]] != ids[rows[:-1]])
    )
    runs = np.split(rows, np.flatnonzero(breaks) + 1)
    return [
        Segment(str(source_episode_id), i, run, indices[run], times[run])
        for i, run in enumerate(run for run in runs if len(run) >= 2)
    ]


def transition_runs(src, dst):
    """Group aligned action endpoints without bridging missing transitions."""
    if not len(src) or src.shape != dst.shape:
        raise ValueError("missing Ego transition mapping")
    boundaries = np.flatnonzero(src[1:] != dst[:-1]) + 1
    return [
        np.r_[starts[:1], ends]
        for starts, ends in zip(np.split(src, boundaries), np.split(dst, boundaries), strict=True)
    ]
