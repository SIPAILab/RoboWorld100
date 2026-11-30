"""Fit percentile statistics to training transitions and apply them to any split."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def raw_gripper(values):
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("gripper readings must be finite")
    return values


def calibrate_gripper(values, closed_value, open_value):
    span = open_value - closed_value
    if not np.isfinite([closed_value, open_value, span]).all() or abs(span) < 1e-8:
        raise ValueError("gripper endpoints must be finite and distinct")
    return np.clip((raw_gripper(values) - closed_value) / span, 0, 1)


@dataclass(frozen=True)
class NormalizationStats:
    q01: np.ndarray
    q99: np.ndarray
    count: int
    split: str = "train"

    def __post_init__(self):
        for name in ("q01", "q99"):
            values = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if values.ndim != 1 or not values.size or not np.isfinite(values).all():
                raise ValueError("expected a finite vector of percentiles")
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        if self.q01.shape != self.q99.shape or np.any(self.q01 > self.q99):
            raise ValueError("inconsistent percentile bounds")
        if self.split != "train" or type(self.count) is not int or self.count < 1:
            raise ValueError("stats require nonempty train provenance")

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                dict(
                    split=self.split, count=self.count, q01=self.q01.tolist(), q99=self.q99.tolist()
                ),
                indent=2,
            )
            + "\n"
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(data["q01"], data["q99"], data["count"], data["split"])


def fit_normalization(episodes):
    """Fit from (split, [transitions, dimensions]) pairs. Reject mixed provenance."""
    rows = []
    for split, actions in episodes:
        if split != "train":
            raise ValueError("percentiles can only be fit on train transitions")
        array = np.asarray(actions)
        if array.ndim != 2 or min(array.shape) < 1 or not np.isfinite(array).all():
            raise ValueError("expected nonempty finite action matrices")
        rows.append(array)
    if not rows:
        raise ValueError("no training episodes")
    values = np.concatenate(rows)
    lo, hi = np.quantile(values, [0.01, 0.99], axis=0)
    return NormalizationStats(lo, hi, len(values))


def normalize_actions(actions, stats, *, pad_to_64=False):
    """With padding, return (normalized actions, boolean mask over 64 dimensions)."""
    values = np.asarray(actions)
    dim = stats.q01.size
    if values.ndim < 1 or values.shape[-1] != dim or not np.isfinite(values).all():
        raise ValueError("actions must match the finite training dimensions")
    scaled = 2 * (values - stats.q01) / np.maximum(stats.q99 - stats.q01, 1e-8) - 1
    scaled = np.clip(scaled, -1, 1).astype(np.float32)
    if not pad_to_64:
        return scaled
    if dim > 64:
        raise ValueError("Cosmos padding supports up to 64 dimensions")
    result = np.zeros((*scaled.shape[:-1], 64), dtype=np.float32)
    result[..., :dim] = scaled
    return result, np.arange(64) < dim
