from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import TIANJI_ACTION16_SOURCE_COLUMNS


def select_tianji_action16(
    values: np.ndarray,
    columns: tuple[int, ...] = TIANJI_ACTION16_SOURCE_COLUMNS,
) -> np.ndarray:
    """Select the two 7-DoF arms and their grippers from Tianji 30D rows."""

    source = np.asarray(values, dtype=np.float32)
    if source.ndim < 1 or source.shape[-1] != 30 or not np.isfinite(source).all():
        raise ValueError(f"Tianji source rows must be finite [...,30], got {source.shape}")
    if tuple(columns) != TIANJI_ACTION16_SOURCE_COLUMNS:
        raise ValueError("the schema-8 Tianji 30D-to-16D column order is immutable")
    return np.ascontiguousarray(source[..., columns], dtype=np.float32)


def quantile_normalize_actions(actions: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    """Normalize physical Tianji actions with the Cosmos training quantiles."""
    value = np.asarray(actions, dtype=np.float32)
    lower = np.asarray(q01, dtype=np.float32)
    upper = np.asarray(q99, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != 16 or not np.isfinite(value).all():
        raise ValueError(f"Tianji actions must be finite [T,16], got {value.shape}")
    if (
        lower.shape != (16,)
        or upper.shape != (16,)
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
    ):
        raise ValueError(f"quantile stats must be finite [16], got {lower.shape}, {upper.shape}")
    denominator = np.maximum(upper - lower, np.float32(1e-8))
    return np.clip(2.0 * (value - lower) / denominator - 1.0, -1.0, 1.0).astype(np.float32)


def quantile_denormalize_actions(
    normalized_actions: np.ndarray,
    q01: np.ndarray,
    q99: np.ndarray,
) -> np.ndarray:
    """Map SAC actions in ``[-1,1]`` to absolute Tianji joint targets."""

    value = np.asarray(normalized_actions, dtype=np.float32)
    lower = np.asarray(q01, dtype=np.float32)
    upper = np.asarray(q99, dtype=np.float32)
    if value.ndim not in {1, 2} or value.shape[-1] != 16 or not np.isfinite(value).all():
        raise ValueError(
            f"normalized Tianji actions must be finite [16] or [T,16], got {value.shape}"
        )
    if np.any(value < -1.000001) or np.any(value > 1.000001):
        raise ValueError("normalized Tianji actions must lie in [-1,1]")
    if (
        lower.shape != (16,)
        or upper.shape != (16,)
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
    ):
        raise ValueError(f"quantile stats must be finite [16], got {lower.shape}, {upper.shape}")
    if np.any(upper <= lower):
        raise ValueError("every Tianji action q99 must be strictly greater than q01")
    clipped = np.clip(value, -1.0, 1.0)
    physical = lower + (clipped + 1.0) * np.float32(0.5) * (upper - lower)
    return np.ascontiguousarray(physical, dtype=np.float32)


def load_quantile_action_stats(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the q01/q99 pair from the pinned Cosmos action-stat artifact."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))

    def find_pair(value):
        if isinstance(value, dict):
            if "q01" in value and "q99" in value:
                lower = np.asarray(value["q01"], dtype=np.float32)
                upper = np.asarray(value["q99"], dtype=np.float32)
                if lower.shape == (16,) and upper.shape == (16,):
                    return lower, upper
            for child in value.values():
                pair = find_pair(child)
                if pair is not None:
                    return pair
        return None

    result = find_pair(payload)
    if result is None:
        raise ValueError(f"could not find 16D q01/q99 in {path}")
    lower, upper = result
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(upper <= lower):
        raise ValueError(f"invalid 16D q01/q99 in {path}")
    return lower, upper
