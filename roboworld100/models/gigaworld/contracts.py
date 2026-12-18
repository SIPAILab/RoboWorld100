"""Exact dense window exposures, independent of GPU and model libraries."""

import hashlib
import json
import math

from ..base import GIGA_NAMES, UnsupportedPlatformError, validate_splits
from ..sampling import (
    DenseWindowIndex,
    dense_starts,
    epoch_sample,
    examples_seen,
    permutation,
    resolution_pair,
    steps_per_epoch,
)

__all__ = [
    "DenseWindowIndex",
    "epoch_sample",
    "examples_seen",
    "permutation",
    "steps_per_epoch",
    "validate_manifest",
    "window_key",
    "estimate_cache_bytes",
    "validate_initial_history",
]


def validate_manifest(data, platform=None):
    if str(platform).lower() in ("ego", "das_ego") or any(
        str(t["platform"]).lower() in ("ego", "das_ego") for t in data["tasks"]
    ):
        raise UnsupportedPlatformError("GigaWorld-1 does not support Ego")

    if data.get("schema_version") != 1 or data.get("chunk_length") != 32:
        raise ValueError("expected schema 1 and 32 transitions")
    epochs = data.get("epochs", 5)
    if type(epochs) is not int or epochs < 1:
        raise ValueError("expected positive epochs")
    tasks = [t for t in data["tasks"] if platform is None or t["platform"] == platform]
    validate_splits({"tasks": tasks}, unique_sources=True)
    for task in tasks:
        if task["platform"] not in GIGA_NAMES.values():
            raise ValueError("unsupported Giga platform")
        if not isinstance(task["prompt"], str) or not task["prompt"].strip():
            raise ValueError("nonempty task prompt required")
        if not isinstance(task["resolution"], (tuple, list)):
            raise ValueError("GigaWorld resolution requires a height and width pair")
        resolution_pair(task["resolution"])
        for row in task["splits"]["training"]:
            dense_starts(row["frames"])
    return tasks


def window_key(**identity):
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def estimate_cache_bytes(geometries, safety_factor=1.3):
    # target9+control9+first-image short-history2,16 channels,float32.
    raw = sum(count * 16 * 20 * (h // 8) * (w // 8) * 4 for count, h, w in geometries)
    return math.ceil(raw * safety_factor)


def validate_initial_history(batch):
    """Only the short first-image conditioning may be populated at startup."""
    for key in ("latents_history_mid", "latents_history_long"):
        if batch[key].count_nonzero():
            raise ValueError(f"Nonzero initial history in {key}")
