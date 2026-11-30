"""Exact dense window exposures, independent of GPU and model libraries."""

import bisect
import hashlib
import json
import math
import random
from functools import lru_cache


class DenseWindowIndex:
    def __init__(self, lengths, transitions=32):
        self.transitions = transitions
        self.ends = []
        total = 0
        for length in lengths:
            if length <= transitions:
                raise ValueError("episode shorter than one complete window")
            total += length - transitions
            self.ends.append(total)
        if not total:
            raise ValueError("empty training windows")

    def __len__(self):
        return self.ends[-1]

    def lookup(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.ends, index)
        start = index - (self.ends[episode - 1] if episode else 0)
        return episode, start, start + self.transitions + 1


def steps_per_epoch(count, world):
    if count <= 0 or world <= 0:
        raise ValueError("positive count and world required")
    return (count + world - 1) // world


@lru_cache(maxsize=2)
def permutation(count, epoch, seed=20260920):
    order = list(range(count))
    random.Random(seed + epoch).shuffle(order)
    return order


def epoch_sample(count, step, rank, world, seed=20260920):
    if step < 1 or not 0 <= rank < world:
        raise ValueError("invalid step or rank")
    epoch, batch = divmod(step - 1, steps_per_epoch(count, world))
    position = batch * world + rank
    valid = min(world, count - batch * world)
    return permutation(count, epoch, seed)[position % count], (
        world / valid if position < count else 0.0
    )


def examples_seen(count, step, world):
    epoch, batch = divmod(step, steps_per_epoch(count, world))
    return epoch * count + min(batch * world, count)


from ..base import UnsupportedPlatformError


def validate_manifest(data, platform=None):
    if str(platform).lower() in ("ego", "das_ego") or any(
        str(t["platform"]).lower() in ("ego", "das_ego") for t in data["tasks"]
    ):
        raise UnsupportedPlatformError("GigaWorld-1 does not support Ego")

    if data.get("schema_version") != 1 or data.get("chunk_length") != 32 or data.get("epochs") != 5:
        raise ValueError("expected schema1, chunk_length32, epochs5")
    tasks = [
        t
        for t in data["tasks"]
        if t["platform"] != "Ego" and (platform is None or t["platform"] == platform)
    ]
    if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("empty or duplicated task IDs")
    for task in tasks:
        if task["platform"] not in (
            "ALOHA",
            "Tianji",
            "Flexiv",
            "Finger",
            "Gripper",
            "Astribot",
            "UMI",
            "Simulator",
        ):
            raise ValueError("unsupported Giga platform")
        if not isinstance(task["prompt"], str) or not task["prompt"].strip():
            raise ValueError("nonempty task prompt required")
        h, w = task["resolution"]
        if h % 16 or w % 16 or min(h, w) <= 0:
            raise ValueError("resolution must be positive [height,width] multiples of16")
        rows = task["splits"]["training"]
        if len(rows) != 100 or len({str(r["source_id"]) for r in rows}) != len(rows):
            raise ValueError("exactly100 unique training sources per task required")
        if any(r["frames"] < 33 for r in rows):
            raise ValueError("training episode shorter than33frames")
        train_ids = {str(r["source_id"]) for r in rows}
        for split in ("evaluation", "long_rollout"):
            if train_ids & {str(r["source_id"]) for r in task["splits"].get(split, [])}:
                raise ValueError("training/held-out source overlap")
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
