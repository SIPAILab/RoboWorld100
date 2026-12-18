"""Assign source episodes before creating camera views, segments or windows."""

import random
from collections.abc import Mapping

DEFAULT_COUNTS = {"train": 100, "eval": 20, "long_rollout": 5}


def source_id(record):
    value = record["source_episode_id"] if isinstance(record, Mapping) else record
    if not isinstance(value, (str, int)) or not str(value):
        raise ValueError("missing source episode identity")
    return str(value)


def assert_disjoint_splits(splits):
    seen = {}
    for split, records in splits.items():
        for record in records:
            key = source_id(record)
            if seen.setdefault(key, split) != split:
                raise ValueError(f"source episode {key} occurs in {seen[key]} and {split}")


def assign_splits(episodes, *, seed=20260920, counts=None, pools=None):
    """Return source ID -> split. Optional native pools constrain random sampling."""
    counts = DEFAULT_COUNTS if counts is None else counts
    if set(counts) != set(DEFAULT_COUNTS) or any(
        type(n) is not int or n < 0 for n in counts.values()
    ):
        raise ValueError("expected nonnegative counts for train, eval, long_rollout")
    remaining = set(map(source_id, episodes))
    if pools is not None:
        pools = {split: set(map(source_id, rows)) for split, rows in pools.items()}
        assert_disjoint_splits(pools)
    assignment = {}
    for split in DEFAULT_COUNTS:
        eligible = remaining if pools is None else remaining & pools[split]
        if len(eligible) < counts[split]:
            raise ValueError(
                f"{split} needs {counts[split]} source episodes, found {len(eligible)}"
            )
        # The paper selects from sorted native IDs, numerically for LeRobot indexes.
        ordered = (
            sorted(eligible, key=lambda key: (int(key), key))
            if all(k.isdecimal() for k in eligible)
            else sorted(eligible)
        )
        selected = random.Random(seed + (split == "long_rollout")).sample(ordered, counts[split])
        assignment.update(dict.fromkeys(selected, split))
        remaining.difference_update(selected)
    return assignment


def inherit_split(record, assignment):
    return assignment[source_id(record)]
