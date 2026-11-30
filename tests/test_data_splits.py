from collections import Counter

import pytest

from roboworld100.data.splits import (
    DEFAULT_COUNTS,
    assert_disjoint_splits,
    assign_splits,
    inherit_split,
)


def test_seeded_protocol_and_inheritance():
    ids = [str(i) for i in range(170)]
    records = [
        dict(source_episode_id=key, camera=c, segment_id=c // 2, window=c * 10)
        for key in ids
        for c in range(6)
    ]
    split = assign_splits(records, seed=42)
    assert Counter(split.values()) == DEFAULT_COUNTS
    assert split == assign_splits(reversed(records), seed=42)
    assert split != assign_splits(records, seed=43)
    for record in records:
        if record["source_episode_id"] in split:
            assert inherit_split(record, split) == split[record["source_episode_id"]]


def test_native_pools_and_leakage():
    ids = list(range(170))
    pools = dict(train=ids[:120], eval=ids[120:160], long_rollout=ids[160:])
    split = assign_splits(ids, pools=pools)
    assert all(int(k) in pools[v] for k, v in split.items())
    record = dict(source_episode_id="same", segment_id=0)
    with pytest.raises(ValueError, match="occurs"):
        assert_disjoint_splits(dict(train=[record], eval=[dict(record, segment_id=1)]))
    with pytest.raises(ValueError):
        assign_splits(["a"] * 125)
