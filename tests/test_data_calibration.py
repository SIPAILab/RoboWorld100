import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from roboworld100.data.calibration import (
    NormalizationStats,
    calibrate_gripper,
    fit_normalization,
    normalize_actions,
    raw_gripper,
)


def test_train_only_quantiles_clip_pad_and_mask():
    data = np.column_stack([np.arange(101), np.ones(101)])
    stats = fit_normalization([("train", data[:80]), ("train", data[80:])])
    np.testing.assert_equal(stats.q01, [1, 1])
    np.testing.assert_equal(stats.q99, [99, 1])
    output, mask = normalize_actions([[-100, 1], [50, 1], [1000, 1]], stats, pad_to_64=True)
    np.testing.assert_array_equal(output[:, :2], [[-1, -1], [0, -1], [1, -1]])
    np.testing.assert_array_equal(mask, np.arange(64) < 2)
    assert output.shape == (3, 64) and not output[:, 2:].any()
    with pytest.raises(ValueError, match="train"):
        fit_normalization([("train", data), ("eval", data + 1000)])


def test_stats_json_roundtrip_and_provenance():
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "normalization_stats.json"
        stats = fit_normalization([("train", [[1, 2], [3, 4]])])
        stats.save(path)
        loaded = NormalizationStats.load(path)
        np.testing.assert_equal(loaded.q01, stats.q01)
        np.testing.assert_equal(loaded.q99, stats.q99)
        assert loaded.count == 2 and loaded.split == "train"
        data = json.loads(path.read_text())
        del data["split"]
        path.write_text(json.dumps(data))
        with pytest.raises(KeyError):
            NormalizationStats.load(path)


def test_gripper_direction_and_finger_raw_scalar():
    values = [-1.0, 0.0, 0.5, 1.0, 2.0]
    np.testing.assert_equal(calibrate_gripper(values, 1, 0), [1, 1, 0.5, 0, 0])
    np.testing.assert_equal(raw_gripper(values), values)
    with pytest.raises(ValueError):
        calibrate_gripper(values, 1, 1)
