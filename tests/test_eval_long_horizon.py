import numpy as np
import pytest

from roboworld100.eval.idm.contracts import endpoint_windows
from roboworld100.eval.long_horizon.bootstrap import category_bootstrap
from roboworld100.eval.long_horizon.stages import (
    degradation,
    progress_stages,
    stage_ids,
    streaming_pixel_stages,
    window_stages,
)


def test_thirds_and_streaming_pixels():
    assert stage_ids([0, 2, 4, 6], 6).tolist() == [0, 1, 2, 2]
    a = np.zeros((8, 8, 8, 3), np.uint8)
    b = a + np.arange(8, dtype=np.uint8)[:, None, None, None]
    result = streaming_pixel_stages(a, b)
    assert result["frame_counts"] == [3, 2, 3]
    m = result["metrics"]
    for i, ids in enumerate(([0, 1, 2], [3, 4], [5, 6, 7])):
        diff = np.asarray(ids) / 255
        assert m["mse"]["stages"][i] == pytest.approx((diff**2).mean())
        assert m["psnr"]["stages"][i] == pytest.approx(-10 * np.log10((diff**2).mean()))
        assert m["mae"]["stages"][i] == pytest.approx(diff.mean())
    assert m["ssim"]["stages"][0] > m["ssim"]["stages"][2]


def test_boundary_interpolation_uses_absolute_error_and_preserves_integral():
    t = [0, 2, 4, 5]
    real = [0, 1, 1, 0]
    pred = [1, 0, 0.5, 0]
    r = progress_stages(t, real, pred, 5)
    assert r["stages"][0] == 0
    assert r["whole"] == pytest.approx(25)
    assert np.mean(r["stages"]) == pytest.approx(r["whole"], abs=1e-12)
    assert degradation([1, 1, 3], "position_mm") == 2
    assert degradation([90, 85, 80], "progress_similarity_score") == 10
    assert degradation([25, 24, 22], "psnr") == 3


def test_midpoint_assignment_after_simulation_mapping():
    w = endpoint_windows("simulation", 101, 25)
    values = np.arange(len(w))
    got = window_stages(*w.T, values, 101, 25)
    mid = w.mean(axis=1)
    bins = np.searchsorted([100 / 3, 200 / 3], mid, side="right")
    np.testing.assert_allclose(got["stages"], [values[bins == i].mean() for i in range(3)])


def test_paired_bootstrap_matches_fixed_rng_draws():
    rows = []
    for m, offset in (("nano", 0), ("edge", 3)):
        for i, d in enumerate([1, 3, 9]):
            rows.append(
                dict(
                    task_id="a",
                    category="one",
                    source_id=str(i),
                    model=m,
                    metrics={"mae": dict(stages=[0, 0, d + offset], degradation=d + offset)},
                )
            )
    result = category_bootstrap(rows, "mae", ["nano", "edge"])
    rng = np.random.default_rng(42)
    boot = np.array([1, 3, 9])[rng.integers(0, 3, (10000, 3))].mean(axis=1)
    a = result["models"]["nano"]
    assert a["degradation"] == pytest.approx(13 / 3)
    np.testing.assert_allclose(a["ci95"][-1], np.quantile(boot, [0.025, 0.975]))
    np.testing.assert_allclose(result["paired_differences"]["nano_minus_edge"]["ci95"], [-3, -3])
    assert result == category_bootstrap(rows[::-1], "mae", ["nano", "edge"])
    with pytest.raises(ValueError, match="identical"):
        category_bootstrap(rows[:-1], "mae", ["nano", "edge"])
