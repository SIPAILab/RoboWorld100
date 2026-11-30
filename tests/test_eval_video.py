import numpy as np
import pytest

from roboworld100.eval.paired_io import frame_hash, read_pair
from roboworld100.eval.video_metrics import (
    clip_windows,
    compute_fvd_r3d18,
    compute_pixel_metrics,
    compute_ssim,
    frechet_distance,
)


def test_pixels_include_frame_zero_and_pool_before_log():
    gt = np.zeros((2, 9, 9, 3), np.uint8)
    pred = gt.copy()
    pred[0] = 255
    assert compute_pixel_metrics(gt, gt) == dict(mae=0, mse=0, psnr=float("inf"))
    assert compute_pixel_metrics(gt, pred) == pytest.approx(
        dict(mae=0.5, mse=0.5, psnr=10 * np.log10(2))
    )


def test_ssim_uniform_window_channel_average():
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(17)
    a = rng.integers(0, 256, (3, 11, 13, 3), dtype=np.uint8)
    b = np.roll(a, 2, axis=1)
    expected = np.mean(
        [
            structural_similarity(
                x[..., i],
                y[..., i],
                win_size=7,
                data_range=255,
                K1=0.01,
                K2=0.03,
                gaussian_weights=False,
                use_sample_covariance=True,
            )
            for x, y in zip(a, b)
            for i in range(3)
        ]
    )
    assert compute_ssim(a, b) == pytest.approx(expected, abs=1e-14)


def test_fvd_tail_short_segment_and_episode_guard():
    assert list(clip_windows(63, [(0, 26), (26, 40), (40, 63)])) == [
        (0, 16),
        (8, 24),
        (10, 26),
        (40, 56),
        (47, 63),
    ]
    assert list(clip_windows(24)) == [(0, 16), (8, 24)]

    def pair(n):
        return (np.zeros((n, 8, 8, 3), np.uint8),) * 2 + (None,)

    with pytest.raises(ValueError, match="two clips"):
        compute_fvd_r3d18([pair(15), pair(16)])
    with pytest.raises(ValueError, match="two clips"):
        compute_fvd_r3d18([pair(10), pair(10)])


def test_frechet_sample_covariance_and_fallback(monkeypatch):
    from scipy import linalg

    a = np.array([[0], [2]])
    b = np.array([[0], [4]])
    assert frechet_distance(a, b) == pytest.approx(3)
    calls = []

    def nonfinite_then_sqrt(matrix):
        calls.append(matrix.copy())
        return np.sqrt(matrix) if len(calls) > 1 else matrix * np.nan

    monkeypatch.setattr(linalg, "sqrtm", nonfinite_then_sqrt)
    assert frechet_distance(a, b) == pytest.approx(3, abs=1e-5)
    np.testing.assert_allclose(calls[0], [[16]])
    np.testing.assert_allclose(calls[1], [[(2 + 1e-6) * (8 + 1e-6)]], rtol=0, atol=1e-13)


def test_pair_checksum_and_cross_model_reference(model_tmpdir):
    path = model_tmpdir / "pair.npz"
    gt = np.zeros((5, 9, 8, 3), np.uint8)
    pred = np.full_like(gt, 3)
    row = dict(
        platform="aloha",
        task_id="a",
        episode_id="e",
        source_id="src",
        fps=30,
        frames=5,
        resolution=[9, 8],
        gt_frames_sha256=frame_hash(gt),
        split="evaluation",
        raw_npz=str(path),
    )
    refs = {}
    np.savez(path, gt=gt, pred=pred, fps=30)
    assert read_pair(row, refs)[2] == [(0, 5)]
    for edit in [
        dict(fps=15),
        dict(frames=4),
        dict(pred_source_id="bad"),
        dict(resolution=[8, 8]),
        dict(gt_frames_sha256="bad"),
        dict(source_id="other"),
    ]:
        with pytest.raises(ValueError):
            read_pair({**row, **edit}, refs)
    np.savez(path, gt=pred, pred=gt, fps=30)
    with pytest.raises(ValueError, match="reference"):
        read_pair({**row, "gt_frames_sha256": frame_hash(pred)}, refs)
    np.savez(path, gt=gt, pred=pred.astype(float), fps=30)
    with pytest.raises(ValueError, match="uint8"):
        read_pair(row)
