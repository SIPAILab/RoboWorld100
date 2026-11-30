"""Appendix D.2 metrics on the complete model canvas."""

import warnings

import numpy as np

from .paired_io import segments_for, validate_arrays


def psnr(mse):
    return float(-10 * np.log10(mse)) if mse else float("inf")


def frame_errors(gt, pred):
    diff = (gt.astype(np.float64) - pred) / 255.0
    return np.abs(diff).mean(), np.square(diff).mean()


def compute_pixel_metrics(gt, pred):
    validate_arrays(gt, pred)
    mae, mse = np.mean([frame_errors(a, b) for a, b in zip(gt, pred)], axis=0)
    return dict(mae=float(mae), mse=float(mse), psnr=psnr(mse))


def frame_ssim(gt, pred):
    from skimage.metrics import structural_similarity

    return float(
        structural_similarity(
            gt,
            pred,
            channel_axis=-1,
            win_size=7,
            gaussian_weights=False,
            use_sample_covariance=True,
            K1=0.01,
            K2=0.03,
            data_range=255,
        )
    )


def compute_ssim(gt, pred):
    validate_arrays(gt, pred)
    return float(np.mean([frame_ssim(a, b) for a, b in zip(gt, pred)]))


def clip_windows(count, segments=None):
    for lo, hi in segments_for(count, segments):
        starts = range(lo, hi - 15, 8)
        for start in starts:
            yield start, start + 16
        if starts and starts[-1] != hi - 16:
            yield hi - 16, hi


def compute_frame_fid(episodes, *, device="cuda", weights=None):
    """Pool frames across a single task/split. Episodes yield (gt,pred,segments)."""
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance

    args = {"feature_extractor_weights_path": str(weights)} if weights else {}
    fid = FrechetInceptionDistance(feature=2048, normalize=False, sync_on_compute=False, **args).to(
        device
    )
    count = 0
    with torch.inference_mode():
        for gt, pred, _ in episodes:
            validate_arrays(gt, pred)
            for start in range(0, len(gt), 32):
                for video, real in ((gt, True), (pred, False)):
                    fid.update(
                        torch.from_numpy(video[start : start + 32])
                        .permute(0, 3, 1, 2)
                        .contiguous()
                        .to(device),
                        real=real,
                    )
            count += len(gt)
    if count < 2:
        raise ValueError("FID needs at least two frames")
    # TorchMetrics accumulates moments and computes the distance in float64.
    # Preserve the float64 distance on return as well as during accumulation.
    # TorchMetrics otherwise casts its final scalar to the image feature dtype.
    fid.orig_dtype = torch.float64
    value = float(fid.compute().item())
    if not np.isfinite(value):
        raise ValueError("Nonfinite frame FID")
    return value


def compute_fvd_r3d18(episodes, *, device="cuda", weights=None):
    """Extract Kinetics-400 features in batches of eight within segment boundaries."""
    features = [[], []]
    from itertools import chain, islice

    def eligible():
        for gt, pred, segments in episodes:
            validate_arrays(gt, pred)
            for lo, hi in clip_windows(len(gt), segments):
                yield gt[lo:hi], pred[lo:hi]

    clips = eligible()
    first = list(islice(clips, 2))
    if len(first) < 2:
        raise ValueError("FVD needs at least two clips per distribution")
    clips = chain(first, clips)
    import torch
    from torch.nn.functional import interpolate
    from torchvision.models.video import R3D_18_Weights, r3d_18

    pretrained = R3D_18_Weights.KINETICS400_V1
    model = r3d_18(weights=None if weights else pretrained)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    transform = pretrained.transforms()
    mean, std = [
        torch.tensor(v, device=device).reshape(1, 3, 1, 1, 1)
        for v in (transform.mean, transform.std)
    ]
    with torch.inference_mode():
        while batch := list(islice(clips, 8)):
            for i, out in enumerate(features):
                x = (
                    torch.from_numpy(np.stack([pair[i] for pair in batch]))
                    .permute(0, 4, 1, 2, 3)
                    .to(device, torch.float32)
                    / 255
                )
                x = interpolate(x, size=(16, 112, 112), mode="trilinear", align_corners=False)
                out.append(model((x - mean) / std).cpu().numpy().reshape(-1, 512))
    return frechet_distance(*(np.concatenate(side) for side in features))


def frechet_distance(
    real_features: np.ndarray, fake_features: np.ndarray, eps: float = 1e-6
) -> float:
    from scipy import linalg

    real = np.asarray(real_features, dtype=np.float64)
    fake = np.asarray(fake_features, dtype=np.float64)
    if real.ndim != 2 or fake.ndim != 2:
        raise ValueError(f"expected feature matrices [N,D], got {real.shape} and {fake.shape}")
    if real.shape[1] != fake.shape[1]:
        raise ValueError(f"feature dimension mismatch: {real.shape[1]} vs {fake.shape[1]}")
    if real.shape[0] < 2 or fake.shape[0] < 2:
        raise ValueError(
            f"FVD needs at least 2 clips per side, got {real.shape[0]} and {fake.shape[0]}"
        )

    mu_real = real.mean(axis=0)
    mu_fake = fake.mean(axis=0)
    sigma_real = np.atleast_2d(np.cov(real, rowvar=False))
    sigma_fake = np.atleast_2d(np.cov(fake, rowvar=False))

    diff = mu_real - mu_fake
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        covmean = linalg.sqrtm(sigma_real @ sigma_fake)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma_real.shape[0]) * eps
        covmean = linalg.sqrtm((sigma_real + offset) @ (sigma_fake + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0.0, atol=1e-3):
            raise ValueError("complex covariance square root has a large imaginary component")
        covmean = covmean.real

    distance = float(
        diff.dot(diff) + np.trace(sigma_real) + np.trace(sigma_fake) - 2.0 * np.trace(covmean)
    )
    if not np.isfinite(distance):
        raise ValueError("Nonfinite Fréchet distance")
    return max(distance, 0.0)
