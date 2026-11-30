"""Canonical raw actions and RGB access; never change the selected frame timeline."""

from pathlib import Path

import numpy as np


def actions(row, task):
    path = Path(row["episode_path"])
    sidecar = path.with_suffix(".actions.npy")
    if sidecar.exists():
        array = np.load(sidecar, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as archive:
            array = archive["actions"]
    if array.shape != (row["frames"] - 1, task["action_dim"]) or not np.isfinite(array).all():
        raise ValueError(f"action geometry mismatch: {path}")
    return array


def video_window(row, task, start, stop):
    path = Path(row["episode_path"])
    sidecar = path.with_suffix(".video.npy")
    if sidecar.exists():
        source = np.load(sidecar, mmap_mode="r", allow_pickle=False)
        if len(source) != row["frames"]:
            raise ValueError("RGB timeline changed")
        array = source[start:stop].copy()
    else:
        with np.load(path, allow_pickle=False) as archive:
            if len(archive["video"]) != row["frames"]:
                raise ValueError("RGB timeline changed")
            array = archive["video"][start:stop].copy()
    h, w = task["resolution"]
    return cosmos_canvas(array, h, w)


def cosmos_canvas(video, height, width):
    # Same torchvision resize and bottom/right padding as Cosmos dataset.
    x = np.asarray(video)
    if x.ndim != 4 or x.shape[-1] != 3 or x.dtype != np.uint8:
        raise ValueError("expected THWC uint8 RGB")
    h, w = x.shape[1:3]
    ratio = min(height / h, width / w, 1.0)
    rh, rw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    if (rh, rw) != (h, w):
        import torch
        from torchvision.transforms import functional as F

        x = (
            F.resize(
                torch.from_numpy(x).permute(0, 3, 1, 2),
                [rh, rw],
                interpolation=F.InterpolationMode.BICUBIC,
                antialias=True,
            )
            .permute(0, 2, 3, 1)
            .numpy()
        )
    ph, pw = height - rh, width - rw
    return np.pad(
        x, ((0, 0), (0, ph), (0, pw), (0, 0)), mode="edge" if ph >= rh or pw >= rw else "reflect"
    )
