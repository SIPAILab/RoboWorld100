"""Dispatch visual-only paired inference to each platform's frozen checkpoint."""

import hashlib
import json

import numpy as np

from ..paired_io import file_hash
from .contracts import PROFILES, aligned_content, endpoint_windows
from .metrics import (
    ego_metrics,
    endpoint_metrics,
    pose10_metrics,
    pose20_metrics,
    trajectory_metrics,
)


def backend_for(platform):
    return "groot" if platform in ("finger", "gripper") else "siglip2"


def load_idm(platform, settings):
    if file_hash(settings["checkpoint"]) != settings["sha256"]:
        raise ValueError(f"{platform} frozen checkpoint checksum mismatch")
    import torch

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if backend_for(platform) == "groot":
        from .groot.infer import GrootIDM

        return GrootIDM(platform, settings)
    from .siglip2.infer import Siglip2IDM

    return Siglip2IDM(platform, settings)


def evaluate_idm(gt, pred, row, bounds, model):
    platform = row["platform"]
    if platform == "astribot" and "idm_valid_starts" in row:
        # The FK audit may trim leading invalid source frames. Preserve its phase.
        starts = np.asarray(row["idm_valid_starts"])
        ends = starts + PROFILES[platform]["gap"]
        if (
            row["fps"] != PROFILES[platform]["fps"]
            or starts.ndim != 1
            or starts.dtype.kind not in "iu"
            or not len(starts)
            or np.any(np.diff(starts.astype(np.int64)) <= 0)
            or not all(any(lo <= a < b < hi for lo, hi in bounds) for a, b in zip(starts, ends))
        ):
            raise ValueError("Invalid audited Astribot endpoints")
        windows = np.column_stack((starts, ends))
    else:
        windows = endpoint_windows(
            platform, len(gt), row["fps"], bounds, row.get("source_timestamps_ns")
        )
    gt_frames, pred_frames = {}, {}
    for j in np.unique(windows):
        gt_frames[int(j)], pred_frames[int(j)] = aligned_content(gt[j], pred[j], platform, row)
    identity = [str(row[k]) for k in ("task_id", "split", "episode_id")]
    seed = int(
        hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:8], 16
    ) % (2**31 - 1)
    a, b = [model.predict(frames, windows, seed) for frames in (pred_frames, gt_frames)]
    if platform == "ego":
        metrics = ego_metrics(a, b)
    else:
        fn = (
            endpoint_metrics
            if backend_for(platform) == "groot"
            else pose10_metrics
            if platform == "umi_single"
            else pose20_metrics
        )
        metrics = fn(a, b, model.gripper_scale)
    return trajectory_metrics(metrics), dict(
        starts=windows[:, 0].tolist(),
        ends=windows[:, 1].tolist(),
        metrics={k: v.tolist() for k, v in metrics.items()},
        seed=seed,
    )
