"""Supervised endpoint windows over frozen, per-frame SigLIP2 patch features.

Each line of train_manifest.jsonl describes one original capture (split, source_id,
labels, fps, and either video or features). Raw video is a uint8 [T,H,W,3] NPY
with stored_shape for padded canvases. Features are [T,V,256,1024] NPY arrays in contract view order.
The labels NPZ contains native-frame windows [N,2], physical targets [N,D], and
an optional validity mask [N,D]. Ego requires the reconstruction segments and mask.
"""

import json
from pathlib import Path

import numpy as np

from ..contracts import PROFILES, aligned_content, e0_layout, sampled_frames
from .infer import architecture


class EndpointDataset:
    def __init__(self, root, platform, encoder=None):
        self.encoder = encoder
        self.platform = platform
        self.records = []
        targets = []
        masks = []
        self.index = []
        seen = set()
        root = Path(root)
        for line in (root / "train_manifest.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["split"] not in ("train", "training") or row["source_id"] in seen:
                raise ValueError("Expected unique training captures")
            seen.add(row["source_id"])
            cached = "features" in row
            name = "features" if cached else "video"
            inputs = np.load(root / row[name], mmap_mode="r", allow_pickle=False)
            views = 3 if platform == "ego" else architecture(platform)["num_views"] // 2
            if cached:
                if inputs.shape[1:] != (views, 256, 1024) or inputs.dtype.kind != "f":
                    raise ValueError("Unexpected frozen feature geometry")
            elif (
                self.encoder is None
                or inputs.ndim != 4
                or inputs.dtype != np.uint8
                or inputs.shape[-1] != 3
            ):
                raise ValueError("RGB training requires a frozen encoder and a uint8 video")
            with np.load(root / row["labels"], allow_pickle=False) as labels:
                windows = labels["windows"]
                target = labels["targets"].astype(np.float32)
                mask = labels["mask"] if "mask" in labels else np.ones_like(target)
                if platform == "ego" and ("mask" not in labels or "segments" not in row):
                    raise ValueError("Ego training requires reconstruction segments and masks")
            if (
                windows.shape != (len(target), 2)
                or windows.dtype.kind not in "iu"
                or target.shape != (len(windows), architecture(platform)["action_dim"])
                or mask.shape != target.shape
                or not np.isin(mask, [0, 1]).all()
                or not np.isfinite(target[mask > 0]).all()
            ):
                raise ValueError("Invalid training windows, targets or masks")
            # Training may use denser within-segment start positions than evaluation.

            valid = set()
            for ids in sampled_frames(
                platform,
                len(inputs),
                row["fps"],
                row.get("segments"),
                row.get("source_timestamps_ns"),
            ):
                gap = PROFILES[platform]["gap"]
                valid.update(zip(ids[:-gap], ids[gap:]))
            if row["fps"] != PROFILES[platform]["fps"] or not all(
                tuple(w) in valid for w in windows
            ):
                raise ValueError("Endpoint labels violate the native sampling contract")
            target = np.where(mask, target, 0)
            self.index.extend((len(self.records), j) for j in range(len(windows)))
            self.records.append((inputs, windows, target, mask, None if cached else row))
            targets.append(target)
            masks.append(mask)
        if not self.index:
            raise ValueError("No training windows")
        values = np.concatenate(targets)
        valid = np.concatenate(masks) > 0
        if not valid.any(axis=0).all():
            raise ValueError("Missing valid training supervision for a channel")
        lo, hi = np.stack(
            [np.quantile(v[m], [0.01, 0.99]) for v, m in zip(values.T, valid.T)], axis=1
        )
        self.low, self.scale = lo, np.maximum(hi - lo, 1e-6)
        if platform == "ego":
            floors = np.full(57, 0.005)
            for offset in (3, 12, 36):
                floors[offset : offset + 6] = 0.02
            self.low, self.scale = (hi + lo) / 2, np.maximum((hi - lo) / 2, floors)
        self.low, self.scale = self.low.astype(np.float32), self.scale.astype(np.float32)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        record, j = self.index[i]
        inputs, windows, target, mask, row = self.records[record]
        x = inputs[windows[j]]
        if row is not None:
            content = [aligned_content(frame, frame, self.platform, row)[0] for frame in x]
            x = self.encoder(content)
        y = (target[j] - self.low) / self.scale
        if self.platform == "ego":
            x = e0_layout(x[None])[0]
        else:
            x = x.reshape(-1, 256, 1024)
            y = np.clip(2 * y - 1, -1, 1)
        return x, y, mask[j].astype(np.float32)
