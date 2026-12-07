"""Lossless paired rollout archives and cross-model reference identities."""

import hashlib
import json
from pathlib import Path

import numpy as np

from roboworld100.catalog import load_task_catalog


def frame_hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def segments_for(count, segments=None):
    if type(count) is not int or count <= 0:
        raise ValueError("Expected positive integer frame count")
    if segments is None:
        return [(0, count)]
    bounds = []
    cursor = 0
    for segment in segments:
        start, end = (
            (segment["start"], segment["end_exclusive"]) if isinstance(segment, dict) else segment
        )
        if (
            type(start) is not int
            or type(end) is not int
            or start != cursor
            or not start < end <= count
        ):
            raise ValueError("Segments must partition all frames in order")
        bounds.append((start, end))
        cursor = end
    if cursor != count:
        raise ValueError("Incomplete segment coverage")
    return bounds


def validate_arrays(gt, pred):
    if (
        gt.shape != pred.shape
        or gt.ndim != 4
        or gt.shape[-1] != 3
        or min(gt.shape) < 1
        or gt.dtype != np.uint8
        or pred.dtype != np.uint8
    ):
        raise ValueError("Expected matching nonempty lossless uint8 [T,H,W,3] arrays")


def read_pair(row, references=None):
    path = Path(row["raw_npz"])
    if "raw_npz_sha256" in row and file_hash(path) != row["raw_npz_sha256"]:
        raise ValueError("Archive checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        gt, pred, fps = (archive[k] for k in ("gt", "pred", "fps"))
        validate_arrays(gt, pred)
        if (
            isinstance(row["fps"], bool)
            or fps.ndim
            or fps.dtype.kind not in "iuf"
            or not np.isfinite(fps)
            or fps <= 0
            or fps.item() != row["fps"]
        ):
            raise ValueError("FPS mismatch")
        if (
            type(row["frames"]) is not int
            or len(gt) != row["frames"]
            or tuple(row.get("resolution", gt.shape[1:3])) != gt.shape[1:3]
        ):
            raise ValueError("Rollout geometry mismatch")
        for key in ("source_id", "gt_source_id", "pred_source_id"):
            if row.get(key, row["source_id"]) != row["source_id"] or (
                key in archive and str(archive[key].item()) != str(row["source_id"])
            ):
                raise ValueError("Rollout source_id mismatch")
        segments = row.get("segments")
        if "segment_bounds" in archive:
            raw_bounds = segments_for(len(gt), archive["segment_bounds"].tolist())
            if segments is not None and raw_bounds != segments_for(len(gt), segments):
                raise ValueError("Manifest and archive segment bounds differ")
            segments = raw_bounds
        if row["platform"] == "ego" and segments is None:
            raise ValueError("Ego rollouts require explicit reconstruction segments")
        bounds = segments_for(len(gt), segments)
    hashes = {
        side + "_frames_sha256": frame_hash(frames) for side, frames in (("gt", gt), ("pred", pred))
    }
    if any(row.get(k, v) != v for k, v in hashes.items()):
        raise ValueError("Frame checksum mismatch")
    if references is not None:
        key = (row["platform"], row["task_id"], row["split"], row["episode_id"])
        binding = (
            row["source_id"],
            gt.shape,
            row["fps"],
            tuple(bounds),
            row.get("prompt"),
            hashes["gt_frames_sha256"],
        )
        if references.setdefault(key, binding) != binding:
            raise ValueError(f"Different reference trajectory for {key}")
    return gt, pred, bounds, hashes


MODEL_NAMES = {
    "nano": "cosmos3_nano",
    "edge": "cosmos3_edge",
    "giga": "gigaworld_1",
    "dreamdojo2b": "dreamdojo_2b",
    "cosmos_nano": "cosmos3_nano",
    "cosmos_edge": "cosmos3_edge",
    "gigaworld": "gigaworld_1",
}


def model_name(name):
    key = name.lower().replace("-", "_").replace(" ", "_")
    return MODEL_NAMES.get(key, key)


def prepared_rows(directory):
    """Bind legacy rollout receipts to their sibling Phase 2 adapter manifest."""
    path = directory / "adapter_manifest.json"
    if not path.is_file():
        return None
    prepared = {}
    for task in json.loads(path.read_text())["tasks"]:
        for split, episodes in task["splits"].items():
            for episode in episodes:
                key = (str(task["task_id"]), split, str(episode["episode_id"]))
                if key in prepared:
                    raise ValueError(f"Duplicate prepared record {key}")
                prepared[key] = dict(
                    episode,
                    fps=task["fps"],
                    prompt=task["prompt"],
                    resolution=task["resolution"],
                    platform=task["platform"],
                )
    return prepared


def bind_prepared(row, prepared):
    key = tuple(str(row[k]) for k in ("task_id", "split", "episode_id"))
    if key not in prepared:
        raise ValueError(f"Rollout absent from prepared source manifest: {key}")
    original = prepared[key]
    for k in (
        "source_id",
        "frames",
        "fps",
        "prompt",
        "resolution",
        "stored_shape",
        "segments",
        "source_timestamps_ns",
        "idm_valid_starts",
        "segment_reset_count",
    ):
        if k in original:
            if k in row and row[k] != original[k]:
                raise ValueError(f"Prepared {k} mismatch for {key}")
            row[k] = original[k]
    row.setdefault("platform", original["platform"])


def load_manifest(input_dir, models=(), platform=None):
    """Read one pairs manifest or a tree of Phase 2 rollout directories."""
    base = Path(input_dir)
    paths = [base] if base.is_file() else sorted(base.rglob("pairs*.json"))
    catalog = {t.task_id: t for t in load_task_catalog()}
    rows = []
    seen = set()
    for path in paths:
        prepared = prepared_rows(path.parent)
        manifest = json.loads(path.read_text())
        if manifest.get("passed") is False:
            raise ValueError(f"Failed rollout manifest {path}")
        for raw in manifest["pairs"]:
            row = {**raw}
            if prepared is not None:
                bind_prepared(row, prepared)
            task = catalog.get(str(row["task_id"]).zfill(3))
            # Legacy GigaWorld worker manifests omit model and device from each pair.
            model = row.get(
                "model", manifest.get("model", "giga" if "worker" in manifest else None)
            )
            if model is None:
                raise ValueError("Missing model in rollout manifest")
            row["model"] = model_name(model)
            row["platform"] = row.get(
                "platform", row.get("device", task.platform if task else platform)
            )
            row["platform"] = str(row["platform"]).lower().replace(" ", "_")
            row["platform"] = {"umi": "umi_single", "simulator": "simulation"}.get(
                row["platform"], row["platform"]
            )
            if models and row["model"] not in models or platform and row["platform"] != platform:
                continue
            row["category"] = row.get("category", task.category if task else None)
            if not row["category"] or row.get("source_id") in ("", None):
                raise ValueError("Missing task category or source identity")
            row["task_id"], row["episode_id"] = str(row["task_id"]), str(row["episode_id"])
            key = tuple(row[k] for k in ("platform", "model", "task_id", "split", "episode_id"))
            if key in seen:
                raise ValueError(f"Duplicate rollout {key}")
            seen.add(key)
            if not row.get("raw_npz"):
                raise ValueError("Pair manifest row is missing required 'raw_npz' archive path")
            archive = Path(row["raw_npz"])
            row["raw_npz"] = str(archive if archive.is_absolute() else path.parent / archive)
            if "stored_shape" not in row and row.get("source_episode_path"):
                source = path.parent / row["source_episode_path"]
                sidecar = source.with_suffix(".video.npy")
                if sidecar.is_file():
                    row["stored_shape"] = list(
                        np.load(sidecar, mmap_mode="r", allow_pickle=False).shape[1:]
                    )
                elif (source.parent / "metadata.json").is_file():
                    meta = json.loads((source.parent / "metadata.json").read_text())
                    if "video_shape" in meta:
                        row["stored_shape"] = meta["video_shape"][1:]
            rows.append(row)
    if not rows or set(models) - {r["model"] for r in rows}:
        raise ValueError("No paired inputs for one or more requested models")
    return rows
