"""Autoregressive 32-transition sampling and lossless RGB pair export."""

import tempfile
from pathlib import Path

import numpy as np

from roboworld100.data.contracts import model_canvas

from .base import write_json
from .cosmos3.contracts import segments_for


def episode_rollout(gt, actions, row, platform, generate, *, keep_initial):
    if gt.dtype != np.uint8 or gt.ndim != 4 or gt.shape[-1] != 3 or len(gt) != row["frames"]:
        raise ValueError("Invalid RGB episode")
    if len(actions) != len(gt) - 1 or not np.isfinite(actions).all():
        raise ValueError("Invalid transition actions")
    segments = segments_for(row) if platform == "ego" else [dict(start=0, end_exclusive=len(gt))]
    pred = np.empty_like(gt)
    chunks = []
    for segment in segments:
        begin, end = segment["start"], segment["end_exclusive"]
        first = gt[begin].copy()
        for i, start in enumerate(range(begin, max(begin + 1, end - 1), 32)):
            valid = min(32, end - start - 1)
            if valid:
                real = actions[start : start + valid]
                padded = np.concatenate([real, np.repeat(real[-1:], 32 - valid, axis=0)])
            else:
                padded = np.zeros((32, actions.shape[1]), dtype=actions.dtype)
            generated = generate(first, padded, 42 + i)
            if generated.shape != (33, *first.shape) or generated.dtype != np.uint8:
                raise ValueError("Generator must return 33 uint8 RGB frames")
            if i == 0:
                pred[begin] = first if keep_initial else generated[0]
            pred[start + 1 : start + 1 + valid] = generated[1 : 1 + valid]
            first = generated[valid].copy()
            chunks.append(dict(start_transition=start, valid_transitions=valid, seed=42 + i))
    return pred, chunks


def export_split(args, data, sampler, *, keep_initial, canvas=model_canvas):
    pairs = []
    for task_i, task in enumerate(data["tasks"]):
        generate = sampler(task_i, task)
        for row in task["splits"][args.split]:
            source = Path(row["episode_path"])
            video = Path(row.get("video_memmap_path", source.with_suffix(".video.npy")))
            actions = source.with_suffix(".actions.npy")
            if video.exists():
                gt = np.load(video, mmap_mode="r", allow_pickle=False)
            else:
                with np.load(source, allow_pickle=False) as archive:
                    gt = archive["video"]
            if actions.exists():
                labels = np.load(actions, mmap_mode="r", allow_pickle=False)
            else:
                with np.load(source, allow_pickle=False) as archive:
                    labels = archive["actions"]
            stored_shape = list(gt.shape[1:])
            gt = canvas(args.platform, gt)
            if labels.shape != (len(gt) - 1, task["action_dim"]):
                raise ValueError("Action shape differs from the platform contract")
            pred, chunks = episode_rollout(
                gt, labels, row, args.platform, generate, keep_initial=keep_initial
            )
            tid, eid = str(task["task_id"]), str(row["episode_id"])
            if any(Path(x).name != x or x in {"", ".", ".."} for x in (tid, eid)):
                raise ValueError("Task and episode identifiers must be single path components")
            folder = args.output_dir / tid / args.split / eid
            folder.parent.mkdir(parents=True, exist_ok=True)
            pair = dict(
                task_id=tid,
                episode_id=eid,
                source_id=row["source_id"],
                split=args.split,
                model=args.model,
                platform=args.platform,
                prompt=task["prompt"],
                frames=len(gt),
                stored_shape=stored_shape,
                resolution=list(gt.shape[1:3]),
                checkpoint=str(args.checkpoint),
                fps=task["fps"],
                chunks=chunks,
                raw_npz=str(folder / "raw.npz"),
            )
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                stage = Path(tmp) / "pair"
                stage.mkdir()
                aux = {}
                if args.platform == "ego":
                    segments = row["segments"]
                    bounds = np.array([(s["start"], s["end_exclusive"]) for s in segments])
                    aux = dict(
                        source_frame_indices=np.concatenate(
                            [s["source_indices"] for s in segments]
                        ),
                        timestamps_ns=np.concatenate([s["source_timestamps_ns"] for s in segments]),
                        segment_bounds=bounds,
                        reset_count=len(bounds) - 1,
                    )
                    with np.load(source, allow_pickle=False) as archive:
                        for key in ("transition_valid", "playback_timestamps_ns", "segment_ids"):
                            if key in archive:
                                aux[key] = archive[key]
                    if "transition_valid" not in aux:
                        valid = np.ones(len(gt) - 1, dtype=bool)
                        valid[bounds[1:, 0] - 1] = False
                        aux["transition_valid"] = valid
                np.savez_compressed(stage / "raw.npz", gt=gt, pred=pred, fps=task["fps"], **aux)
                write_json(stage / "pair.json", pair)
                stage.rename(folder)
            pairs.append(pair)
    if not pairs:
        raise ValueError(f"Empty rollout split {args.split}")
    write_json(args.output_dir / f"pairs.{args.split}.json", {"pairs": pairs})
