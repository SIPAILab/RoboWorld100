"""Freeze paired crops by length rank before reading training outcomes."""

import hashlib
import random
from dataclasses import dataclass

import numpy as np

from roboworld100.models.base import write_json

ARMS = ("task_centered", "play")
# Preserve the source experiment's crop-seed namespace.
ARM_SALTS = dict(task_centered="policy", play="regular")
TASK_SALTS = dict(wipe_whiteboard="20260828_wipe_whiteboard", pour_balls="20260911_pour_balls")


@dataclass(frozen=True)
class Protocol:
    train_episodes: int = 100
    eval_episodes: int = 20
    long_rollout_episodes: int = 5
    epochs: int = 5
    training_seed: int = 20260920
    crop_seed: int = 20261113
    global_batch: int = 8
    window_transitions: int = 32
    denoising_steps: int = 20
    guidance: float = 1.0
    inference_seed: int = 42


def _by_source(rows, count):
    by_id = {r["source_id"]: r for r in rows}
    if len(rows) != count or len(by_id) != count:
        raise ValueError(f"Expected {count} unique episodes")
    return by_id


def matched_crops(task, arms, protocol=Protocol()):
    """Inputs map each arm to training/evaluation/long_rollout manifest rows."""
    if set(arms) != set(ARMS):
        raise ValueError("Both training arms are required")
    heldout = set()
    for split, count in (
        ("evaluation", protocol.eval_episodes),
        ("long_rollout", protocol.long_rollout_episodes),
    ):
        left, right = [_by_source(arms[a][split], count) for a in ARMS]
        if left.keys() != right.keys() or heldout.intersection(left):
            raise ValueError("Held-out splits must be shared and disjoint")
        for source, first in left.items():
            for key in ("frames", "actions_sha256", "video_sha256"):
                if first.get(key) != right[source].get(key):
                    raise ValueError(f"Different paired {key} for {source}")
        heldout.update(left)
    ranked = {}
    for arm in ARMS:
        rows = _by_source(arms[arm]["training"], protocol.train_episodes)
        if heldout.intersection(rows):
            raise ValueError("Training overlaps held-out trajectories")
        ranked[arm] = sorted(rows.values(), key=lambda r: (r["frames"], r["source_id"]))
    lengths = [min(a["frames"], b["frames"]) for a, b in zip(*ranked.values())]
    width = protocol.window_transitions
    if min(lengths) <= width:
        raise ValueError("Every crop must contain at least one window")
    remainder = sum(n - width for n in lengths) % protocol.global_batch
    for _ in range(remainder):
        i = max(range(len(lengths)), key=lambda k: (lengths[k], k))
        if lengths[i] == width + 1:
            raise ValueError("Cannot retain every episode in full batches")
        lengths[i] -= 1
    crops = {arm: [] for arm in ARMS}
    for arm, rows in ranked.items():
        for index, (row, n) in enumerate(zip(rows, lengths)):
            salt = f"{protocol.crop_seed}:{TASK_SALTS.get(task, task)}:{ARM_SALTS[arm]}:{row['source_id']}"
            seed = int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8], "big")
            start = random.Random(seed).randint(0, row["frames"] - n)
            crops[arm].append(
                dict(
                    pair_index=index,
                    source_id=row["source_id"],
                    source_frames=row["frames"],
                    crop_start=start,
                    frames=n,
                )
            )
    return crops


def materialize(task, manifests, target, protocol=Protocol()):
    """Write independently trainable arm manifests and one pooled training normalizer."""
    from .budget import dense_windows, epoch_batches, verify_exposure

    splits = {a: manifests[a]["splits"] for a in ARMS}
    crops = matched_crops(task, splits, protocol)
    pooled = []
    budgets = {}
    for arm in ARMS:
        windows = dense_windows(crops[arm], protocol.window_transitions)
        budgets[arm] = verify_exposure(windows, epoch_batches(windows, protocol), protocol)
        folder = target / arm
        folder.mkdir(parents=True)
        sources = {row["source_id"]: row for row in splits[arm]["training"]}
        training = []
        for crop in crops[arm]:
            row = sources[crop["source_id"]]
            start, n = crop["crop_start"], crop["frames"]
            filename = f"crop_{crop['pair_index']:03d}.npz"
            with np.load(row["episode_path"], allow_pickle=False) as original:
                frames = original["video"]
                commands = original["actions"]
                if len(frames) != crop["source_frames"] or commands.shape != (len(frames) - 1, 16):
                    raise ValueError("Source arrays disagree with episode metadata")
                video = frames[start : start + n]
                actions = commands[start : start + n - 1].copy()
                if not np.isfinite(actions).all():
                    raise ValueError("Nonfinite training actions")
                timestamps = original["timestamps_ns"][start : start + n]
                if timestamps.shape != (n,) or np.any(timestamps[1:] <= timestamps[:-1]):
                    raise ValueError("Training crop requires one increasing timestamp per frame")
                np.savez(folder / filename, video=video, actions=actions, timestamps_ns=timestamps)
            pooled.append(actions)
            training.append(
                dict(
                    crop,
                    episode_id=row["episode_id"],
                    episode_path=filename,
                    valid_windows32=n - protocol.window_transitions,
                )
            )
        # Both arm manifests reference exactly the same held-out files.
        shared = {s: splits[ARMS[0]][s] for s in ("evaluation", "long_rollout")}
        fields = (
            "task_id",
            "platform",
            "prompt",
            "fps",
            "resolution",
            "action_spec",
            "action_dim",
            "domain_name",
            "viewpoint",
        )
        info = {k: manifests[arm][k] for k in fields if k in manifests[arm]}
        info.update(
            splits=dict(shared, training=training), stats_path="../shared_action_stats.json"
        )
        info["counts"] = {
            split: dict(
                episodes=len(rows),
                frames=sum(r["frames"] for r in rows),
                valid_windows32=sum(
                    max(0, r["frames"] - protocol.window_transitions) for r in rows
                ),
            )
            for split, rows in info["splits"].items()
        }
        write_json(
            folder / "manifest.json",
            dict(
                tasks=[info],
                seed=protocol.training_seed,
                epochs=protocol.epochs,
                chunk_length=protocol.window_transitions,
            ),
        )
    values = np.concatenate(pooled)
    write_json(
        target / "shared_action_stats.json",
        dict(
            mean=values.mean(0).tolist(),
            std=values.std(0).tolist(),
            min=values.min(0).tolist(),
            max=values.max(0).tolist(),
            q01=np.quantile(values, 0.01, axis=0).tolist(),
            q99=np.quantile(values, 0.99, axis=0).tolist(),
            count=len(values),
            action_dim=16,
        ),
    )
    if budgets[ARMS[0]] != budgets[ARMS[1]]:
        raise ValueError("Unequal exposure budgets")
    write_json(target / "selection.json", dict(crops=crops, scheduled_budget=budgets[ARMS[0]]))
