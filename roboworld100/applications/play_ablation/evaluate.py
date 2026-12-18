"""Bootstrap paired episode metrics separately for each held-out split."""

import numpy as np

from .protocol import ARMS, TASK_SALTS, Protocol

PAIR_FIELDS = (
    "gt_frames_sha256",
    "actions_sha256",
    "frames",
    "fps",
    "prompt",
    "seed",
    "chunk_seed_policy",
    "num_steps",
    "guidance",
)


def _pairs(rows):
    groups = {}
    for row in rows:
        key = row["split"], row["task"], row["source_id"]
        pair = groups.setdefault(key, {})
        if row["arm"] not in ARMS or row["arm"] in pair:
            raise ValueError("Unknown or duplicate arm for paired trajectory")
        pair[row["arm"]] = row
    if not groups:
        raise ValueError("Empty paired cohort")
    for key, pair in sorted(groups.items()):
        if len(pair) != len(ARMS):
            raise ValueError(f"Incomplete pair for {key[-1]}")
        yield key, pair[ARMS[0]], pair[ARMS[1]]


def paired_bootstrap(rows, metric="progress_similarity", *, resamples=10000, seed=42):
    """One row per (task, split, source_id, arm). Report Play minus Task-centered."""
    if metric.lower() in {"fid", "fvd", "frame_fid"}:
        raise ValueError("Distributional metrics have no per-episode bootstrap")
    if resamples < 1:
        raise ValueError("Expected positive bootstrap resample count")
    deltas = {}
    for (split, task, source), left, right in _pairs(rows):
        if any(left[k] != right[k] for k in PAIR_FIELDS):
            raise ValueError(f"Paired inputs differ for {source}")
        delta = right[metric] - left[metric]
        if not np.isfinite(delta):
            raise ValueError("Nonfinite trajectory metric")
        deltas.setdefault(split, {}).setdefault(task, []).append(
            (left.get("episode_id", source), delta)
        )

    def summary(point, draws):
        return dict(
            play_minus_task_centered=float(point), ci95=np.quantile(draws, [0.025, 0.975]).tolist()
        )

    report = {}
    for split, tasks in deltas.items():
        rng = np.random.default_rng(seed)
        estimates, replicates = [], []
        result = {}
        for task in sorted(tasks, key=lambda t: TASK_SALTS.get(t, t)):
            d = np.array([v for _, v in sorted(tasks[task])])
            draws = d[rng.integers(len(d), size=(resamples, len(d)))].mean(axis=1)
            estimates.append(d.mean())
            replicates.append(draws)
            result[task] = summary(d.mean(), draws)
        result["equal_task_mean"] = summary(np.mean(estimates), np.mean(replicates, axis=0))
        report[split] = result
    return report


def verify_cohort(rows, tasks, protocol=Protocol()):
    settings = protocol.inference_seed, protocol.denoising_steps, protocol.guidance
    expected = {(task, split) for task in tasks for split in ("evaluation", "long_rollout")}
    cohorts, seen = set(), set()
    for (split, task, source), left, right in _pairs(rows):
        if (task, source) in seen:
            raise ValueError("Held-out splits overlap")
        seen.add((task, source))
        cohorts.add((task, split))
        if any((r["seed"], r["num_steps"], r["guidance"]) != settings for r in (left, right)):
            raise ValueError("Generation settings differ from the matched protocol")
    if cohorts != expected:
        raise ValueError("Expected paired evaluation and long-rollout scores for every task")
