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


def paired_bootstrap(rows, metric="progress_similarity", *, resamples=10000, seed=42):
    """One row per (task, split, source_id, arm). Report Play minus Task-centered."""
    if metric.lower() in {"fid", "fvd", "frame_fid"}:
        raise ValueError("Distributional metrics have no per-episode bootstrap")
    groups = {}
    for row in rows:
        key = row["split"], row["task"], row["source_id"]
        pair = groups.setdefault(key, {})
        if row["arm"] not in ARMS or row["arm"] in pair:
            raise ValueError("Unknown or duplicate arm for paired trajectory")
        pair[row["arm"]] = row
    if not groups or resamples < 1:
        raise ValueError("Empty bootstrap cohort or resample count")
    deltas = {}
    for (split, task, source), pair in sorted(groups.items()):
        if set(pair) != set(ARMS):
            raise ValueError(f"Incomplete pair for {source}")
        left, right = (pair[a] for a in ARMS)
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
    expected = {
        (task, split, arm): count
        for task in tasks
        for arm in ARMS
        for split, count in (
            ("evaluation", protocol.eval_episodes),
            ("long_rollout", protocol.long_rollout_episodes),
        )
    }
    from collections import Counter

    actual = Counter((r["task"], r["split"], r["arm"]) for r in rows)
    if actual != expected:
        raise ValueError(
            "Scores must cover the complete paired evaluation and long-rollout cohorts"
        )
    if any(
        (r["seed"], r["num_steps"], r["guidance"])
        != (protocol.inference_seed, protocol.denoising_steps, protocol.guidance)
        for r in rows
    ):
        raise ValueError("Generation settings differ from the matched protocol")
