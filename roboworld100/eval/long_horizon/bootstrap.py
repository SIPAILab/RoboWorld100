"""Percentile intervals over paired original records within a fixed task set."""

from collections import defaultdict
from itertools import combinations

import numpy as np


def paired_estimates(rows, models, values, *, resamples=10000, seed=42):
    """Accumulate equal-category/task means. One draw indexes every model and column."""
    if not models or len(set(models)) != len(models) or resamples < 1:
        raise ValueError("Expected unique models and positive resample count")
    groups = defaultdict(lambda: defaultdict(dict))
    categories = {}
    for row in rows:
        if row["model"] not in models:
            continue
        task = (row["task_id"], row.get("platform", ""))
        group = groups[task][row["model"]]
        source = row["source_id"]
        if source in group or categories.setdefault(task, row["category"]) != row["category"]:
            raise ValueError("Duplicate trajectory or inconsistent task category")
        group[source] = (row.get("episode_id", source), values(row))
    if not groups:
        raise ValueError("Empty bootstrap cohort")
    rng = np.random.default_rng(seed)
    point = boot = None
    for task, by_model in sorted(groups.items()):
        ids = sorted(by_model[models[0]], key=lambda s: by_model[models[0]][s][0])
        if not ids or any(set(by_model[m]) != set(ids) for m in models):
            raise ValueError("Bootstrap requires identical source identities within each task")
        data = np.asarray([[by_model[m][s][1] for m in models] for s in ids], dtype=np.float64)
        if data.ndim != 3 or not np.isfinite(data).all():
            raise ValueError("Expected finite trajectory metric vectors")
        weight = 1 / (
            len(set(categories.values())) * list(categories.values()).count(categories[task])
        )
        if point is None:
            point = np.zeros(data.shape[1:])
            boot = np.zeros((resamples, *point.shape))
        point += weight * data.mean(axis=0)
        # Bound temporary allocations while preserving default_rng's draw order.
        for start in range(0, resamples, 256):
            n = min(256, resamples - start)
            draw = rng.integers(len(ids), size=(n, len(ids)))
            boot[start : start + n] += weight * data[draw].mean(axis=1)
    return point, boot


def interval(replicates):
    return np.quantile(replicates, [0.025, 0.975], axis=0).T.tolist()


def category_bootstrap(rows, metric, models, *, resamples=10000, seed=42):
    def values(row):
        x = row["metrics"][metric]
        return [*x["stages"], x["degradation"]]

    point, boot = paired_estimates(rows, models, values, resamples=resamples, seed=seed)
    result = {
        m: dict(
            stages=point[i, :3].tolist(), degradation=float(point[i, 3]), ci95=interval(boot[:, i])
        )
        for i, m in enumerate(models)
    }
    paired = {}
    for a, b in combinations(range(len(models)), 2):
        paired[models[a] + "_minus_" + models[b]] = dict(
            degradation=float(point[a, 3] - point[b, 3]),
            ci95=interval(boot[:, a, 3] - boot[:, b, 3]),
        )
    return dict(
        models=result,
        paired_differences=paired,
        resamples=resamples,
        seed=seed,
        episodes_per_model=sum(r["model"] == models[0] for r in rows),
    )
