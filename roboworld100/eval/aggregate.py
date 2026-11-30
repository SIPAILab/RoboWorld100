"""Paper tables from paired episode scores and pooled task-level distribution metrics."""

from collections import defaultdict
from itertools import combinations
from statistics import mean

from .long_horizon.bootstrap import category_bootstrap, interval, paired_estimates

VIDEO = {"mae", "mse", "psnr", "ssim", "frame_fid", "fvd"}
PROGRESS = {"progress_similarity_score"}
ROBOT = {"position_mm", "rotation_deg", "gripper_train_range"}
EGO = {
    side + "_" + component
    for side in ("left", "right")
    for component in ("wrist_position_mm", "wrist_rotation_deg", "fingertip_mm")
} | {"camera_position_mm", "camera_rotation_deg"}


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def average(rows, keys, category_equal=False):
    result = {}
    for metric in sorted(keys):
        groups = defaultdict(list)
        for row in rows:
            if metric in row["metrics"]:
                groups[row["category"] if category_equal else ""].append(row["metrics"][metric])
        if groups:
            result[metric] = mean(mean(x) for x in groups.values())
    return result


def common_rows(rows, models):
    """Intersect task coverage, then require exact reference records for shared tasks."""
    groups = grouped(rows, ("platform", "task_id"))
    result = []
    for key, task in sorted(groups.items()):
        by_model = grouped(task, ("model",))
        if not all((m,) in by_model for m in models):
            continue
        reference = None
        for model in models:
            records = by_model[model,]
            binding = {
                r["source_id"]: (r["episode_id"], r["gt_frames_sha256"], r["frames"], r["fps"])
                for r in records
            }
            if len(binding) != len(records) or reference is not None and binding != reference:
                raise ValueError(f"Unpaired records for {key}")
            reference = binding
            result.extend(records)
    return result


def stability(rows, models, resamples, seed):
    shared = common_rows([r for r in rows if r["platform"] != "ego"], models)
    selected = [dict(r, metrics=r["stages"]) for r in shared if "stages" in r]

    def summary(group):
        result = {}
        for metric in sorted(VIDEO | PROGRESS | ROBOT):
            cohort = [r for r in group if metric in r["metrics"]]
            if cohort:
                eligible = [r for r in group if metric not in ROBOT or "idm_exclusion" not in r]
                if len(cohort) != len(eligible):
                    result[metric] = dict(
                        status="incomplete stage coverage",
                        scored=len(cohort),
                        eligible=len(eligible),
                    )
                    continue
                if any(r["metrics"][metric]["degradation"] is None for r in cohort):
                    result[metric] = {"status": "undefined degradation for an infinite stage"}
                else:
                    result[metric] = category_bootstrap(
                        cohort, metric, models, resamples=resamples, seed=seed
                    )
        return result

    return {
        "table16": summary(selected),
        "table17": {
            platform: summary([dict(r, category=platform) for r in group])
            for (platform,), group in grouped(selected, ("platform",)).items()
        },
    }


def original_recordings(episodes):
    """Rejoin separately exported Ego reconstruction segments before equal-record means."""
    import hashlib
    import json

    from .video_metrics import psnr

    combined = []
    for key, segments in grouped(
        episodes, ("model", "platform", "task_id", "split", "source_id")
    ).items():
        if len(segments) == 1:
            combined.extend(segments)
            continue
        if key[1] != "ego" or len({r["episode_id"] for r in segments}) != len(segments):
            raise ValueError(
                "Duplicate source recording without distinct Ego reconstruction segments"
            )
        segments = sorted(segments, key=lambda r: r["episode_id"])
        if len({(r["fps"], r["category"]) for r in segments}) != 1:
            raise ValueError("Inconsistent segment metadata for one original recording")
        source = segments[0]
        binding = [(r["episode_id"], r["frames"], r["gt_frames_sha256"]) for r in segments]
        stamp = hashlib.sha256(json.dumps(binding, separators=(",", ":")).encode()).hexdigest()
        metrics = {}
        for field in set.union(*(set(r["metrics"]) for r in segments)) - {"psnr"}:
            valid = [r for r in segments if field in r["metrics"]]
            if field in EGO:
                weights = [len(r["idm_windows"]["starts"]) for r in valid]
            elif field.endswith("_similarity_score"):
                weights = [r["duration_seconds"] for r in valid]
                if not sum(weights):
                    weights = [1] * len(valid)
            else:
                weights = [r["frames"] for r in valid]
            metrics[field] = sum(r["metrics"][field] * w for r, w in zip(valid, weights)) / sum(
                weights
            )
        if "mse" in metrics:
            metrics["psnr"] = psnr(metrics["mse"])
        combined.append(
            dict(
                model=source["model"],
                platform="ego",
                task_id=source["task_id"],
                split=source["split"],
                category=source["category"],
                source_id=source["source_id"],
                episode_id=source["source_id"],
                frames=sum(r["frames"] for r in segments),
                fps=source["fps"],
                gt_frames_sha256=stamp,
                metrics=metrics,
            )
        )
    return combined


def summarize(episodes, pooled=(), models=None, *, resamples=10000, seed=42):
    models = models or sorted({r["model"] for r in episodes})
    episodes = original_recordings([r for r in episodes if r["model"] in models])
    distributions = {
        tuple(r[k] for k in ("model", "platform", "task_id", "split")): r["metrics"] for r in pooled
    }
    output = {}
    for (split,), rows in grouped(episodes, ("split",)).items():
        table = {
            "overall": {},
            "shared_non_ego": {},
            "platform": {},
            "ego": {},
            "paired_progress": [],
        }
        tasks = []
        for key, records in grouped(rows, ("model", "platform", "task_id", "split")).items():
            fields = VIDEO | PROGRESS | (EGO if key[1] == "ego" else ROBOT)
            tasks.append(
                dict(
                    model=key[0],
                    platform=key[1],
                    task_id=key[2],
                    category=records[0]["category"],
                    metrics={**average(records, fields), **distributions.get(key, {})},
                )
            )
        shared = common_rows([r for r in rows if r["platform"] != "ego"], models)
        common = {(r["platform"], r["task_id"]) for r in shared}
        for model in models:
            model_tasks = [r for r in tasks if r["model"] == model]
            if not model_tasks:
                continue
            table["overall"][model] = average(model_tasks, VIDEO | PROGRESS | ROBOT, True)
            table["shared_non_ego"][model] = average(
                [r for r in model_tasks if (r["platform"], r["task_id"]) in common],
                VIDEO | PROGRESS | ROBOT,
                True,
            )
            table["platform"][model] = {
                p: average(group, VIDEO | PROGRESS | ROBOT)
                for (p,), group in grouped(model_tasks, ("platform",)).items()
            }
            ego = [r for r in model_tasks if r["platform"] == "ego"]
            if ego:
                table["ego"][model] = average(ego, EGO)
        table["shared_tasks"] = [list(k) for k in sorted(common)]
        for a, b in combinations(models, 2):
            pairs = common_rows(
                [r for r in rows if "progress_similarity_score" in r["metrics"]], [a, b]
            )
            scopes = [
                (dict(platform=p, task_id=t), rs)
                for (p, t), rs in grouped(pairs, ("platform", "task_id")).items()
            ]
            primary = [r for r in pairs if r["platform"] != "ego"]
            if primary:
                scopes.append((dict(scope="shared_non_ego"), primary))
            for scope, records in scopes:
                point, boot = paired_estimates(
                    records,
                    [a, b],
                    lambda r: [r["metrics"]["progress_similarity_score"]],
                    resamples=resamples,
                    seed=seed,
                )
                by_model = {
                    m: {
                        (r["platform"], r["task_id"], r["source_id"]): r["metrics"][
                            "progress_similarity_score"
                        ]
                        for r in records
                        if r["model"] == m
                    }
                    for m in (a, b)
                }
                deltas = [v - by_model[b][k] for k, v in by_model[a].items()]
                table["paired_progress"].append(
                    dict(
                        first=a,
                        second=b,
                        **scope,
                        difference=float(point[0, 0] - point[1, 0]),
                        ci95=interval(boot[:, 0, 0] - boot[:, 1, 0]),
                        trajectories=len(deltas),
                        first_episode_wins=sum(x > 0 for x in deltas),
                        ties=sum(x == 0 for x in deltas),
                    )
                )
        if split == "long_rollout":
            table.update(stability(rows, models, resamples, seed))
        output[split] = table
    return output
