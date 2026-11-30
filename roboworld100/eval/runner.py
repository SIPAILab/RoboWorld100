"""Evaluate Phase 2 lossless rollout manifests and summarize fixed-task comparisons."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml

from roboworld100.catalog import get_repo_root

from . import video_metrics as video
from .aggregate import grouped, summarize
from .idm.contracts import PROFILES, independent_gripper
from .idm.evaluate import evaluate_idm, load_idm
from .long_horizon.stages import progress_stages, streaming_pixel_stages, window_stages
from .paired_io import load_manifest, read_pair
from .progress.robometer import Robometer, evaluate_progress


def configuration(path=None):
    root = get_repo_root() / "configs/eval"
    config = {}
    for file in ("video", "idm", "robometer", "long_horizon"):
        config.update(yaml.safe_load((root / (file + ".yaml")).read_text()))

    def merge(target, updates):
        for key, value in updates.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = value

    if path:
        merge(config, yaml.safe_load(Path(path).read_text()))
    return config


def asset(value):
    value = os.path.expandvars(str(value))
    if "${" in value:
        raise ValueError(f"Set the asset location {value}")
    return value


def save_result(path, result):
    def safe(value):
        if isinstance(value, dict):
            return {k: safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe(v) for v in value]
        if isinstance(value, float) and value == math.inf:
            return "Infinity"
        return value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            json.dump(safe(result), f, indent=2, allow_nan=False)
            f.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def stage_episode(gt, pred, row, bounds, windows, curves, with_pixels):
    segments = []
    for i, (lo, hi) in enumerate(bounds):
        count = hi - lo
        metrics = {}
        unavailable = []
        if with_pixels and count >= 3:
            metrics.update(streaming_pixel_stages(gt[lo:hi], pred[lo:hi])["metrics"])
        if curves and count >= 2:
            c = curves[i]
            metrics["progress_similarity_score"] = progress_stages(
                c["times"], c["gt"], c["pred"], (count - 1) / row["fps"]
            )
        if windows:
            a, b = np.asarray(windows["starts"]), np.asarray(windows["ends"])
            valid = (a >= lo) & (b < hi)
            for metric, v in windows["metrics"].items():
                if valid.sum() < 3:
                    unavailable.append(metric)
                    continue
                # The endpoints have already been mapped to native video time.
                try:
                    metrics[metric] = window_stages(
                        a[valid] - lo, b[valid] - lo, np.asarray(v)[valid], count, row["fps"]
                    )
                except ValueError as error:
                    if "Each third" not in str(error):
                        raise
                    unavailable.append(metric)
        segments.append(dict(bounds=[lo, hi], metrics=metrics, unavailable_idm=unavailable))
    return segments


def evaluate(
    input_dir,
    output_dir,
    *,
    suite="all",
    models=(),
    platform=None,
    config=None,
    long_only=False,
    resamples=None,
    seed=None,
):
    settings = configuration(config)
    long = settings["long_horizon"]
    resamples = long["bootstrap_resamples"] if resamples is None else resamples
    seed = long["seed"] if seed is None else seed
    rows = load_manifest(input_dir, models, platform)
    if long_only:
        rows = [r for r in rows if r["split"] == "long_rollout"]
        if not rows:
            raise ValueError("No long_rollout inputs")
    if suite not in ("video", "idm", "progress", "all"):
        raise ValueError("Unknown evaluation suite")
    references = {}
    # Complete cohort verification before loading GPU evaluators.
    for row in rows:
        row.update(read_pair(row, references)[3])
    episodes = []
    pooled = []
    scorer = None
    with_pixels = suite in ("video", "all")
    for (name,), platform_rows in sorted(grouped(rows, ("platform",)).items()):
        idm = None
        for group in grouped(platform_rows, ("model", "task_id", "split")).values():
            for row in group:
                gt, pred, bounds, hashes = read_pair(row)
                record = {
                    k: row[k]
                    for k in (
                        "platform",
                        "model",
                        "task_id",
                        "category",
                        "split",
                        "episode_id",
                        "source_id",
                        "frames",
                        "fps",
                    )
                }
                record.update(hashes)
                record["duration_seconds"] = sum(hi - lo - 1 for lo, hi in bounds) / row["fps"]
                metrics = {}
                curves = windows = None
                if with_pixels:
                    metrics.update(
                        video.compute_pixel_metrics(gt, pred), ssim=video.compute_ssim(gt, pred)
                    )
                if suite in ("idm", "all"):
                    opts = settings["idm"]
                    if (
                        name == "gripper"
                        and opts["independent_gripper"]
                        and not independent_gripper(row["source_id"])
                    ):
                        record["idm_exclusion"] = "original capture used for frozen IDM selection"
                    elif name == "ego" and all(
                        hi - lo <= PROFILES["ego"]["gap"] for lo, hi in bounds
                    ):
                        record["idm_exclusion"] = (
                            "no complete endpoint window within reconstruction segments"
                        )
                    else:
                        if idm is None:
                            spec = {k: asset(v) for k, v in opts["platforms"][name].items()}
                            if name not in ("finger", "gripper"):
                                spec["encoder"] = asset(opts["encoder"])
                            idm = load_idm(name, spec)
                        idm_metrics, windows = evaluate_idm(gt, pred, row, bounds, idm)
                        metrics.update(idm_metrics)
                        record["idm_windows"] = windows
                if suite in ("all", "progress"):
                    if scorer is None:
                        scorer = Robometer(asset(settings["robometer"]["checkpoint"]))
                    progress, curves = evaluate_progress(gt, pred, row, bounds, scorer)
                    metrics.update(progress)
                    record["curves"] = curves
                if row["split"] == "long_rollout":
                    parts = stage_episode(gt, pred, row, bounds, windows, curves, with_pixels)
                    record["segment_stages"] = parts
                    if (
                        len(parts) == 1
                        and row.get("segment_reset_count", row.get("reset_count", 0)) == 0
                        and name != "ego"
                    ):
                        record["stages"] = parts[0]["metrics"]
                episodes.append(dict(record, metrics=metrics))
                del gt, pred
            if with_pixels and not long_only:
                opts = settings["video"]

                def inputs():
                    for pair in group:
                        a, b, segments, _ = read_pair(pair)
                        yield a, b, segments

                scores = {}
                for metric, fn in (
                    ("frame_fid", video.compute_frame_fid),
                    ("fvd", video.compute_fvd_r3d18),
                ):
                    if opts[metric]:
                        weights = opts.get(metric + "_weights")
                        scores[metric] = fn(
                            inputs(),
                            device=opts["device"],
                            weights=asset(weights) if weights else None,
                        )
                pooled.append(
                    dict(
                        **{k: group[0][k] for k in ("platform", "model", "task_id", "split")},
                        metrics=scores,
                    )
                )
        del idm
    result = dict(
        episodes=episodes,
        task_distributions=pooled,
        tables=summarize(episodes, pooled, models, resamples=resamples, seed=seed),
        bootstrap_resamples=resamples,
        seed=seed,
    )
    save_result(
        Path(output_dir) / ("long_horizon.json" if long_only else "evaluation.json"), result
    )
    return result
