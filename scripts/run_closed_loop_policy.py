#!/usr/bin/env python3
"""Generate closed-loop pi0.5 trials, or summarize manually reviewed completion labels."""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roboworld100.applications.policy_eval.metrics import summarize_labels
from roboworld100.applications.policy_eval.runner import run, run_pair
from roboworld100.models.base import RESOURCE_ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=RESOURCE_ROOT / "configs/applications/closed_loop_pi05.yaml"
    )
    parser.add_argument("--task")
    parser.add_argument("--world-model-ckpt", type=Path)
    parser.add_argument(
        "--play-world-model-ckpt",
        type=Path,
        help="Run a paired comparison with --world-model-ckpt as Task-centered",
    )
    parser.add_argument("--play-world-stats", type=Path, help="Play checkpoint's action normalizer")
    parser.add_argument("--policy-ckpt", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--labels",
        type=Path,
        help="JSON list of task, criterion, environment, trial_id, completed records",
    )
    parser.add_argument("--ci", choices=["wilson", "clopper-pearson"], default="wilson")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    settings = dict(
        seed=42, total_steps=300, fps=10, execute_steps=25, denoising_steps=20, guidance=1.0
    )
    if any(config[k] != v for k, v in settings.items()):
        parser.error("Generation settings differ from the fixed-policy protocol")
    if args.task and args.task not in config["tasks"] and not args.labels:
        parser.error("task is missing its policy and world-model prompts")
    if bool(args.play_world_model_ckpt) != bool(args.play_world_stats):
        parser.error("provide the Play checkpoint and its action normalizer together")
    if args.dry_run:
        print(json.dumps(dict(**settings, tasks=config["tasks"], task=args.task)))
        return
    if not args.output_dir:
        parser.error("provide --output-dir")
    if args.labels:
        rows = json.loads(args.labels.read_text())
        if args.task:
            rows = [row for row in rows if row["task"] == args.task]
        write_json(args.output_dir / "success_rates.json", summarize_labels(rows, args.ci))
        return
    if not all(
        (
            args.task,
            args.world_model_ckpt,
            args.policy_ckpt,
            config["cohort"],
            config["world_stats"],
        )
    ):
        parser.error("provide task, both checkpoints, and configure cohort and world_stats")

    def resolve(value):
        return str((args.config.parent / value).resolve()) if value else None

    plan = dict(
        settings,
        task=args.task,
        **config["tasks"][args.task],
        policy_checkpoint=str(args.policy_ckpt.resolve()),
        world_checkpoint=str(args.world_model_ckpt.resolve()),
        cosmos_assets={k: resolve(v) for k, v in config["cosmos_assets"].items()},
        policy_device=config["policy_device"],
    )
    for key in ("cohort", "world_stats", "policy_python", "policy_tokenizer"):
        plan[key] = resolve(config.get(key))
    if args.play_world_model_ckpt:
        run_pair(
            plan,
            str(args.play_world_model_ckpt.resolve()),
            str(args.play_world_stats.resolve()),
            args.output_dir,
        )
    else:
        run(plan, args.output_dir)


if __name__ == "__main__":
    main()
