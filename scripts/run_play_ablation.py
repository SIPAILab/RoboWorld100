#!/usr/bin/env python3
"""Prepare matched Cosmos Edge training manifests or bootstrap paired trajectory scores."""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tempfile import TemporaryDirectory

from roboworld100.applications.play_ablation.evaluate import paired_bootstrap, verify_cohort
from roboworld100.applications.play_ablation.protocol import ARMS, Protocol, materialize
from roboworld100.models.base import RESOURCE_ROOT, manifest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=RESOURCE_ROOT / "configs/applications/play_ablation.yaml"
    )
    parser.add_argument(
        "--data-root", type=Path, help="Directory containing <task>/<arm>/manifest.json"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--scores",
        type=Path,
        help="JSON array of paired episode metric rows (see evaluate.PAIR_FIELDS)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    protocol = Protocol(**config["protocol"])
    tasks = config["tasks"]
    if (
        not tasks
        or len(set(tasks)) != len(tasks)
        or any(not task or Path(task).name != task or task == ".." for task in tasks)
    ):
        parser.error("Expected unique task directory names")
    if protocol.window_transitions != 32:
        parser.error("Cosmos Edge requires 32 transitions per window")
    if args.dry_run:
        print(json.dumps(config))
        return
    if not args.output_dir or not (args.data_root or args.scores):
        parser.error("provide --output-dir and --data-root or --scores")
    output = args.output_dir
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("choose a new or empty output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "ablation"
        stage.mkdir()
        if args.data_root:
            for task in tasks:
                arms = {}
                for arm in ARMS:
                    data = manifest(args.data_root / task / arm, "tianji", {})
                    if len(data["tasks"]) != 1:
                        raise ValueError("Expected one Tianji task per arm manifest")
                    arms[arm] = data["tasks"][0]
                if any(
                    arms[ARMS[0]][k] != arms[ARMS[1]][k]
                    for k in ("task_id", "prompt", "fps", "action_spec", "resolution")
                ):
                    raise ValueError("Arm manifests disagree on task or model inputs")
                materialize(task, arms, stage / task, protocol)
        if args.scores:
            rows = json.loads(args.scores.read_text())
            verify_cohort(rows, tasks, protocol)
            report = paired_bootstrap(
                rows, resamples=config["bootstrap_resamples"], seed=config["bootstrap_seed"]
            )
            write_json(stage / "paired_progress.json", report)
        stage.replace(output)


if __name__ == "__main__":
    main()
