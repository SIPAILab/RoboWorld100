#!/usr/bin/env python3
"""Validate the in-model RL protocol and select a task and simulator arm."""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataclasses import asdict

from roboworld100.applications.in_model_rl.config import ARMS, TASKS, DSRLConfig
from roboworld100.applications.in_model_rl.trainer import PENDING
from roboworld100.models.base import RESOURCE_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=RESOURCE_ROOT / "configs/applications/dsrl_sac.yaml"
    )
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--simulator-arm", choices=ARMS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    values = yaml.safe_load(args.config.read_text())
    if tuple(values["tasks"]) != TASKS or tuple(values["simulator_arms"]) != ARMS:
        parser.error("Expected all three tasks and evaluation arms")
    config = DSRLConfig.from_mapping(values["hyperparameters"])
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    tasks=TASKS,
                    simulator_arms=ARMS,
                    task=args.task,
                    simulator_arm=args.simulator_arm,
                    hyperparameters=asdict(config),
                )
            )
        )
        return
    if not all((args.task, args.simulator_arm, args.output_dir)):
        parser.error("provide --task, --simulator-arm and --output-dir")
    raise NotImplementedError(PENDING)


if __name__ == "__main__":
    main()
