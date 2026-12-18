# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Run Tianji in-model RL training, services and data preparation."""

import argparse
import json
from pathlib import Path

from .config import ARMS, DEFAULT_RECIPE, TASKS
from .trainer import InModelRLTrainer

MODES = ("train", "world-worker", "preflight", "prepare-resets", "calibrate")


def main(argv=None, *, default_mode="train"):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--mode", choices=MODES, default=default_mode)
    mode = selector.parse_known_args(argv)[0].mode
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="inspect inputs without opening assets or writing outputs",
    )
    if mode in ("train", "preflight", "world-worker"):
        parser.add_argument("--config", type=Path, default=DEFAULT_RECIPE)
    if mode == "train":
        parser.add_argument("--task", choices=TASKS)
        parser.add_argument("--simulator-arm", choices=ARMS)
        parser.add_argument("--output-dir", "--run-dir", type=Path)
        parser.add_argument(
            "--resume", action="store_true", help="resume the full snapshot in the run directory"
        )
        parser.add_argument("--algorithm-checkpoint", type=Path)
        parser.add_argument("--load-mode", choices=("warm_start", "evaluate"))
        parser.add_argument("--target-raw", type=int, help="global physical-step stopping point")
        parser.add_argument("--smoke", action="store_true")
    elif mode == "world-worker":
        parser.add_argument(
            "--factory", help="installed module:function that loads the world model"
        )
        parser.add_argument("--rank", type=int)
        parser.add_argument("--run-id", help="training output directory basename")
    elif mode == "preflight":
        parser.add_argument("--imports-only", action="store_true")
    else:
        parser.add_argument("--output-dir", "--output", dest="output", type=Path)
        if mode == "prepare-resets":
            parser.add_argument("--source-dataset", type=Path)
            parser.add_argument("--world-data", type=Path)
            parser.add_argument("--episodes", type=int, default=100)
            parser.add_argument("--offset", type=int, default=25)
        else:
            parser.add_argument("--source", type=Path)
            parser.add_argument("--stats", type=Path)
            parser.add_argument("--train-ids", help="comma-separated training episode IDs")
    args = parser.parse_args(argv)
    required = {
        "train": ("output_dir",),
        "preflight": (),
        "world-worker": ("factory", "rank", "run_id"),
        "prepare-resets": ("source_dataset", "world_data", "output"),
        "calibrate": ("source", "stats", "train_ids", "output"),
    }
    missing = [key for key in required[mode] if getattr(args, key) is None]
    if missing and not args.dry_run:
        parser.error("provide " + ", ".join("--" + key.replace("_", "-") for key in missing))
    try:
        if mode in ("prepare-resets", "calibrate"):
            if mode == "prepare-resets" and (not 1 <= args.episodes <= 100 or args.offset < 0):
                raise ValueError("Expected 1–100 episodes and a nonnegative offset")
            ids = None
            if mode == "calibrate" and args.train_ids is not None:
                ids = [int(i) for i in args.train_ids.split(",")]
                if len(set(ids)) != len(ids) or min(ids) < 0:
                    raise ValueError("Provide unique nonnegative training episode IDs")
            if args.dry_run:
                result = {**vars(args), "required_arguments": missing}
            elif mode == "prepare-resets":
                from .resets import prepare

                result = prepare(
                    args.source_dataset, args.world_data, args.output, args.episodes, args.offset
                )
            else:
                from .calibration import write_calibration

                result = write_calibration(args.source, args.stats, ids, args.output)
        else:
            trainer = InModelRLTrainer(args.config)
            if args.dry_run:
                result = trainer.describe(
                    getattr(args, "task", None), getattr(args, "simulator_arm", None)
                )
                result.update(mode=mode, required_arguments=missing)
            elif mode == "preflight":
                result = trainer.preflight(imports_only=args.imports_only)
            elif mode == "world-worker":
                result = trainer.world_worker(args.factory, args.rank, args.run_id)
            else:
                result = trainer.train(
                    args.task,
                    args.simulator_arm,
                    args.output_dir,
                    resume=args.resume,
                    algorithm_checkpoint=args.algorithm_checkpoint,
                    load_mode=args.load_mode,
                    target_raw=args.target_raw,
                    smoke=args.smoke,
                )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if result is not None:
        print(json.dumps(result, default=str))
