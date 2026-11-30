#!/usr/bin/env python3
"""Score long rollout thirds, or reaggregate completed evaluation.json files."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roboworld100.eval.aggregate import stability
from roboworld100.eval.paired_io import model_name
from roboworld100.eval.runner import configuration, evaluate, save_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, help="Raw rollout tree or completed evaluation results"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--models", type=model_name, nargs="+")
    parser.add_argument("--bootstrap-resamples", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = configuration(args.config)["long_horizon"]
    resamples = (
        config["bootstrap_resamples"]
        if args.bootstrap_resamples is None
        else args.bootstrap_resamples
    )
    seed = config["seed"] if args.seed is None else args.seed
    if resamples < 1:
        parser.error("--bootstrap-resamples must be positive")
    if args.dry_run:
        print(json.dumps(dict(models=args.models, bootstrap_resamples=resamples, seed=seed)))
        return
    if not args.input_dir or not args.output_dir:
        parser.error("provide --input-dir and --output-dir")
    root = args.input_dir
    files = (
        [root]
        if root.is_file() and root.name == "evaluation.json"
        else sorted(root.rglob("evaluation.json"))
    )
    if files:
        rows = [
            r
            for f in files
            for r in json.loads(f.read_text())["episodes"]
            if r["split"] == "long_rollout" and (not args.models or r["model"] in args.models)
        ]
        models = args.models or sorted({r["model"] for r in rows})
        if (
            not rows
            or set(models) != {r["model"] for r in rows}
            or not any("stages" in r for r in rows)
        ):
            parser.error("missing long-rollout stage records for requested cohort")
        save_result(
            args.output_dir / "long_horizon.json",
            dict(
                tables=stability(rows, models, resamples, seed),
                bootstrap_resamples=resamples,
                seed=seed,
            ),
        )
    else:
        evaluate(
            root,
            args.output_dir,
            models=args.models or (),
            config=args.config,
            long_only=True,
            resamples=resamples,
            seed=seed,
        )


if __name__ == "__main__":
    main()
