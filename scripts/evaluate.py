#!/usr/bin/env python3
"""Score lossless paired rollout manifests and write evaluation.json."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roboworld100.eval.idm.contracts import PROFILES
from roboworld100.eval.paired_io import model_name
from roboworld100.eval.runner import configuration, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("video", "idm", "progress", "all"), default="all")
    parser.add_argument("--platform", choices=sorted(PROFILES), help="Restrict to one platform")
    parser.add_argument(
        "--model", action="append", type=model_name, help="Restrict to a model (repeatable)"
    )
    parser.add_argument(
        "--input-dir", type=Path, help="Rollout directory tree or pairs JSON manifest"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--config", type=Path, help="YAML overrides for suite assets and scoring options"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the selected suite and settings"
    )
    args = parser.parse_args()
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    suite=args.suite,
                    models=args.model,
                    platform=args.platform,
                    settings=configuration(args.config),
                ),
                indent=2,
            )
        )
        return
    if not args.input_dir or not args.output_dir:
        parser.error("provide --input-dir and --output-dir")
    evaluate(
        args.input_dir,
        args.output_dir,
        suite=args.suite,
        models=args.model or (),
        platform=args.platform,
        config=args.config,
    )


if __name__ == "__main__":
    main()
