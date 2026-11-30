#!/usr/bin/env python3
"""Train a platform IDM from training-capture manifests."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roboworld100.eval.idm.contracts import PROFILES
from roboworld100.eval.idm.evaluate import backend_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=sorted(PROFILES), required=True)
    parser.add_argument("--backend", choices=("siglip2", "groot"))
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Training features and endpoint labels for SigLIP2, or RGB/action sidecars and train/val manifests for GR00T",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int, help="Override the platform training step budget")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    backend = backend_for(args.platform)
    if args.backend and args.backend != backend:
        parser.error(f"{args.platform} requires the {backend} backend")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.dry_run:
        print(
            json.dumps(
                dict(platform=args.platform, backend=backend, profile=PROFILES[args.platform])
            )
        )
        return
    if not args.data_root or not args.output_dir:
        parser.error("provide --data-root and --output-dir")
    if backend == "groot":
        from roboworld100.eval.idm.groot.train import train
    else:
        from roboworld100.eval.idm.siglip2.train import train
    kwargs = dict(seed=args.seed)
    if args.steps:
        kwargs["steps"] = args.steps
    train(args.platform, args.data_root, args.output_dir, **kwargs)


if __name__ == "__main__":
    main()
