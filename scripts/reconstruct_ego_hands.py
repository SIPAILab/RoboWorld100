#!/usr/bin/env python3
"""Recover both hands from six-camera Ego MCAPs and export action-connected LeRobot episodes."""

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboworld100.data.prepare import cli_paths, load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", default="ego", choices=["ego", "Ego"])
    parser.add_argument("--input-dir", type=Path, help="Directory of captures, or one MCAP")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--input-has-vio", action="store_true", default=None)
    parser.add_argument("--docker-image")
    parser.add_argument("--device")
    parser.add_argument("--visualize", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    _, config = load_config(args.config, args.platform)
    options = dict(config.get("reconstruction", {}))
    for name in ("input_has_vio", "docker_image", "device", "visualize"):
        if getattr(args, name) is not None:
            options[name] = getattr(args, name)
    if args.dry_run:
        report = dict(platform="ego", main_camera=2, max_frame_gap_ms=100, options=options)
        if args.input_dir:
            root = args.input_dir
            files = (
                [root]
                if root.is_file() and root.suffix.lower() == ".mcap"
                else sorted(root.glob("*.mcap"))
            )
            if not files:
                raise FileNotFoundError(f"no MCAP captures in {root}")
            report["captures"] = [p.name for p in files]
        print(json.dumps(report))
        return
    paths = {
        key: config.get(f"reconstruction_{key}", config.get(key))
        for key in ("input_dir", "output_dir")
    }
    root, output = cli_paths(args, paths)
    captures = [root] if root.is_file() else sorted(root.glob("*.mcap"))
    if not captures:
        raise FileNotFoundError(f"no MCAP captures in {root}")
    from roboworld100.data.ego_reconstruction.capture import build_parser, run

    for capture in captures:
        native = build_parser().parse_args([str(capture), str(output)])
        for key, value in options.items():
            if key not in {
                "input_has_vio",
                "docker_image",
                "device",
                "visualize",
                "detector",
                "hggt_checkpoint",
                "mano_model_dir",
            }:
                raise ValueError(f"unknown reconstruction option {key}")
            if isinstance(getattr(native, key), Path):
                value = Path(value).expanduser()
            setattr(native, key, value)
        print(json.dumps(run(native), indent=2))


if __name__ == "__main__":
    main()
