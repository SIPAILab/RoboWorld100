#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec "${PYTHON:-python3}" - "$root" "$@" <<'PYTHON'
"""Fetch pinned external sources and apply the release patches."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(sys.argv.pop(1))
components = json.loads((root / "third_party/manifest.json").read_text())["components"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--component", choices=["all", *(c["name"] for c in components)], default="all")
parser.add_argument("--dest", type=Path, default=Path(os.environ.get(
    "ROBOWORLD100_THIRD_PARTY_ROOT", root.parent / "roboworld100-upstreams")))
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
for c in components:
    if args.component not in ("all", c["name"]):
        continue
    target = args.dest.resolve() / c["name"]
    print(f"{c['name']} {c['revision']} -> {target}", flush=True)
    if args.dry_run:
        continue
    if target.exists():
        parser.error(f"checkout destination already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "repo"
        subprocess.run(["git", "clone", "--no-checkout", c["url"], stage], check=True)
        subprocess.run(["git", "checkout", "--detach", c["revision"]], cwd=stage, check=True)
        for rel in c["patches"]:
            patch = root / rel
            if patch.suffix == ".py":
                subprocess.run([sys.executable, patch, stage], check=True)
            else:
                prefix = ["--directory=cosmos_framework/data"] if patch.name == "vfm.patch" else []
                cmd = ["git", "apply", *prefix]
                subprocess.run([*cmd, "--check", patch], cwd=stage, check=True)
                subprocess.run([*cmd, patch], cwd=stage, check=True)
        stage.rename(target)
PYTHON
