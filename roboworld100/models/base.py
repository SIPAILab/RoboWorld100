"""Model configuration, prepared task manifests and command-line dispatch."""

import argparse
import csv
import importlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import numpy as np
import yaml

from roboworld100.catalog import get_repo_root
from roboworld100.data.adapters import get_adapter
from roboworld100.data.contracts import MODEL_SIZE

ROOT = Path(__file__).resolve().parents[2]
try:
    RESOURCE_ROOT = get_repo_root()
except (PackageNotFoundError, FileNotFoundError):
    RESOURCE_ROOT = Path(sys.prefix) / "share/roboworld100"
GIGA_NAMES = dict(
    aloha="ALOHA",
    tianji="Tianji",
    finger="Finger",
    gripper="Gripper",
    flexiv="Flexiv",
    astribot="Astribot",
    simulation="Simulator",
    umi_single="UMI",
)


class UnsupportedPlatformError(ValueError):
    """The requested model has no benchmark adapter for this platform."""


def canonical(platform):
    try:
        return get_adapter(platform).platform
    except KeyError as exc:
        raise UnsupportedPlatformError(f"Unknown platform {platform}") from exc


@dataclass(frozen=True)
class ModelAdapter:
    name: str
    package: str

    def settings(self, platform, config=None):
        platform = canonical(platform)
        if self.package == "gigaworld" and platform not in GIGA_NAMES:
            raise UnsupportedPlatformError("GigaWorld-1 does not support Ego")
        default = yaml.safe_load(
            (RESOURCE_ROOT / "configs/models" / (self.name + ".yaml")).read_text()
        )
        if config:
            supplied = yaml.safe_load(Path(config).read_text())
            if not isinstance(supplied, dict):
                raise ValueError("model config must be a YAML mapping")
            for key, value in supplied.items():
                if key == "epochs" and self.package in {"cosmos3", "gigaworld"}:
                    if (
                        not isinstance(value, dict)
                        or "default" not in value
                        or any(type(n) is not int or n <= 0 for n in value.values())
                    ):
                        raise ValueError("epochs requires positive integer counts and a default")
                    continue
                if key in default and value != default[key]:
                    raise ValueError(f"{key} disagrees with the benchmark recipe")
                if key not in default and key not in {"assets", "prompts", "episode_metadata"}:
                    raise ValueError(f"Unknown model config field {key}")
            default.update(supplied)
        return default

    def execute(self, operation, args, settings, file, data):
        """Run one preconfigured native worker."""
        paired = operation == "rollout"
        output = args.output_dir
        assets = settings.get("assets", {})
        checkout_root = Path(
            os.environ.get("ROBOWORLD100_THIRD_PARTY_ROOT", ROOT.parent / "roboworld100-upstreams")
        )
        component = {
            "cosmos3": "cosmos-framework",
            "dreamdojo": "dreamdojo",
            "gigaworld": "giga-world-1",
        }[self.package]
        env = {"cosmos3": "COSMOS_REPO", "dreamdojo": "DREAMDOJO_REPO", "gigaworld": "GIGA_REPO"}[
            self.package
        ]
        repo = Path(assets.get("repo", os.getenv(env, checkout_root / component))).resolve()
        sys.path.insert(0, str(repo))
        os.environ[env] = str(repo)
        if self.package == "gigaworld":
            for key, variable in (("model", "GIGA_MODEL"), ("scene", "GIGA_SCENE")):
                if key in assets:
                    os.environ[variable] = str(Path(assets[key]).resolve())
        module = importlib.import_module(f"roboworld100.models.{self.package}.{operation}")
        if self.package == "gigaworld":
            av = [
                "--manifest",
                str(file),
                "--platform",
                GIGA_NAMES[args.platform],
                "--output",
                str(output),
            ]
            if paired:
                av += [
                    "--checkpoint",
                    str(args.checkpoint),
                    "--split",
                    args.split,
                    "--worker",
                    "0",
                    "--workers",
                    "1",
                ]
            else:
                epochs = settings["epochs"]
                av += ["--epochs", str(epochs.get(args.platform, epochs["default"]))]
            module.main(av)
        else:
            module.run(args, settings, file, data)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, sort_keys=True)
        stream.write("\n")
    os.replace(stream.name, path)


def manifest(root, platform, settings):
    """Load native task manifests or translate segmented prepare_data.py exports."""
    from .cosmos3.contracts import PROFILES, canonical_platform

    root = root.resolve()
    file = root if root.is_file() else root / "manifest.json"
    if file.is_file():
        payload = json.loads(file.read_text())
        tasks = [t for t in payload["tasks"] if canonical(t["platform"]) == platform]
        if not tasks:
            raise ValueError(f"No {platform} tasks in {file}")
        for t in tasks:
            for rec in [t, *(r for split in t["splits"].values() for r in split)]:
                for key in (
                    "stats_path",
                    "episode_path",
                    "video_memmap_path",
                    "calibration_path",
                    "source_root",
                ):
                    if rec.get(key):
                        rec[key] = str((file.parent / rec[key]).resolve())
        return dict(payload, tasks=tasks)
    paths = (
        [root / "episodes.json"]
        if (root / "episodes.json").exists()
        else sorted(root.glob("*/episodes.json"))
    )
    with (RESOURCE_ROOT / "catalog/task_catalog.csv").open() as stream:
        prompts = {row["task_id"]: row["description"] for row in csv.DictReader(stream)}
    prompts.update(settings.get("prompts", {}))
    tasks = []
    for path in paths:
        task_id = path.parent.name
        records = json.loads(path.read_text())
        splits = {}
        for rec in records:
            folder = path.parent / rec["path"]
            meta = json.loads((folder / "metadata.json").read_text())
            if canonical(meta["platform"]) != platform:
                continue
            split = {"train": "training", "eval": "evaluation", "long_rollout": "long_rollout"}[
                rec["split"]
            ]
            row = dict(
                meta,
                episode_path=str(folder / "episode.npz"),
                source_id=rec["source_episode_id"],
                episode_id=folder.name,
                stored_shape=meta["video_shape"][1:],
            )
            if "camera_calibration" in row:
                row["calibration"] = row["camera_calibration"]
            row.update(settings.get("episode_metadata", {}).get(task_id, {}).get(folder.name, {}))
            if platform == "ego":
                with np.load(row["episode_path"], allow_pickle=False) as raw:
                    row["segments"] = [
                        dict(
                            start=0,
                            end_exclusive=row["frames"],
                            frames=row["frames"],
                            source_indices=raw["source_frame_indices"].tolist(),
                            source_timestamps_ns=raw["timestamps_ns"].tolist(),
                        )
                    ]
                row["valid_start_indices32"] = list(range(max(0, row["frames"] - 32)))
                row["valid_windows32"] = len(row["valid_start_indices32"])
            splits.setdefault(split, []).append(row)
        if splits:
            spec, dim, domain = PROFILES[canonical_platform(platform)]
            if task_id not in prompts:
                raise ValueError(
                    f"Provide a prompt for prepared task directory {task_id} in the config"
                )
            tasks.append(
                dict(
                    task_id=task_id,
                    prompt=prompts[task_id],
                    platform=platform,
                    resolution=list(MODEL_SIZE[platform]),
                    fps=get_adapter(platform).fps,
                    action_spec=spec,
                    action_dim=dim,
                    domain_name=domain,
                    splits=splits,
                    stats_path=str(path.parent / "normalization_stats.json"),
                )
            )
    if not tasks:
        raise ValueError(f"No prepared tasks under {root}")
    return dict(schema_version=1, epochs=5, chunk_length=32, seed=20260920, tasks=tasks)


def validate_splits(data, *, unique_sources=False):
    if not data["tasks"]:
        raise ValueError("Empty task list")
    seen_tasks = set()
    for task in data["tasks"]:
        name = task["task_id"]
        if name in seen_tasks:
            raise ValueError(f"Duplicate task {name}")
        seen_tasks.add(name)
        validate_task_splits(name, task["splits"], unique_sources=unique_sources)


def validate_task_splits(name, splits, *, unique_sources=False, required=("training",)):
    """Segments can share a source within one split, never across splits."""
    for split in set(required).union(splits):
        if not splits.get(split):
            raise ValueError(f"Empty {split} split for {name}")
    sources = {}
    for split, rows in splits.items():
        episode_ids = set()
        for row in rows:
            if row.get("source_id") in ("", None):
                raise ValueError(f"Missing source identity in {name}/{split}")
            source = str(row["source_id"])
            if source in sources:
                if sources[source] != split:
                    raise ValueError(f"Source overlap between two splits of {name}: {source}")
                if unique_sources:
                    raise ValueError(f"Duplicate source in {name}/{split}")
            sources[source] = split
            episode = row.get("episode_id", source) if unique_sources else row["episode_id"]
            if episode in episode_ids:
                raise ValueError(f"Duplicate episode in {name}/{split}")
            episode_ids.add(episode)


def main(operation):
    from .registry import get_model_adapter, list_models

    parser = argparse.ArgumentParser(description=f"{operation.title()} a RoboWorld100 world model")
    parser.add_argument("--model", choices=list_models(), required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    if operation == "rollout":
        parser.add_argument("--checkpoint", type=Path)
        parser.add_argument(
            "--split", choices=["eval", "evaluation", "long_rollout"], default="evaluation"
        )
    args = parser.parse_args()
    adapter = get_model_adapter(args.model)
    try:
        args.platform = canonical(args.platform)
        settings = adapter.settings(args.platform, args.config)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    operation=operation,
                    model=adapter.name,
                    platform=args.platform,
                    action_dim=get_adapter(args.platform).action_dim,
                    epochs=settings["epochs"].get(args.platform, settings["epochs"]["default"]),
                    fps=get_adapter(args.platform).fps,
                    resolution=MODEL_SIZE[args.platform],
                    config=settings,
                    split=getattr(args, "split", None),
                ),
                sort_keys=True,
            )
        )
        return
    if (
        not args.data_root
        or not args.output_dir
        or (operation == "rollout" and not args.checkpoint)
    ):
        parser.error("Provide --data-root and --output-dir, and --checkpoint for rollout")
    data = manifest(args.data_root, args.platform, settings)
    validate_splits(data)
    if operation == "rollout":
        args.split = "evaluation" if args.split == "eval" else args.split
        if any(args.split not in task["splits"] for task in data["tasks"]):
            parser.error(f"Missing held-out split {args.split}")
    output = args.output_dir.resolve()
    paired = operation == "rollout"
    ranks = 1 if paired else 8
    if "RANK" not in os.environ and (not paired or adapter.package != "gigaworld"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={ranks}",
                *sys.argv,
            ],
            check=True,
        )
        return
    if adapter.package == "gigaworld":
        for task in data["tasks"]:
            task["platform"] = GIGA_NAMES[args.platform]
    file = output / "adapter_manifest.json"
    write_json(file, data)
    args.output_dir = output
    if paired:
        args.checkpoint = args.checkpoint.resolve()
    adapter.execute(operation, args, settings, file, data)
