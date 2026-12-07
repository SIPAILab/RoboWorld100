"""Read the public catalog from a checkout or an installed distribution."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass(frozen=True)
class TaskEntry:
    task_id: str
    description: str
    category: str
    category_code: str
    platform: str
    environment: Literal["real", "sim"]
    action_dim: int
    camera_views: str
    split_protocol: dict[str, int]


@dataclass(frozen=True)
class PlatformSpec:
    name: str
    action_dim: int
    camera_views: str
    action: str
    idm_backend: Literal["siglip2", "groot"]
    gigaworld_supported: bool
    display_name: str | None = None
    aliases: tuple[str, ...] = ()
    mosaic: str | None = None
    layout: str | None = None
    rate_hz: int | None = None
    idm_sampling_hz: int | None = None
    command_indices: tuple[int, ...] = ()
    sync_tolerance_ms: int | None = None
    max_segment_gap_ms: int | None = None


# Table 8 in category-code order.
_CATEGORY_COUNTS = {
    "Basic manipulation": 22,
    "Dynamic interaction": 7,
    "Articulated objects": 10,
    "High-precision tasks": 25,
    "Deformable objects": 11,
    "Tool use": 9,
    "Memory & occlusion": 4,
    "Large workspace": 2,
    "Long-horizon tasks": 10,
    "Physics-driven interaction": 4,
}

_PLATFORM_DIMS = {
    "ALOHA": 14, "Tianji": 16, "Simulation": 14, "Flexiv": 16, "Astribot": 25,
    "Gripper": 20, "Finger": 20, "UMI Single": 10, "Ego": 57,
}


def get_repo_root() -> Path:
    """Return the checkout root or the installed share directory containing catalog/."""
    root = Path(__file__).resolve().parents[1]
    if (root / "pyproject.toml").is_file() and (root / "catalog/task_catalog.json").is_file():
        return root

    dist = distribution("roboworld100")
    # pip --target moves share/ next to the package after writing RECORD.
    target_share = Path(dist.locate_file("share/roboworld100")).resolve()
    if (target_share / "catalog/task_catalog.json").is_file():
        return target_share
    for record in dist.files or ():
        if record.parts[-4:] == ("share", "roboworld100", "catalog", "task_catalog.json"):
            catalog = Path(dist.locate_file(record)).resolve()
            if catalog.is_file():
                return catalog.parents[1]
    raise FileNotFoundError("Cannot locate the RoboWorld100 catalog in the installation")


def load_task_catalog() -> list[TaskEntry]:
    """Return task–platform entries in canonical task ID order."""
    source = get_repo_root() / "catalog/task_catalog.json"
    return [TaskEntry(**entry) for entry in json.loads(source.read_text(encoding="utf-8"))]


def load_platforms() -> dict[str, PlatformSpec]:
    """Index platform specifications by canonical platform name."""
    source = get_repo_root() / "catalog/platforms.yaml"
    platforms = {}
    for name, fields in yaml.safe_load(source.read_text(encoding="utf-8")).items():
        for key in ("aliases", "command_indices"):
            if key in fields:
                fields[key] = tuple(fields[key])
        platforms[name] = PlatformSpec(name=name, **fields)
    return platforms


def load_benchmark_results() -> dict[str, Any]:
    """Return metadata and all eight project-page tables with their published precision."""
    source = get_repo_root() / "catalog/benchmark_results.json"
    return json.loads(source.read_text(encoding="utf-8"))


def filter_tasks(
    category: str | None = None,
    platform: str | None = None,
    environment: str | None = None,
) -> list[TaskEntry]:
    """Apply exact, conjunctive filters using catalog names and real/sim labels."""
    return [
        task for task in load_task_catalog()
        if (category is None or task.category == category)
        and (platform is None or task.platform == platform)
        and (environment is None or task.environment == environment)
    ]


def validate_catalog() -> bool:
    """Return True for a consistent catalog. Raise ValueError on an invariant violation."""
    tasks = load_task_catalog()
    platforms = load_platforms()
    if [task.task_id for task in tasks] != [f"{i:03d}" for i in range(1, 105)]:
        raise ValueError("Expected task IDs 001 through 104 in order")
    if Counter(task.category for task in tasks) != _CATEGORY_COUNTS:
        raise ValueError("Category counts differ from Table 8")
    if {key: spec.action_dim for key, spec in platforms.items()} != _PLATFORM_DIMS:
        raise ValueError("Platform dimensions differ from Table 9")
    if {task.platform for task in tasks} != set(platforms):
        raise ValueError("Task catalog and platform specifications cover different platforms")

    codes = {name: f"T{i}" for i, name in enumerate(_CATEGORY_COUNTS, 1)}
    for task in tasks:
        spec = platforms[task.platform]
        if not task.description.strip() or task.category_code != codes[task.category]:
            raise ValueError(f"Invalid description or category code for task {task.task_id}")
        if (task.action_dim, task.camera_views) != (spec.action_dim, spec.camera_views):
            raise ValueError(f"Platform mismatch for task {task.task_id}")
        if task.environment != ("sim" if task.platform == "Simulation" else "real"):
            raise ValueError(f"Invalid environment for task {task.task_id}")
        if task.split_protocol != {"train": 100, "eval": 20, "long_rollout": 5}:
            raise ValueError(f"Invalid split protocol for task {task.task_id}")
    return True
