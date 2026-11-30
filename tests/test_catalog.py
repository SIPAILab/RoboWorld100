import csv
import json
from collections import Counter
from dataclasses import asdict, replace

import pytest

import roboworld100.catalog as catalog
from roboworld100 import (
    PlatformSpec,
    TaskEntry,
    filter_tasks,
    get_repo_root,
    load_benchmark_results,
    load_platforms,
    load_task_catalog,
    validate_catalog,
)


def test_task_ids_and_protocol():
    tasks = load_task_catalog()
    assert len(tasks) == 104
    assert [t.task_id for t in tasks] == [f"{i:03d}" for i in range(1, 105)]
    for task in tasks:
        assert isinstance(task, TaskEntry)
        assert task.description.strip()
        assert task.split_protocol == {"train": 100, "eval": 20, "long_rollout": 5}


def test_table_8_category_codes_and_counts():
    expected = [
        ("Basic manipulation", 22), ("Dynamic interaction", 7), ("Articulated objects", 10),
        ("High-precision tasks", 25), ("Deformable objects", 11), ("Tool use", 9),
        ("Memory & occlusion", 4), ("Large workspace", 2), ("Long-horizon tasks", 10),
        ("Physics-driven interaction", 4),
    ]
    assert Counter((t.category_code, t.category) for t in load_task_catalog()) == {
        (f"T{i}", name): count for i, (name, count) in enumerate(expected, 1)
    }


def test_table_9_platform_specs():
    # Dimension, view groups, IDM backend, GigaWorld support.
    expected = {
        "ALOHA": (14, "Fixed global; wrist", "siglip2", True),
        "Tianji": (16, "Fixed global; wrist", "siglip2", True),
        "Simulation": (14, "Fixed global; wrist", "siglip2", True),
        "Flexiv": (16, "Wrist", "siglip2", True),
        "Astribot": (25, "Moving global; wrist", "siglip2", True),
        "Gripper": (20, "Wrist", "groot", True),
        "Finger": (20, "Moving global; wrist", "groot", True),
        "UMI Single": (10, "Wrist", "siglip2", True),
        "Ego": (57, "Moving global", "siglip2", False),
    }
    platforms = load_platforms()
    assert all(isinstance(p, PlatformSpec) and p.name == k for k, p in platforms.items())
    assert {
        k: (p.action_dim, p.camera_views, p.idm_backend, p.gigaworld_supported)
        for k, p in platforms.items()
    } == expected
    assert platforms["Simulation"].aliases == ("ARX (sim.)",)
    assert platforms["Tianji"].command_indices == (*range(7), 28, *range(7, 14), 29)
    assert platforms["Simulation"].idm_sampling_hz == 15
    assert platforms["Finger"].sync_tolerance_ms == 40
    assert platforms["Ego"].max_segment_gap_ms == 100


def test_filter_tasks():
    assert filter_tasks() == load_task_catalog()
    assert len(filter_tasks(environment="sim")) == 4
    assert len(filter_tasks(environment="real")) == 100
    assert len(filter_tasks(platform="Flexiv")) == 11
    assert len(filter_tasks(category="Tool use")) == 9
    result = filter_tasks(category="Dynamic interaction", platform="Tianji", environment="real")
    assert [task.task_id for task in result] == ["001", "003"]
    assert filter_tasks(platform="Tianji", environment="sim") == []
    assert filter_tasks(category="unknown") == []


def test_json_csv_exact_parity():
    root = get_repo_root() / "catalog"
    rows = json.loads((root / "task_catalog.json").read_text(encoding="utf-8"))
    assert rows == [asdict(task) for task in load_task_catalog()]
    with (root / "task_catalog.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(rows[0])
        csv_rows = list(reader)
    for row in csv_rows:
        row["action_dim"] = int(row["action_dim"])
        row["split_protocol"] = json.loads(row["split_protocol"])
    assert csv_rows == rows


def test_benchmark_tables():
    results = load_benchmark_results()
    models = ["Cosmos Nano", "Cosmos Edge", "GigaWorld", "DreamDojo-2B"]
    assert results["metadata"]["models"] == models
    tables = results["tables"]
    assert {key: len(rows) for key, rows in tables.items()} == {
        "overall": 4, "shared": 8, "platform": 36, "ego": 3,
        "stability": 32, "play": 7, "policy": 5, "rl": 4,
    }
    assert [row[0].rstrip("†") for row in tables["overall"]] == models
    assert {(row[0], row[1]) for row in tables["shared"]} == {
        (split, model) for split in ["Evaluation", "Long rollout"] for model in models
    }
    assert tables["overall"][0][1] == "0.0590"


def test_validate_catalog():
    assert validate_catalog()


def test_validation_rejects_mismatched_platform(monkeypatch):
    tasks = load_task_catalog()
    tasks[0] = replace(tasks[0], action_dim=1)
    monkeypatch.setattr(catalog, "load_task_catalog", lambda: tasks)
    with pytest.raises(ValueError, match="Platform mismatch for task 001"):
        validate_catalog()
