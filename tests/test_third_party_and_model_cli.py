import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from roboworld100.models import get_model_adapter, list_models

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("cosmos3_nano", "cosmos3_edge", "dreamdojo_2b", "gigaworld_1")


def test_pinned_components_and_setup(model_tmpdir):
    m = json.loads((ROOT / "third_party/manifest.json").read_text())
    assert m["schema_version"] == 1
    components = m["components"]
    assert {c["name"] for c in components} == {
        "cosmos-framework",
        "dreamdojo",
        "giga-world-1",
        "robometer",
        "groot-dreams",
        "hggt",
    }
    for c in components:
        assert c["license"] and c["evidence"] and c["url"].startswith("https://github.com/")
        assert (
            re.fullmatch(r"[0-9a-f]{40}", c["revision"])
            or c["revision"] == "unverified-upstream-snapshot"
        )
        for patch in c["patches"]:
            assert (ROOT / patch).is_file()
    for component, expected in [("all", 6), ("dreamdojo", 1)]:
        result = subprocess.run(
            [
                ROOT / "scripts/setup_third_party.sh",
                "--component",
                component,
                "--dest",
                model_tmpdir / "external",
                "--dry-run",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert len(result.stdout.strip().splitlines()) == expected
        assert not (model_tmpdir / "external").exists()


@pytest.mark.parametrize("model", MODELS)
def test_model_commands_plan_without_assets(model, model_tmpdir):
    assert list_models() == MODELS
    for operation in ("train", "rollout"):
        path = ROOT / "scripts" / (operation + "_world_model.py")
        command = [
            sys.executable,
            str(path),
            "--model",
            model,
            "--platform",
            "finger",
            "--config",
            str(ROOT / "configs/models" / (model + ".yaml")),
            "--dry-run",
            "--output-dir",
            str(model_tmpdir / "out"),
        ]
        if operation == "rollout":
            command += ["--split", "long_rollout", "--checkpoint", "example"]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        plan = json.loads(result.stdout)
        assert plan["operation"] == operation and plan["config"]["model"] == model
        assert not (model_tmpdir / "out").exists()


def test_giga_rejects_ego_in_both_commands():
    for op in ("rollout", "train"):
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / (op + "_world_model.py")),
            "--model",
            "gigaworld_1",
            "--platform",
            "ego",
            "--dry-run",
        ]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        assert proc.returncode != 0 and "does not support Ego" in proc.stderr
    for name in MODELS[:3]:
        assert get_model_adapter(name).settings("ego")["model"] == name
