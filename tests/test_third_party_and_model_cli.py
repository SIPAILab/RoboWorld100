import json
import re
import subprocess
import sys
from importlib.metadata import PathDistribution
from importlib.util import find_spec
from pathlib import Path

import pytest

from roboworld100 import catalog, third_party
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


@pytest.mark.parametrize(
    ("component", "module", "src"),
    [("groot-dreams", "gr00t", False), ("robometer", "robometer", True)],
)
def test_checkout_import_from_environment(tmp_path, monkeypatch, component, module, src):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROBOWORLD100_THIRD_PARTY_ROOT", "checkouts")
    monkeypatch.setattr(sys, "path", [])
    monkeypatch.delitem(sys.modules, module, raising=False)
    checkout = tmp_path / "checkouts" / component
    root = checkout / "src" if src else checkout
    package = root / module
    package.mkdir(parents=True)
    (package / "__init__.py").touch()

    assert third_party.ensure_third_party_import(component, module) == root
    assert Path(find_spec(module).origin) == package / "__init__.py"
    assert third_party.ensure_third_party_import(component, module) is None
    assert sys.path == [str(root)]


def test_checkout_import_priority_and_setup_hint(tmp_path, monkeypatch):
    resource = tmp_path / "release"
    monkeypatch.setattr(third_party, "RESOURCE_ROOT", resource)
    monkeypatch.setattr(sys, "path", [])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMPONENT_REPO", "override")
    monkeypatch.setenv("ROBOWORLD100_THIRD_PARTY_ROOT", "configured")
    roots = [
        tmp_path / "override",
        tmp_path / "configured" / "component",
        resource / "third_party/repos" / "component",
        tmp_path / "roboworld100-upstreams" / "component",
    ]
    for root in roots:
        root.mkdir(parents=True)
        (root / "example_upstream.py").touch()
    for root in roots:
        assert third_party.ensure_third_party_import(
            "component", "example_upstream", env_var="COMPONENT_REPO"
        ) == root
        sys.path.remove(str(root))
        (root / "example_upstream.py").unlink()
    with pytest.raises(ModuleNotFoundError) as error:
        third_party.ensure_third_party_import(
            "component", "example_upstream", env_var="COMPONENT_REPO"
        )
    assert "./scripts/setup_third_party.sh --component component" in str(error.value)
    assert "ROBOWORLD100_THIRD_PARTY_ROOT" in str(error.value)


@pytest.mark.parametrize("layout", ["user", "target"])
def test_installed_resource_root(tmp_path, monkeypatch, layout):
    site = tmp_path / "lib" / "python" / "site-packages"
    metadata = site / "roboworld100-0.1.dist-info"
    metadata.mkdir(parents=True)
    relative_catalog = Path("share/roboworld100/catalog/task_catalog.json")
    (metadata / "RECORD").write_text(f"../../../{relative_catalog},,\n")
    prefix = site if layout == "target" else tmp_path
    installed = prefix / relative_catalog
    installed.parent.mkdir(parents=True)
    installed.touch()
    monkeypatch.setattr(catalog, "__file__", str(site / "roboworld100/catalog.py"))
    monkeypatch.setattr(catalog, "distribution", lambda name: PathDistribution(metadata))
    assert catalog.get_repo_root() == prefix / "share/roboworld100"
