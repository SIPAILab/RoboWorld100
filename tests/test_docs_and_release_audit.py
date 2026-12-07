"""Audit the public documentation and source tree from a release checkout."""

import json
import os
import py_compile
import re
import shlex
import subprocess
import sys
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import pytest
import yaml
from markdown_it import MarkdownIt

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10, provided by pytest.
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
GUIDES = (
    "dataset_and_schema.md",
    "models_and_training.md",
    "evaluation_protocol.md",
    "policy_and_rl.md",
    "checkpoints_and_data.md",
)
DOCUMENTS = [README, *sorted((ROOT / "docs").glob("*.md"))]
MARKDOWN = MarkdownIt("commonmark").enable("table")
SCRIPT = re.compile(r"\bscripts/(?:[\w.-]+/)*[\w.-]+\.(?:py|sh)\b")


def test_required_documents():
    for path in [README, *(ROOT / "docs" / name for name in GUIDES)]:
        assert path.is_file() and path.read_text(encoding="utf-8").strip(), path


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda path: path.name)
def test_local_markdown_links(document):
    for token in MARKDOWN.parse(document.read_text(encoding="utf-8")):
        for child in token.children or ():
            if child.type not in {"link_open", "image"}:
                continue
            href = child.attrGet("href" if child.type == "link_open" else "src")
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            target = (document.parent / unquote(url.path)).resolve() if url.path else document
            assert target.is_relative_to(ROOT) and target.exists(), f"{document.name}: {href}"


def run_cli(args):
    env = dict(os.environ, PYTHON=sys.executable)
    result = subprocess.run(
        args, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, f"{shlex.join(args)}\n{result.stdout}\n{result.stderr}"
    return result.stdout


def test_documented_script_help():
    paths = {
        name
        for document in DOCUMENTS
        for name in SCRIPT.findall(document.read_text(encoding="utf-8"))
    }
    assert paths
    for name in sorted(paths):
        assert (ROOT / name).is_file(), name
        cmd = [sys.executable, name] if name.endswith(".py") else [f"./{name}"]
        assert "--help" in run_cli([*cmd, "--help"]), name


def test_quickstart_dry_runs():
    commands = []
    for document in DOCUMENTS:
        for block in MARKDOWN.parse(document.read_text(encoding="utf-8")):
            if block.type != "fence" or block.info.strip() not in {"sh", "bash"}:
                continue
            for line in block.content.replace("\\\n", " ").splitlines():
                if "--dry-run" in line and SCRIPT.search(line):
                    commands.append(tuple(shlex.split(line)))
    assert commands
    roots = dict(
        line.split("=", 1) for line in (ROOT / ".env.example").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    )
    for command in sorted(set(commands)):
        args = [Template(arg).substitute(roots) for arg in command]
        assert "--dry-run" in args
        if args[0] == "python":
            assert SCRIPT.fullmatch(args[1]) and args[1].endswith(".py")
            args[0] = sys.executable
        else:
            assert args[0] == "./scripts/setup_third_party.sh"
        run_cli(args)


def test_overall_prediction_table():
    tokens = MARKDOWN.parse(README.read_text(encoding="utf-8"))
    heading = next(
        i for i, tok in enumerate(tokens)
        if tok.type == "inline" and tok.content == "Overall World-Model Prediction"
        and i > 0 and tokens[i - 1].type == "heading_open"
    )
    section = []
    for token in tokens[heading + 1 :]:
        if token.type == "heading_open":
            break
        section.append(token)
    assert sum(t.type == "table_open" for t in section) == 1
    rows = []
    for i, token in enumerate(section):
        if token.type == "tr_open":
            rows.append([])
        elif token.type in {"th_open", "td_open"}:
            rows[-1].append(section[i + 1].content)
    assert rows[0] == [
        "Model", "MAE ↓", "MSE ↓", "PSNR (dB) ↑", "SSIM ↑", "Frame FID ↓",
        "FVD (R3D-18) ↓", "Position (mm) ↓", "Rotation (°) ↓", "Gripper (norm.) ↓",
        "Progress (0–100) ↑",
    ]
    results = json.loads((ROOT / "catalog/benchmark_results.json").read_text())
    assert rows[1:] == results["tables"]["overall"]


def test_release_python_compiles():
    with TemporaryDirectory() as build:
        for name in ("roboworld100", "scripts", "tests", "third_party"):
            files = sorted((ROOT / name).rglob("*.py"))
            assert files, name
            for source in files:
                dest = Path(build) / source.relative_to(ROOT).with_suffix(".pyc")
                py_compile.compile(str(source), cfile=str(dest), doraise=True)


def test_release_metadata():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert project["version"] == citation["version"] == "0.1.0"
    assert project["description"] == (
        "RoboWorld100: Learning and evaluating action-conditioned robot world models "
        "from diverse human play"
    )


def test_wheel_resource_destinations():
    with (ROOT / "pyproject.toml").open("rb") as stream:
        data_files = tomllib.load(stream)["tool"]["setuptools"]["data-files"]
    installed = {
        (source, Path(destination) / source.name)
        for destination, patterns in data_files.items()
        for pattern in patterns
        for source in ROOT.glob(pattern)
    }
    platforms = list((ROOT / "configs/platforms").glob("*.yaml"))
    assert len(platforms) == 9
    patches = (ROOT / "third_party/patches").rglob("*")
    resources = [
        *platforms,
        ROOT / "third_party/manifest.json",
        *(p for p in patches if p.is_file() and "__pycache__" not in p.parts),
    ]
    for source in resources:
        assert (source, Path("share/roboworld100") / source.relative_to(ROOT)) in installed
