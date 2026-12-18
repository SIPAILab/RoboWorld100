"""Check the whole release tree, including hidden, ignored and untracked files."""

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_BUILD_DIRS = {".pytest_cache", ".ruff_cache", "build", "dist"}
LIMIT_BYTES = 5_000_000
FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".mp4", ".npz", ".parquet", ".whl"}

# Split the identifying text so that these checks can scan their own source.
PROJECT_ACCOUNT = "Boarders" + "moved"
LITERALS = (
    "8.140." + "34.152",
    "172." + "16.",
    "BJ-" + "TENCENT-",
    "sin" + "fra",
    "oss" + "util",
    PROJECT_ACCOUNT,
    "codex_" + "backup",
    "5090" + "dev",
)
# Public project page linked from the arXiv record. Other mentions of the account stay private.
PROJECT_URL = f"https://{PROJECT_ACCOUNT.lower()}.github.io/roboworld100-page/".encode()
PATTERNS = {
    "internal identifier": "|".join(re.escape(item) for item in LITERALS),
    "internal absolute path": r"/(?:" + "j" + "fs|local" + "jfs|ho" + "me|da" + r"ta\d*|Us" + r"ers)/",
    "private key": r"-{2,}BEGIN " + r"(?:[A-Z0-9-]+ )*PRIVATE " + r"KEY(?: BLOCK)?-{2,}",
    "access key": r"\b(?:AK" + r"IA|AS" + r"IA|LT" + r"AI)[A-Za-z0-9]{16,}\b",
    "service token": (
        r"\b(?:gh" + r"[pousr]_[A-Za-z0-9]{20,}|github" + r"_pat_[A-Za-z0-9_]{20,}|h"
        + r"f_[A-Za-z0-9]{20,}|s" + r"k-[A-Za-z0-9_-]{16,}|xo" + r"x[baprs]-[\w-]{12,}|gl"
        + r"pat-[\w-]{16,}|AI" + r"za[\w-]{35})"
    ),
    "assigned credential": (
        r"""(?:api[_-]?key|access[_-]?token|secret[_-]?(?:access[_-]?)?key|password|"""
        + r"""client[_-]?secret|auth[_-]?token)["']?\s*[:=]\s*["']?[A-Za-z0-9_+/.=-]{12,}"""
    ),
    "bearer token": r"\bBear" + r"er\s+[A-Za-z0-9._~+/=-]{16,}",
}
RULES = {name: re.compile(pattern.encode(), re.I) for name, pattern in PATTERNS.items()}


def _matches(rule, pattern, relative, contents):
    path = os.fsencode(relative)
    # A repository-relative entry can identify a forbidden root only at its
    # start. File bodies and symlink targets may contain paths anywhere.
    name_match = (pattern.match(b"/" + path) if rule == "internal absolute path"
                  else pattern.search(path))
    if rule == "internal identifier" and relative == Path("README.md"):
        for link in (b'href="' + PROJECT_URL + b'"', b"](" + PROJECT_URL + b")"):
            contents = contents.replace(link, b"")
    return name_match or pattern.search(contents)


def test_public_project_links():
    rule = "internal identifier"
    pattern = RULES[rule]
    readme = Path("README.md")
    links = b'<a href="' + PROJECT_URL + b'">Project</a> [Project](' + PROJECT_URL + b")"
    assert not _matches(rule, pattern, readme, links)
    assert _matches(rule, pattern, Path("notes.md"), links)
    assert _matches(rule, pattern, readme, links + PROJECT_ACCOUNT.encode())
    assert _matches(rule, pattern, readme, b"[Other](" + PROJECT_URL + b"private)")


def test_absolute_path_boundaries():
    rule = "internal absolute path"
    pattern = RULES[rule]
    assert not _matches(rule, pattern, Path("roboworld100", "data", "contracts.py"), b"")
    for root in (b"j" + b"fs", b"data", b"data2", b"home"):
        absolute = b"/" + root + b"/private"
        assert _matches(rule, pattern, Path("package.py"), b"path = " + absolute)
        assert _matches(rule, pattern, Path(os.fsdecode(absolute[1:])), b"")


def _is_build_dir(name):
    return name in LOCAL_BUILD_DIRS or name.endswith(".egg-info")


def _release_violations(root):
    violations = []
    if (root / ".git").exists():
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
        for entry in tracked.split(b"\0"):
            relative = Path(os.fsdecode(entry))
            if any(_is_build_dir(part) for part in relative.parts[:-1]):
                violations.append(f"{relative}: tracked local build artifact")

    for directory, dirs, files in os.walk(root, onerror=_raise_walk_error):
        dirs[:] = sorted(
            name for name in dirs
            if name not in {".git", "__pycache__"}
            and (not _is_build_dir(name) or Path(directory, name).is_symlink())
        )
        for name in [*dirs, *sorted(files)]:
            path = Path(directory, name)
            relative = path.relative_to(root)
            contents = b""
            if path.is_symlink():
                contents = os.fsencode(os.readlink(path))
                if not path.resolve().is_relative_to(root) or not path.exists():
                    violations.append(f"{relative}: unresolved or external symlink")
            elif path.is_file():
                if path.stat().st_size > LIMIT_BYTES:
                    violations.append(f"{relative}: exceeds 5 MB")
                else:
                    contents = path.read_bytes()
            if path.suffix.lower() in FORBIDDEN_SUFFIXES and not path.is_dir():
                violations.append(f"{relative}: forbidden file extension")
            for rule, pattern in RULES.items():
                if _matches(rule, pattern, relative, contents):
                    violations.append(f"{relative}: {rule}")
    return violations


def test_release_tree():
    violations = _release_violations(ROOT)
    assert not violations, "\n" + "\n".join(violations)


def _raise_walk_error(error: OSError) -> None:
    raise error


def test_local_artifacts_and_untracked_release_files(tmp_path):
    body = b"/".join((b"roboworld100", b"data", b"__init__.py"))
    for name in ("pkg.egg-info", ".pytest_cache", ".ruff_cache", "build", "dist"):
        folder = tmp_path / "nested" / name
        folder.mkdir(parents=True)
        (folder / "SOURCES.txt").write_bytes(body)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert _release_violations(tmp_path) == []

    (tmp_path / "untracked.txt").write_bytes(body)
    assert _release_violations(tmp_path) == ["untracked.txt: internal absolute path"]
    (tmp_path / "untracked.txt").unlink()
    subprocess.run(["git", "add", "-f", "nested"], cwd=tmp_path, check=True)
    expected = {
        f"{path.relative_to(tmp_path)}: tracked local build artifact"
        for path in (tmp_path / "nested").rglob("SOURCES.txt")
    }
    assert set(_release_violations(tmp_path)) == expected
