"""Canonical paths and integrity metadata for external model assets."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(os.environ.get("ROBOWORLD100_ASSETS_ROOT", ".")).expanduser().resolve()
WEIGHTS_ROOT = PROJECT_ROOT / "weights"
ASSET_MANIFEST = Path(__file__).with_name("assets_manifest.json")


@dataclass(frozen=True)
class AssetRecord:
    name: str
    path: Path
    size: int
    sha256: str


def load_asset_manifest(path: str | Path = ASSET_MANIFEST) -> list[AssetRecord]:
    """Load and validate the tracked asset manifest."""
    manifest_path = Path(path)
    payload: dict[str, Any] = json.loads(manifest_path.read_text())
    records = []
    for item in payload.get("assets", []):
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"asset path must stay within the asset root: {relative}")
        records.append(
            AssetRecord(
                name=str(item["name"]),
                path=PROJECT_ROOT / relative,
                size=int(item["size"]),
                sha256=str(item["sha256"]).lower(),
            )
        )
    if not records:
        raise ValueError(f"asset manifest has no assets: {manifest_path}")
    return records


_ASSETS_BY_NAME = {record.name: record for record in load_asset_manifest()}
DETECTOR_WEIGHT = _ASSETS_BY_NAME["detector"].path
HGGT_WEIGHT = _ASSETS_BY_NAME["hggt"].path
MANO_MODEL_DIR = _ASSETS_BY_NAME["mano-right"].path.parent


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Hash a large asset without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_assets(
    *,
    full_hash: bool = True,
    manifest_path: str | Path = ASSET_MANIFEST,
) -> list[str]:
    """Return human-readable failures for missing or mismatched assets."""
    failures: list[str] = []
    for record in load_asset_manifest(manifest_path):
        if not record.path.is_file():
            failures.append(f"{record.name}: missing {record.path}")
            continue
        actual_size = record.path.stat().st_size
        if actual_size != record.size:
            failures.append(
                f"{record.name}: size {actual_size}, expected {record.size} ({record.path})"
            )
            continue
        if full_hash:
            actual_hash = sha256_file(record.path)
            if actual_hash != record.sha256:
                failures.append(f"{record.name}: sha256 {actual_hash}, expected {record.sha256}")
    return failures
