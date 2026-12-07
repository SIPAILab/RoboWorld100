"""Discover optional upstream Python packages in the configured checkouts."""

import os
import sys
from importlib.util import find_spec
from pathlib import Path

from roboworld100.models.base import RESOURCE_ROOT


def ensure_third_party_import(
    component: str, module_name: str, *, env_var: str | None = None
) -> Path | None:
    """Make the checkout importable, preserving an already importable package."""
    if find_spec(module_name) is not None:
        return None

    candidates = []
    if env_var and (checkout := os.environ.get(env_var)):
        candidates.append(Path(checkout))
    if root := os.environ.get("ROBOWORLD100_THIRD_PARTY_ROOT"):
        candidates.append(Path(root).expanduser() / component)
    candidates.extend((
        RESOURCE_ROOT / "third_party/repos" / component,
        RESOURCE_ROOT.parent / "roboworld100-upstreams" / component,
    ))

    for candidate in candidates:
        checkout = candidate.expanduser().resolve()
        for import_root in (checkout, checkout / "src"):
            if (import_root / module_name).is_dir() or (import_root / f"{module_name}.py").is_file():
                sys.path.insert(0, str(import_root))
                return import_root
    raise ModuleNotFoundError(
        f"Cannot import {module_name!r}. Run ./scripts/setup_third_party.sh --component "
        f"{component} or set ROBOWORLD100_THIRD_PARTY_ROOT to the parent of the checkout.",
        name=module_name,
    )
