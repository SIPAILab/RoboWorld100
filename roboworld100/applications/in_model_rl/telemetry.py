from __future__ import annotations

import atexit
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

_BUFFER_LOCK = threading.Lock()
_BUFFERS: dict[str, list[str]] = {}
_LAST_FLUSH: dict[str, float] = {}
_FLUSH_RECORDS = 256
_FLUSH_SECONDS = 1.0


def _flush_destination(destination: str) -> None:
    rows = _BUFFERS.get(destination, [])
    if not rows:
        return
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(rows)
    rows.clear()
    _LAST_FLUSH[destination] = time.monotonic()


def flush_telemetry() -> None:
    with _BUFFER_LOCK:
        for destination in list(_BUFFERS):
            _flush_destination(destination)


atexit.register(flush_telemetry)


def record_measurement(component: str, value: float, *, unit: str, **fields: Any) -> None:
    """Append one process-local measurement when telemetry is configured."""
    destination = os.environ.get("WORLD_RL_TELEMETRY_FILE", "").strip()
    if not destination:
        directory = os.environ.get("WORLD_RL_TELEMETRY_DIR", "").strip()
        if directory:
            destination = str(Path(directory) / f"process_{os.getpid()}.jsonl")
    value = float(value)
    if not destination or not math.isfinite(value) or value < 0:
        return
    payload = {
        "time_ns": time.time_ns(),
        "component": str(component),
        "value": value,
        "unit": str(unit),
        **fields,
    }
    row = json.dumps(payload, separators=(",", ":"), default=str) + "\n"
    now = time.monotonic()
    with _BUFFER_LOCK:
        rows = _BUFFERS.setdefault(destination, [])
        rows.append(row)
        last_flush = _LAST_FLUSH.setdefault(destination, now)
        if len(rows) >= _FLUSH_RECORDS or now - last_flush >= _FLUSH_SECONDS:
            _flush_destination(destination)


def record_timing(component: str, seconds: float, **fields: Any) -> None:
    record_measurement(component, seconds, unit="seconds", **fields)


def summarize_timing_files(paths: Iterable[str | Path]) -> dict[str, dict[str, float | int | str]]:
    samples: dict[str, list[float]] = {}
    units: dict[str, str] = {}
    for source in paths:
        path = Path(source)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            name = str(row["component"])
            samples.setdefault(name, []).append(float(row.get("value", row.get("seconds"))))
            unit = str(row.get("unit", "seconds"))
            if name in units and units[name] != unit:
                raise ValueError(f"mixed telemetry units for {name}: {units[name]} and {unit}")
            units[name] = unit
    return {
        name: {
            "count": len(values),
            "unit": units[name],
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
            "mean": float(np.mean(values)),
        }
        for name, values in sorted(samples.items())
        if values
    }
