"""Persistent world-model service with a scheduler-independent backend factory."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import numpy as np

from .actions import quantile_normalize_actions
from .calibration import load_calibration
from .exchange import atomic_savez, load_complete_npz


def pad_actions(actions, length, channels):
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != (5, 16) or length < 5 or channels < 16 or not np.isfinite(actions).all():
        raise ValueError("expected five finite 16D actions and a compatible model horizon")
    padded = np.zeros((length, channels), dtype=np.float32)
    padded[:5, :16] = actions
    padded[5:, :16] = actions[-1]
    return padded


def infer(backend, payload, cfg, calibration, rank, run_id):
    if (
        int(payload["protocol_version"]) != 2
        or int(payload["rank"]) != rank
        or str(payload["run_id"].item()) != run_id
    ):
        raise ValueError("world request does not belong to this run/rank/protocol")
    actions = np.asarray(payload["actions"], dtype=np.float32)
    if actions.shape != (5, 16) or not np.isfinite(actions).all():
        raise ValueError("invalid executed targets")
    lower, upper = np.array(calibration["q01"]), np.array(calibration["q99"])
    if np.any(actions < lower - 1e-6) or np.any(actions > upper + 1e-6):
        raise ValueError("unprojected action sent to world")
    normalized = quantile_normalize_actions(actions, lower, upper)
    padded = pad_actions(
        normalized, int(cfg.tianji.world.padded_action_steps), int(backend.action_channels)
    )
    frame = payload["frame"]
    if frame.shape != (352, 640, 3) or frame.dtype != np.uint8:
        raise ValueError("invalid RGB condition frame")
    started = time.monotonic()
    video = np.asarray(
        backend.generate(
            frame,
            padded,
            seed=int(payload["seed"]),
            generation_steps=int(cfg.tianji.world.generation_steps),
        )
    )
    # Backends must return the condition in slot zero. No implicit guessed slicing.
    expected = (int(cfg.tianji.world.padded_action_steps) + 1, 352, 640, 3)
    if video.dtype != np.uint8 or video.shape != expected:
        raise ValueError(f"expected generated RGB video {expected}")
    if not np.array_equal(video[0], frame):
        raise ValueError("backend did not preserve the condition slot")
    return dict(
        frames=video[1:6].copy(),
        state=actions[-1].copy(),
        segment_seconds=np.array([time.monotonic() - started]),
    )


def serve_request(path, backend, cfg, calibration, rank, run_id):
    payload = load_complete_npz(path)
    if payload is None:
        return False
    # Echo only protocol fields. Never serialize exception locals or credentials.
    keys = (
        "protocol_version",
        "client_id",
        "sequence",
        "run_id",
        "rank",
        "episode_id",
        "policy_version",
    )
    identity = {key: payload[key] for key in keys}
    try:
        result = infer(backend, payload, cfg, calibration, rank, run_id)
        result.update(status=np.array("ok"))
    except Exception as exc:
        result = dict(status=np.array("error"), error=np.array(f"{type(exc).__name__}: {exc}"))
    response = path.parent.parent / "responses" / path.name.replace("request_", "response_", 1)
    path.unlink()
    atomic_savez(response, **identity, **result)
    return True


def serve(cfg, factory, rank, run_id):
    if not 0 <= rank < cfg.training.num_envs:
        raise ValueError("invalid collector rank")
    module, name = factory.split(":", 1)
    backend = getattr(importlib.import_module(module), name)(cfg)
    if (
        backend.identity != cfg.assets.world_identity
        or backend.stats_sha256 != cfg.assets.world_stats_sha256
    ):
        raise ValueError("world checkpoint/normalization identity mismatch")
    calibration, _ = load_calibration(cfg)
    root = Path(cfg.runtime.exchange_root) / f"cosmos_{rank}"
    for name in ("requests", "responses"):
        (root / name).mkdir(parents=True, exist_ok=True)
    if any((root / "requests").iterdir()) or any((root / "responses").iterdir()):
        raise RuntimeError("exchange is not empty")
    (root / "ready.json").write_text(
        json.dumps(
            dict(
                run_id=run_id,
                rank=rank,
                model_identity=backend.identity,
                stats_sha256=backend.stats_sha256,
            )
        )
    )
    try:
        while True:
            worked = False
            for path in sorted((root / "requests").glob("request_*.npz")):
                worked = serve_request(path, backend, cfg, calibration, rank, run_id) or worked
            if not worked:
                time.sleep(0.01)
    finally:
        (root / "ready.json").unlink(missing_ok=True)
        if hasattr(backend, "close"):
            backend.close()


if __name__ == "__main__":
    from .cli import main

    main(default_mode="world-worker")
