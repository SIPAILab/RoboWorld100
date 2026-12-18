# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Persistent world-model service with a scheduler-independent backend factory."""

from __future__ import annotations

import importlib
import json
import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .calibration import load_calibration
from .control import quantile_normalize_actions

IDENTITY_FIELDS = (
    "protocol_version",
    "client_id",
    "sequence",
    "run_id",
    "rank",
    "episode_id",
    "policy_version",
)


def atomic_savez(path: str | Path, **arrays: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
            handle.flush()
            # Exchange files are transient and live on tmpfs in production.
            # Atomic rename still prevents partial reads; fsync on tmpfs adds
            # a syscall but no durability. Keep it for durable paths.
            if not str(destination).startswith("/dev/shm/"):
                os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_complete_npz(path: str | Path) -> dict[str, np.ndarray] | None:
    source = Path(path)
    if not source.is_file():
        return None
    try:
        with np.load(source, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}
    except (BadZipFile, EOFError, OSError, ValueError):
        return None


@dataclass(frozen=True)
class WorldStepResult:
    frames: np.ndarray
    state: np.ndarray
    segment_seconds: tuple[float, ...]


class AtomicNpzWorldClient:
    def __init__(
        self, exchange_dir: str | Path, timeout_seconds: float = 1800, poll_seconds: float = 0.01
    ):
        self.root = Path(exchange_dir)
        self.requests = self.root / "requests"
        self.responses = self.root / "responses"
        self.requests.mkdir(parents=True, exist_ok=True)
        self.responses.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = float(timeout_seconds)
        self.poll_seconds = float(poll_seconds)
        self._client_id = secrets.token_hex(8)
        self._sequence = 0

    def step(
        self,
        frame: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        *,
        episode_index: int,
        policy_chunk_index: int,
        seed: int,
        run_id: str = "",
        rank: int = 0,
        episode_id: str = "",
        policy_version: int = 0,
    ) -> WorldStepResult:
        sequence = self._sequence
        self._sequence += 1
        request = self.requests / f"request_{self._client_id}_{sequence:08d}.npz"
        response = self.responses / f"response_{self._client_id}_{sequence:08d}.npz"
        atomic_savez(
            request,
            protocol_version=np.int64(2),
            client_id=np.array(self._client_id),
            sequence=np.int64(sequence),
            frame=np.asarray(frame),
            state=np.asarray(state, dtype=np.float32),
            actions=np.asarray(actions, dtype=np.float32),
            episode_index=np.int64(episode_index),
            policy_chunk_index=np.int64(policy_chunk_index),
            seed=np.int64(seed),
            run_id=np.array(run_id),
            rank=np.int64(rank),
            episode_id=np.array(episode_id),
            policy_version=np.int64(policy_version),
        )
        deadline = time.monotonic() + self.timeout_seconds
        payload = None
        while payload is None and time.monotonic() < deadline:
            payload = load_complete_npz(response)
            if payload is None:
                time.sleep(self.poll_seconds)
        if payload is None:
            request.unlink(missing_ok=True)
            raise TimeoutError(f"Cosmos response timed out for sequence={sequence}: {response}")
        request.unlink(missing_ok=True)
        response.unlink(missing_ok=True)
        expected = (2, self._client_id, sequence, run_id, rank, episode_id, policy_version)
        actual = tuple(payload[k].item() if k in payload else None for k in IDENTITY_FIELDS)
        if actual != expected:
            raise RuntimeError(
                f"Cosmos response identity mismatch: expected={expected}, received={actual}"
            )
        status = str(payload.get("status", np.array("ok")).item())
        if status != "ok":
            message = str(payload.get("error", np.array("unknown Cosmos error")).item())
            raise RuntimeError(f"Cosmos worker failed for sequence={sequence}: {message}")
        frames = payload["frames"]
        next_state = payload["state"].astype(np.float32, copy=False)
        seconds = tuple(float(x) for x in payload["segment_seconds"].reshape(-1))
        if frames.shape != (actions.shape[0], 352, 640, 3) or frames.dtype != np.uint8:
            raise ValueError(f"invalid Cosmos frames {frames.dtype} {frames.shape}")
        if next_state.shape != (16,) or not np.isfinite(next_state).all():
            raise ValueError(f"invalid Cosmos state {next_state.shape}")
        return WorldStepResult(frames=frames, state=next_state, segment_seconds=seconds)

    def pending_files(self) -> tuple[Path, ...]:
        return tuple(
            sorted(
                (
                    *self.requests.glob("*.npz"),
                    *self.requests.glob("*.processing"),
                    *self.responses.glob("*.npz"),
                )
            )
        )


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
    identity = {key: payload[key] for key in IDENTITY_FIELDS}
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
