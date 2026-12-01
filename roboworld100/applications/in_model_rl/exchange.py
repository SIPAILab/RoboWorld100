from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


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
        protocol_version = int(payload.get("protocol_version", np.int64(-1)))
        response_client_id = str(payload.get("client_id", np.array("")).item())
        response_sequence = int(payload.get("sequence", np.int64(-1)))
        if (protocol_version, response_client_id, response_sequence) != (
            2,
            self._client_id,
            sequence,
        ):
            raise RuntimeError(
                "Cosmos response identity mismatch: "
                f"expected={(2, self._client_id, sequence)}, "
                f"received={(protocol_version, response_client_id, response_sequence)}"
            )
        status = str(payload.get("status", np.array("ok")).item())
        expected_identity = (run_id, rank, episode_id, policy_version)
        actual_identity = (
            str(payload["run_id"].item()),
            int(payload["rank"]),
            str(payload["episode_id"].item()),
            int(payload["policy_version"]),
        )
        if expected_identity != actual_identity:
            raise RuntimeError("Cosmos run/rank/episode/policy identity mismatch")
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
