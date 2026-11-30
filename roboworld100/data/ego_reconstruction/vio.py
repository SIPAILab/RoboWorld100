"""Cached Docker preprocessing for Ego6 VIO captures."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_VIO_IMAGE = os.environ.get("ROBOWORLD100_VIO_IMAGE", "")
DEFAULT_PIPELINE_SCRIPT = "/app/scripts/pipeline.sh"
_MANIFEST_NAME = ".vio_manifest.json"
_MANIFEST_VERSION = 2
_SAMPLE_BYTES = 1024 * 1024
_LOG_TAIL_BYTES = 8 * 1024


def _default_docker_user() -> str:
    return f"{os.getuid()}:{os.getgid()}"


@dataclass(frozen=True)
class VioConfig:
    """Configuration that affects the Docker VIO output."""

    image: str = DEFAULT_VIO_IMAGE
    pipeline_script: str = DEFAULT_PIPELINE_SCRIPT
    docker_executable: str = "docker"
    gpus: str | None = "all"
    docker_user: str | None = field(default_factory=_default_docker_user)
    device_type: str = "ego"
    extra_pipeline_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class VioResult:
    """Paths and metadata returned by :func:`preprocess_vio`."""

    mcap_path: Path
    result_path: Path
    log_path: Path
    cached: bool
    result: dict[str, Any]

    @property
    def processed_path(self) -> Path:
        """Alias describing the processed MCAP in pipeline-oriented code."""
        return self.mcap_path

    @property
    def output_mcap(self) -> Path:
        """Alias retained for callers that name the artifact by its format."""
        return self.mcap_path


class VioPreprocessError(RuntimeError):
    """Raised when Docker VIO preprocessing does not produce valid output."""


def _sample_sha256(path: Path) -> str:
    """Hash deterministic samples from the beginning, middle, and end of a file."""
    size = path.stat().st_size
    sample_size = min(size, _SAMPLE_BYTES)
    last_offset = max(size - sample_size, 0)
    offsets = sorted({0, max((size - sample_size) // 2, 0), last_offset})
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for offset in offsets:
            stream.seek(offset)
            payload = stream.read(sample_size)
            digest.update(offset.to_bytes(8, "little"))
            digest.update(len(payload).to_bytes(8, "little"))
            digest.update(payload)
    return digest.hexdigest()


def _full_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_vio_signature(raw_mcap: str | Path, config: VioConfig) -> dict[str, Any]:
    """Build the location- and mtime-independent cache signature."""
    path = Path(raw_mcap)
    size = path.stat().st_size
    config_payload = asdict(config)
    # Keep the in-memory signature identical to its JSON representation.
    config_payload["extra_pipeline_args"] = list(config.extra_pipeline_args)
    return {
        "input": {
            "size": size,
            "sha256": _full_sha256(path),
            "sample_sha256": _sample_sha256(path),
            "sample_bytes": _SAMPLE_BYTES,
        },
        "config": config_payload,
    }


def _load_success_result(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"missing or empty result file: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"result file is not valid JSON: {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"result JSON must contain an object: {path}")

    success: bool | None = None
    if "code" in payload:
        code = payload["code"]
        success = code == 0 or str(code).lower() in {"success", "ok"}
    elif "success" in payload:
        success = payload["success"] is True
    elif "status" in payload:
        success = str(payload["status"]).lower() in {"success", "ok", "completed"}
    if success is not True:
        marker = payload.get("code", payload.get("status", payload.get("success")))
        raise ValueError(f"result JSON does not report success (value={marker!r}): {path}")
    return payload


def _load_manifest(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _atomic_write_manifest(path: Path, signature: dict[str, Any], output_mcap: Path) -> None:
    payload = {
        "version": _MANIFEST_VERSION,
        "signature": signature,
        "output": {
            "size": output_mcap.stat().st_size,
            "sha256": _full_sha256(output_mcap),
        },
    }
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_name = stream.name
            json.dump(payload, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def _cache_hit(
    manifest_path: Path,
    signature: dict[str, Any],
    output_mcap: Path,
    result_path: Path,
) -> dict[str, Any] | None:
    manifest = _load_manifest(manifest_path)
    expected_output = None if manifest is None else manifest.get("output")
    if (
        manifest is None
        or manifest.get("version") != _MANIFEST_VERSION
        or manifest.get("signature") != signature
        or not output_mcap.is_file()
        or output_mcap.stat().st_size == 0
        or not isinstance(expected_output, dict)
        or expected_output.get("size") != output_mcap.stat().st_size
    ):
        return None
    if expected_output.get("sha256") != _full_sha256(output_mcap):
        return None
    try:
        return _load_success_result(result_path)
    except ValueError:
        return None


def _image_version(image: str) -> str:
    image_name = image.rsplit("/", 1)[-1]
    if ":" in image_name:
        return image_name.rsplit(":", 1)[1]
    return image


def _docker_argv(raw_mcap: Path, output_dir: Path, config: VioConfig) -> list[str]:
    container_input = f"/app/input/{raw_mcap.name}"
    pipeline_command = " ".join(
        [
            "umask 000;",
            shlex.quote(config.pipeline_script),
            "--input-dir",
            '"$INPUT_MCAP"',
            "--output-dir",
            "/app/output",
            "--device-type",
            shlex.quote(config.device_type),
            *(shlex.quote(argument) for argument in config.extra_pipeline_args),
        ]
    )
    argv = [
        config.docker_executable,
        "run",
        "--rm",
        "--privileged",
        "--network",
        "host",
        "--ipc",
        "host",
    ]
    if config.gpus is not None:
        argv.extend(("--gpus", config.gpus))
    if config.docker_user is not None:
        argv.extend(("--user", config.docker_user))
    argv.extend(
        (
            "-e",
            f"VIO_VERSION={_image_version(config.image)}",
            "-e",
            f"INPUT_MCAP={container_input}",
            "-v",
            f"{raw_mcap.parent}:/app/input:ro",
            "-v",
            f"{output_dir}:/app/output:rw",
            config.image,
            "bash",
            "-lc",
            pipeline_command,
        )
    )
    return argv


def _log_tail(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - _LOG_TAIL_BYTES))
            tail = stream.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""
    return tail


def _failure(message: str, log_path: Path) -> VioPreprocessError:
    tail = _log_tail(log_path)
    if tail:
        return VioPreprocessError(f"{message}. Docker log: {log_path}\nLast log output:\n{tail}")
    return VioPreprocessError(f"{message}. Docker log: {log_path}")


def preprocess_vio(
    raw_mcap: str | Path,
    output_root: str | Path = "output",
    *,
    config: VioConfig | None = None,
    force: bool = False,
) -> VioResult:
    """Run cached Docker VIO preprocessing for one raw MCAP capture.

    Output is written below ``<output_root>/<capture>/vio``. A cache entry is
    reusable only when the processed MCAP, successful ``result.json``, and the
    input/config signature are all valid.
    """
    raw_path = Path(raw_mcap).expanduser()
    if raw_path.suffix.lower() != ".mcap":
        raise ValueError(f"raw VIO input must have a .mcap suffix: {raw_path}")
    if not raw_path.exists():
        raise FileNotFoundError(f"raw VIO input does not exist: {raw_path}")
    if not raw_path.is_file():
        raise ValueError(f"raw VIO input is not a regular file: {raw_path}")
    raw_path = raw_path.resolve()

    selected_config = config if config is not None else VioConfig()
    if not selected_config.image:
        raise ValueError("Set ROBOWORLD100_VIO_IMAGE or supply --docker-image for raw MCAP input")
    root = Path(output_root).expanduser().resolve()
    output_dir = (root / raw_path.stem / "vio").resolve()
    if not output_dir.is_relative_to(root):
        raise VioPreprocessError(
            f"resolved VIO output directory escapes output root {root}: {output_dir}"
        )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise VioPreprocessError(
            f"cannot create VIO output directory {output_dir}: {error}"
        ) from error

    output_mcap = output_dir / f"{raw_path.stem}_ego_vio.mcap"
    result_path = output_dir / "result.json"
    log_path = output_dir / "vio.log"
    manifest_path = output_dir / _MANIFEST_NAME
    signature = build_vio_signature(raw_path, selected_config)

    if not force:
        cached_result = _cache_hit(manifest_path, signature, output_mcap, result_path)
        if cached_result is not None:
            return VioResult(output_mcap, result_path, log_path, True, cached_result)

    # Invalidate old artifacts so a no-op/partial Docker run cannot bless stale output.
    try:
        for stale_path in (manifest_path, output_mcap, result_path):
            stale_path.unlink(missing_ok=True)
    except OSError as error:
        raise VioPreprocessError(
            f"cannot clear stale VIO artifact {stale_path}: {error}"
        ) from error
    argv = _docker_argv(raw_path, output_dir, selected_config)
    try:
        with log_path.open("wb") as log_stream:
            completed = subprocess.run(
                argv,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                check=False,
                shell=False,
            )
    except FileNotFoundError as error:
        raise _failure(
            f"Docker executable {selected_config.docker_executable!r} was not found",
            log_path,
        ) from error
    except OSError as error:
        raise _failure(f"could not start Docker VIO preprocessing: {error}", log_path) from error

    if completed.returncode != 0:
        raise _failure(
            f"Docker VIO preprocessing failed with exit code {completed.returncode}",
            log_path,
        )
    if not output_mcap.is_file() or output_mcap.stat().st_size == 0:
        raise _failure(
            f"Docker exited successfully but did not create a non-empty output MCAP at {output_mcap}",
            log_path,
        )
    try:
        parsed_result = _load_success_result(result_path)
    except ValueError as error:
        raise _failure(f"Docker exited successfully but {error}", log_path) from error

    try:
        _atomic_write_manifest(manifest_path, signature, output_mcap)
    except OSError as error:
        raise VioPreprocessError(
            f"could not write VIO cache manifest {manifest_path}: {error}"
        ) from error
    return VioResult(output_mcap, result_path, log_path, False, parsed_result)


run_vio_preprocessing = preprocess_vio


__all__ = [
    "DEFAULT_PIPELINE_SCRIPT",
    "DEFAULT_VIO_IMAGE",
    "VioConfig",
    "VioPreprocessError",
    "VioResult",
    "build_vio_signature",
    "preprocess_vio",
    "run_vio_preprocessing",
]
