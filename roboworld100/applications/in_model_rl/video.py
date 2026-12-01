from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def resolve_ffmpeg() -> str:
    """Resolve the configured, imageio or system ffmpeg binary."""

    configured = os.environ.get("WORLD_RL_FFMPEG", "").strip()
    if configured:
        path = Path(configured)
        if not path.is_file() or not os.access(path, os.X_OK):
            raise RuntimeError(f"configured WORLD_RL_FFMPEG is not executable: {path}")
        return str(path)
    try:
        import imageio_ffmpeg

        bundled = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if bundled.is_file() and os.access(bundled, os.X_OK):
            return str(bundled)
    except (ImportError, RuntimeError):
        pass
    system = shutil.which("ffmpeg")
    if system is None:
        raise RuntimeError(
            "ffmpeg with libx264 is required; configure WORLD_RL_FFMPEG"
        )
    return system


def resolve_ffprobe() -> str:
    """Resolve the configured or system ffprobe."""

    configured = os.environ.get("WORLD_RL_FFPROBE", "").strip()
    if configured:
        path = Path(configured)
        if not path.is_file() or not os.access(path, os.X_OK):
            raise RuntimeError(f"configured WORLD_RL_FFPROBE is not executable: {path}")
        return str(path)
    system = shutil.which("ffprobe")
    if system is None:
        raise RuntimeError("ffprobe is required to verify H.264 evaluation artifacts")
    return system


def verify_h264_mp4(path: str | Path, *, expected_frames: int) -> dict[str, object]:
    """Verify codec and decoded frame count with ffprobe."""
    ffprobe = resolve_ffprobe()
    source = Path(path)
    command = [
        ffprobe,
        "-v",
        "error",
        "-count_frames",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,nb_read_frames",
        "-of",
        "json",
        str(source),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    import json

    payload = json.loads(completed.stdout)
    streams = payload.get("streams") or []
    if len(streams) != 1:
        raise RuntimeError(f"ffprobe found {len(streams)} video streams in {source}")
    codec = str(streams[0].get("codec_name", ""))
    frames = int(streams[0].get("nb_read_frames", -1))
    if codec != "h264" or frames != int(expected_frames):
        raise RuntimeError(
            f"invalid video contract for {source}: codec={codec}, frames={frames}, expected={expected_frames}"
        )
    return {"codec": codec, "frames": frames, "path": str(source), "ffprobe": ffprobe}


def write_h264_mp4(
    path: str | Path,
    frames: Iterable[np.ndarray],
    *,
    fps: int,
    width: int,
    height: int,
    input_pixel_format: str = "rgb24",
) -> None:
    """Atomically stream uint8 frames to a broadly playable H.264 MP4."""

    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("fps and frame dimensions must be positive")
    if input_pixel_format not in {"rgb24", "bgr24"}:
        raise ValueError(f"unsupported raw pixel format {input_pixel_format!r}")
    ffmpeg = resolve_ffmpeg()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.stem}.tmp.mp4")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        input_pixel_format,
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    frame_count = 0
    try:
        assert process.stdin is not None
        for frame in frames:
            value = np.asarray(frame)
            if value.shape != (height, width, 3) or value.dtype != np.uint8:
                raise ValueError(
                    f"video frame must be uint8[{height},{width},3], got {value.dtype}{value.shape}"
                )
            process.stdin.write(np.ascontiguousarray(value).tobytes())
            frame_count += 1
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
        if frame_count == 0:
            raise ValueError("video requires at least one frame")
        if return_code:
            message = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg H.264 encoding failed ({return_code}): {message}")
        os.replace(temporary, destination)
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        temporary.unlink(missing_ok=True)
        raise
    finally:
        if process.stdin is not None and not process.stdin.closed:
            try:
                process.stdin.close()
            except OSError:
                pass
        if process.stderr is not None:
            process.stderr.close()
