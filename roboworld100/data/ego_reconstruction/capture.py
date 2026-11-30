#!/usr/bin/env python3
"""Run the ego6_hand_kit MCAP-to-LeRobot pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .action_representation import (
    ACTION_DIM,
    FINGERTIP_JOINT_INDICES,
    WRIST_FRAME_ALIGNMENT,
    ActionRepresentation,
    build_action_representation,
)
from .assets import DETECTOR_WEIGHT, HGGT_WEIGHT, MANO_MODEL_DIR
from .lerobot_io import export_lerobot_episodes
from .mcap_io import InferenceCaptureReader
from .pipeline import (
    RecoveryConfig,
    iter_synchronized_frames,
    recover_capture,
    render_capture_videos,
    stage_cache_keys,
)
from .vio import DEFAULT_PIPELINE_SCRIPT, DEFAULT_VIO_IMAGE, VioConfig, preprocess_vio

DEFAULT_REPO_ID = "local/roboworld100-ego"
DEFAULT_TASK = "ego hand trajectory"
_IDENTITY_POSE_9D = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)


def _capture_stem(path: Path) -> str:
    stem = path.stem
    return stem[: -len("_ego_vio")] if stem.endswith("_ego_vio") else stem


def _resolve_device(requested: str) -> str:
    value = requested.strip()
    if value.isdigit():
        value = f"cuda:{value}"
    if value == "cpu":
        return value
    if not value.startswith("cuda:"):
        raise ValueError("--device must be cpu, a GPU index, or cuda:<index>")
    try:
        import torch
    except ImportError:
        return value
    if not torch.cuda.is_available():
        print("CUDA is unavailable; falling back to CPU", file=sys.stderr)
        return "cpu"
    index = int(value.removeprefix("cuda:"))
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is unavailable")
    return value


def _valid_runs(
    representation: ActionRepresentation, decoded_complete: np.ndarray | None = None
) -> list[np.ndarray]:
    """Return maximal consecutive source-frame runs with at least one transition."""
    valid_mask = np.asarray(representation.source_valid, dtype=bool)
    if decoded_complete is not None:
        decoded = np.asarray(decoded_complete, dtype=bool)
        if decoded.shape != valid_mask.shape:
            raise ValueError("decoded_complete must match the source timeline")
        valid_mask = valid_mask & decoded
    keep = (
        valid_mask[representation.action_source_index]
        & valid_mask[representation.action_target_index]
    )
    action_sources = representation.action_source_index[keep]
    action_targets = representation.action_target_index[keep]
    if not len(action_sources):
        return []
    boundaries = np.flatnonzero(action_sources[1:] != action_targets[:-1]) + 1
    source_groups = np.split(action_sources, boundaries)
    target_groups = np.split(action_targets, boundaries)
    return [
        np.concatenate([sources[:1], targets])
        for sources, targets in zip(source_groups, target_groups, strict=True)
    ]


def _export_action_mask(
    representation: ActionRepresentation, export_source_valid: np.ndarray
) -> np.ndarray:
    valid = np.asarray(export_source_valid, dtype=bool)
    if valid.shape != representation.source_valid.shape:
        raise ValueError("export_source_valid must match the source timeline")
    return valid[representation.action_source_index] & valid[representation.action_target_index]


def _terminal_action(representation: ActionRepresentation, source_index: int) -> np.ndarray:
    """Encode a no-motion final action while retaining current wrist-frame fingertips."""

    blocks: list[np.ndarray] = [_IDENTITY_POSE_9D]
    for position_values, rotation_values in (
        (representation.hand_right_cam, representation.hand_right_cam_rotation),
        (representation.hand_left_cam, representation.hand_left_cam_rotation),
    ):
        positions = position_values[source_index].reshape(21, 3).astype(np.float64)
        source_rotation = Rotation.from_quat(
            rotation_values[source_index].reshape(21, 4)[0]
        ).as_matrix()
        aligned_rotation = source_rotation @ WRIST_FRAME_ALIGNMENT[:3, :3]
        fingertips = positions[list(FINGERTIP_JOINT_INDICES)]
        fingertips_wrist = (fingertips - positions[0]) @ aligned_rotation
        blocks.extend([_IDENTITY_POSE_9D, fingertips_wrist.reshape(15).astype(np.float32)])
    action = np.concatenate(blocks).astype(np.float32)
    if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
        raise ValueError("could not construct a finite terminal 57D action")
    return action


def _action_lookup(representation: ActionRepresentation) -> dict[int, np.ndarray]:
    return {
        int(source_index): action
        for source_index, action in zip(
            representation.action_source_index, representation.action, strict=True
        )
    }


def _source_state(representation: ActionRepresentation, source_index: int) -> dict[str, np.ndarray]:
    return {
        "camera_position": representation.camera_position[source_index],
        "camera_rotation": representation.camera_rotation[source_index],
        "hand_right_cam": representation.hand_right_cam[source_index],
        "hand_right_cam_rotation": representation.hand_right_cam_rotation[source_index],
        "hand_left_cam": representation.hand_left_cam[source_index],
        "hand_left_cam_rotation": representation.hand_left_cam_rotation[source_index],
    }


def _decoded_image_availability(
    reader: InferenceCaptureReader, capture_data: Any
) -> tuple[np.ndarray, np.ndarray]:
    complete = np.zeros(len(capture_data.timeline.timestamp_ns), dtype=bool)
    missing_counts = np.zeros(6, dtype=np.int64)
    for frame_index, frame_images in iter_synchronized_frames(reader, capture_data):
        present = np.array([camera_index in frame_images for camera_index in range(6)])
        complete[frame_index] = bool(present.all())
        missing_counts += ~present
    return complete, missing_counts


def _rgb_images(frame_images: Mapping[int, np.ndarray]) -> list[np.ndarray]:
    images: list[np.ndarray] = []
    for camera_index in range(6):
        if camera_index not in frame_images:
            raise RuntimeError(f"source frame is missing decoded camera{camera_index}")
        image = frame_images[camera_index]
        images.append(np.ascontiguousarray(image[..., ::-1]))
    return images


def _episode_records(
    synchronized_stream: Iterator[tuple[int, dict[int, np.ndarray]]],
    run: np.ndarray,
    representation: ActionRepresentation,
    action_by_source: Mapping[int, np.ndarray],
) -> Iterator[dict[str, Any]]:
    run_start, run_end = int(run[0]), int(run[-1])
    expected = run_start
    run_offset = 0
    for frame_index, frame_images in synchronized_stream:
        if frame_index < run_start:
            continue
        expected = int(run[run_offset])
        if frame_index < expected:
            continue
        if frame_index > expected:
            raise RuntimeError(
                f"synchronized image stream skipped requested source frame {expected}"
            )
        if frame_index != expected:
            raise RuntimeError(
                f"synchronized image stream yielded {frame_index}, expected {expected}"
            )
        action = (
            _terminal_action(representation, frame_index)
            if frame_index == run_end
            else action_by_source[frame_index]
        )
        yield {
            "action": action,
            "images": _rgb_images(frame_images),
            "state": _source_state(representation, frame_index),
        }
        run_offset += 1
        if frame_index == run_end:
            return
    raise RuntimeError(f"synchronized image stream ended before requested source frame {expected}")


def _lerobot_episodes(
    reader: InferenceCaptureReader,
    capture_data: Any,
    representation: ActionRepresentation,
    runs: Sequence[np.ndarray],
) -> Iterator[Iterator[dict[str, Any]]]:
    synchronized_stream = iter(iter_synchronized_frames(reader, capture_data))
    action_by_source = _action_lookup(representation)
    for run in runs:
        yield _episode_records(
            synchronized_stream,
            run,
            representation,
            action_by_source,
        )


def _save_action_arrays(
    path: Path, representation: ActionRepresentation, export_source_valid: np.ndarray
) -> None:
    export_action_mask = _export_action_mask(representation, export_source_valid)
    export_action_source = representation.action_source_index[export_action_mask]
    export_action_target = representation.action_target_index[export_action_mask]
    export_action_valid = np.zeros_like(representation.action_valid)
    export_action_valid[export_action_source] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            timestamp_ns=representation.timestamp_ns,
            transform_world_ego=representation.transform_world_ego,
            source_valid=representation.source_valid,
            export_source_valid=np.asarray(export_source_valid, dtype=bool),
            source_index=np.flatnonzero(export_source_valid).astype(np.int64),
            action=representation.action[export_action_mask],
            action_valid=export_action_valid,
            action_source_index=export_action_source,
            action_target_index=export_action_target,
            **representation.source_fields(),
        )
    temporary.replace(path)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _require_assets(detector: Path, hggt: Path, mano_dir: Path) -> None:
    for required in (detector, hggt, mano_dir / "MANO_RIGHT.pkl"):
        if not required.is_file():
            raise FileNotFoundError(f"required model asset is missing: {required}")


def _fps_argument(value: str) -> int | None:
    if value.lower() == "auto":
        return None
    try:
        fps = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("--fps must be 'auto' or a positive integer") from error
    if fps <= 0:
        raise argparse.ArgumentTypeError("--fps must be 'auto' or a positive integer")
    return fps


def _infer_vio_fps(capture_data: Any) -> int:
    timestamps = np.asarray([sample.timestamp_ns for sample in capture_data.vio], dtype=np.int64)
    deltas = np.diff(timestamps)
    deltas = deltas[deltas > 0]
    if not len(deltas):
        raise ValueError("cannot infer FPS from fewer than two distinct VIO poses")
    return max(1, int(round(1_000_000_000.0 / float(np.median(deltas)))))


def require_inference_cache(
    processed_mcap: Path,
    hand_output_root: Path,
    config: RecoveryConfig,
) -> None:
    """Require a complete, signature-matching cache before CPU-only export."""
    cache_root = hand_output_root / processed_mcap.stem
    manifest_path = cache_root / "cache_manifest.json"
    required = (
        cache_root / "detection_cache.npz",
        cache_root / "predictions.npz",
        manifest_path,
    )
    missing = [path for path in required if not path.is_file() or path.stat().st_size <= 0]
    if missing:
        raise RuntimeError(
            "export stage requires inference cache files; missing: "
            + ", ".join(str(path) for path in missing)
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"inference cache manifest is invalid: {manifest_path}: {error}"
        ) from error
    expected = stage_cache_keys(processed_mcap, config)
    mismatched = [
        stage for stage in ("detection", "predictions") if manifest.get(stage) != expected[stage]
    ]
    if mismatched:
        raise RuntimeError(
            "inference cache does not match the current input/config for stages: "
            + ", ".join(mismatched)
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_mcap", type=Path, help="One raw .mcap capture")
    parser.add_argument(
        "--stage",
        choices=("all", "inference", "export"),
        default="all",
        help="Run the full pipeline or one resumable stage (default: all)",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=Path("medias/outputs"),
        help="Pipeline output root (default: medias/outputs)",
    )
    parser.add_argument(
        "--input-has-vio",
        action="store_true",
        help="Skip Docker and treat input as an already processed *_ego_vio.mcap",
    )
    parser.add_argument(
        "--visualize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate six-camera hand-keypoint projection videos (default: enabled)",
    )
    parser.add_argument("--device", default="cuda:0", help="Hand inference device")
    parser.add_argument(
        "--fps",
        type=_fps_argument,
        default=15,
        help="Positive integer output FPS, or auto from VIO timestamps (default: 15)",
    )
    parser.add_argument(
        "--max-frame-gap-ms",
        type=float,
        default=100.0,
        help="Maximum acquisition gap between exported frames in milliseconds",
    )
    parser.add_argument("--main-camera", type=int, choices=range(6), default=2)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--store-images", action="store_true", help="Store images instead of MP4")
    parser.add_argument(
        "--overwrite-lerobot", action="store_true", help="Replace an existing LeRobot output"
    )
    parser.add_argument("--force", action="store_true", help="Recompute VIO and hand caches")
    parser.add_argument("--detector", type=Path, default=DETECTOR_WEIGHT)
    parser.add_argument("--hggt-checkpoint", type=Path, default=HGGT_WEIGHT)
    parser.add_argument("--mano-model-dir", type=Path, default=MANO_MODEL_DIR)
    parser.add_argument("--docker-image", default=DEFAULT_VIO_IMAGE)
    parser.add_argument("--docker-executable", default="docker")
    parser.add_argument("--docker-pipeline", default=DEFAULT_PIPELINE_SCRIPT)
    parser.add_argument(
        "--vio-gpus",
        default="all",
        help="Value for docker --gpus; use 'none' to omit the flag",
    )
    parser.add_argument(
        "--docker-user",
        default=VioConfig().docker_user,
        help="Container UID:GID; use 'none' to omit --user",
    )
    return parser


def run(
    args: argparse.Namespace,
    *,
    predictor: Any | None = None,
    mano_decoder: Any | None = None,
) -> dict[str, Any]:
    input_mcap = args.input_mcap.expanduser().resolve()
    if input_mcap.suffix.lower() != ".mcap" or not input_mcap.is_file():
        raise FileNotFoundError(f"input must be one existing .mcap file: {input_mcap}")
    _require_assets(args.detector, args.hggt_checkpoint, args.mano_model_dir)

    output_root = args.output_dir.expanduser().resolve()
    capture_root = output_root / _capture_stem(input_mcap)
    capture_root.mkdir(parents=True, exist_ok=True)
    vio_result = None
    if args.input_has_vio:
        processed_mcap = input_mcap
    elif args.stage == "export":
        if args.force:
            raise ValueError("--force cannot be combined with --stage export")
        processed_mcap = capture_root / "vio" / f"{input_mcap.stem}_ego_vio.mcap"
        if not processed_mcap.is_file() or processed_mcap.stat().st_size <= 0:
            raise RuntimeError(f"export stage requires a cached VIO MCAP: {processed_mcap}")
    else:
        vio_config = VioConfig(
            image=args.docker_image,
            pipeline_script=args.docker_pipeline,
            docker_executable=args.docker_executable,
            gpus=None if args.vio_gpus.lower() == "none" else args.vio_gpus,
            docker_user=None if args.docker_user.lower() == "none" else args.docker_user,
        )
        vio_result = preprocess_vio(input_mcap, output_root, config=vio_config, force=args.force)
        processed_mcap = vio_result.processed_path

    capture_probe = InferenceCaptureReader(processed_mcap).read()
    output_fps = _infer_vio_fps(capture_probe) if args.fps is None else args.fps
    max_frame_gap_ms = (
        1_500.0 / output_fps if args.max_frame_gap_ms is None else args.max_frame_gap_ms
    )
    if not np.isfinite(max_frame_gap_ms) or max_frame_gap_ms <= 0:
        raise ValueError("--max-frame-gap-ms must be finite and positive")

    device = _resolve_device(args.device)
    recovery_config = RecoveryConfig(
        detector=str(args.detector.resolve()),
        hggt_checkpoint=str(args.hggt_checkpoint.resolve()),
        mano_model_dir=str(args.mano_model_dir.resolve()),
        fps=float(output_fps),
        force=args.force,
        evaluate=False,
        visualize=args.visualize,
    )
    hand_output_root = capture_root / "hand_pose"
    if args.stage == "export":
        require_inference_cache(processed_mcap, hand_output_root, recovery_config)
    predictions, capture_data, detections = recover_capture(
        processed_mcap,
        hand_output_root,
        recovery_config,
        device=device,
        predictor=predictor,
        mano_decoder=mano_decoder,
    )
    hand_output_dir = hand_output_root / processed_mcap.stem
    if args.stage == "inference":
        summary = {
            "schema_version": 1,
            "stage": "inference",
            "input_mcap": str(input_mcap),
            "processed_mcap": str(processed_mcap),
            "vio_cached": None if vio_result is None else vio_result.cached,
            "device": device,
            "frame_count": int(len(predictions.timestamp_ns)),
            "valid_hand_frames": int(np.count_nonzero(predictions.valid)),
        }
        _write_json(capture_root / "inference_summary.json", summary)
        return summary
    if args.visualize:
        render_capture_videos(
            InferenceCaptureReader(processed_mcap),
            capture_data,
            detections,
            predictions,
            hand_output_dir,
            fps=float(output_fps),
        )

    representation = build_action_representation(
        capture_data,
        predictions,
        max_transition_delta_ns=int(round(max_frame_gap_ms * 1_000_000)),
    )
    decoded_complete, missing_counts = _decoded_image_availability(
        InferenceCaptureReader(processed_mcap), capture_data
    )
    export_source_valid = representation.source_valid & decoded_complete
    export_action_mask = _export_action_mask(representation, export_source_valid)
    runs = _valid_runs(representation, decoded_complete)
    if not runs:
        raise RuntimeError("capture has no pair of consecutive synchronized frames with both hands")
    action_path = hand_output_dir / "action_57d.npz"
    _save_action_arrays(action_path, representation, export_source_valid)

    lerobot_root = capture_root / "lerobot"
    export_lerobot_episodes(
        _lerobot_episodes(
            InferenceCaptureReader(processed_mcap),
            capture_data,
            representation,
            runs,
        ),
        lerobot_root,
        fps=output_fps,
        repo_id=args.repo_id,
        task=args.task,
        main_camera=args.main_camera,
        use_videos=not args.store_images,
        overwrite=args.overwrite_lerobot or args.force,
    )

    summary = {
        "schema_version": 1,
        "input_mcap": str(input_mcap),
        "processed_mcap": str(processed_mcap),
        "vio_cached": None if vio_result is None else vio_result.cached,
        "device": device,
        "visualize": bool(args.visualize),
        "fps": output_fps,
        "max_frame_gap_ms": max_frame_gap_ms,
        "ego_pose": "SO(3) midpoint of camera2/camera3 poses in VIO world space",
        "mano_root_position": "MANO joint 0 in VIO world space",
        "mano_root_rotation": "MANO global/root rotation in VIO world space",
        "action_layout": (
            "camera 9D, right wrist 9D, right fingertips 15D, left wrist 9D, left fingertips 15D"
        ),
        "pose_convention": "backward_framewise: inv(T_i) @ T_(i+1)",
        "source_frame_count": int(len(representation.timestamp_ns)),
        "valid_source_frame_count": int(representation.source_valid.sum()),
        "export_source_frame_count": int(export_source_valid.sum()),
        "transition_count": int(export_action_mask.sum()),
        "episode_count": len(runs),
        "episode_lengths": [int(len(run)) for run in runs],
        "missing_decoded_images_by_camera": missing_counts.tolist(),
        "action_57d": str(action_path),
        "lerobot": str(lerobot_root),
        "visualization": (
            [
                str(hand_output_dir / "reprojection_prediction.mp4"),
                str(hand_output_dir / "reprojection_compare_gt.mp4"),
            ]
            if args.visualize
            else []
        ),
        "recovery_config": asdict(recovery_config),
    }
    _write_json(capture_root / "pipeline_summary.json", summary)
    return summary
