"""Run the six-camera MCAP-to-LeRobot pipeline."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..ego_segments import transition_runs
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
    _atomic_savez,
    iter_synchronized_frames,
    recover_capture,
    render_capture_videos,
)
from .vio import DEFAULT_VIO_IMAGE, VioConfig, preprocess_vio

_IDENTITY_POSE_9D = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)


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
    if len(frame_images) != 6:
        raise RuntimeError("source frame is missing a decoded camera")
    return [np.ascontiguousarray(frame_images[i][..., ::-1]) for i in range(6)]


def _episode_records(
    synchronized_stream: Iterator[tuple[int, dict[int, np.ndarray]]],
    run: np.ndarray,
    representation: ActionRepresentation,
    action_by_source: Mapping[int, np.ndarray],
) -> Iterator[dict[str, Any]]:
    for expected in run:
        for index, images in synchronized_stream:
            if index >= expected:
                break
        else:
            raise RuntimeError(f"image stream ended before source frame {expected}")
        if index != expected:
            raise RuntimeError(f"image stream skipped requested source frame {expected}")
        action = (
            _terminal_action(representation, index) if index == run[-1] else action_by_source[index]
        )
        yield {
            "action": action,
            "images": _rgb_images(images),
            **{key: values[index] for key, values in representation.source_fields().items()},
        }


def _lerobot_episodes(
    reader: InferenceCaptureReader,
    capture_data: Any,
    representation: ActionRepresentation,
    runs: Sequence[np.ndarray],
) -> Iterator[Iterator[dict[str, Any]]]:
    synchronized_stream = iter(iter_synchronized_frames(reader, capture_data))
    actions = dict(zip(representation.action_source_index, representation.action, strict=True))
    for run in runs:
        yield _episode_records(synchronized_stream, run, representation, actions)


def _save_action_arrays(path, representation, valid):
    src, dst = representation.action_source_index, representation.action_target_index
    keep = valid[src] & valid[dst]
    src, dst = src[keep], dst[keep]
    if not len(src):
        raise RuntimeError("capture has no pair of consecutive synchronized frames with both hands")
    action_valid = np.zeros_like(representation.action_valid)
    action_valid[src] = True
    _atomic_savez(
        path,
        dict(
            timestamp_ns=representation.timestamp_ns,
            transform_world_ego=representation.transform_world_ego,
            source_valid=representation.source_valid,
            export_source_valid=valid,
            source_index=np.flatnonzero(valid),
            action=representation.action[keep],
            action_valid=action_valid,
            action_source_index=src,
            action_target_index=dst,
            **representation.source_fields(),
        ),
    )
    return transition_runs(src, dst)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def _require_assets(detector: Path, hggt: Path, mano_dir: Path) -> None:
    for required in (detector, hggt, mano_dir / "MANO_RIGHT.pkl"):
        if not required.is_file():
            raise FileNotFoundError(f"required model asset is missing: {required}")


def run(
    input_mcap: Path,
    output_dir: Path,
    *,
    input_has_vio=False,
    docker_image=DEFAULT_VIO_IMAGE,
    device="cuda:0",
    visualize=True,
    detector=DETECTOR_WEIGHT,
    hggt_checkpoint=HGGT_WEIGHT,
    mano_model_dir=MANO_MODEL_DIR,
    predictor=None,
    mano_decoder=None,
) -> dict[str, Any]:
    """Reconstruct one capture and export synchronized 15 Hz episodes."""
    input_mcap = Path(input_mcap).expanduser().resolve()
    detector, hggt_checkpoint, mano_model_dir = (
        Path(p).expanduser() for p in (detector, hggt_checkpoint, mano_model_dir)
    )
    if input_mcap.suffix.lower() != ".mcap" or not input_mcap.is_file():
        raise FileNotFoundError(f"input must be one existing .mcap file: {input_mcap}")
    _require_assets(detector, hggt_checkpoint, mano_model_dir)

    output_root = Path(output_dir).expanduser().resolve()
    capture_root = output_root / input_mcap.stem.removesuffix("_ego_vio")
    capture_root.mkdir(parents=True, exist_ok=True)
    vio_result = None
    if input_has_vio:
        processed_mcap = input_mcap
    else:
        vio_result = preprocess_vio(input_mcap, output_root, config=VioConfig(image=docker_image))
        processed_mcap = vio_result.mcap_path
    device = _resolve_device(device)
    recovery_config = RecoveryConfig(
        detector=str(detector.resolve()),
        hggt_checkpoint=str(hggt_checkpoint.resolve()),
        mano_model_dir=str(mano_model_dir.resolve()),
        evaluate=False,
        visualize=visualize,
    )
    hand_output_root = capture_root / "hand_pose"
    predictions, capture_data, detections = recover_capture(
        processed_mcap,
        hand_output_root,
        recovery_config,
        device=device,
        predictor=predictor,
        mano_decoder=mano_decoder,
    )
    hand_output_dir = hand_output_root / processed_mcap.stem
    reader = InferenceCaptureReader(processed_mcap)
    if visualize:
        render_capture_videos(
            reader,
            capture_data,
            detections,
            predictions,
            hand_output_dir,
            fps=recovery_config.fps,
        )

    representation = build_action_representation(
        capture_data,
        predictions,
        max_transition_delta_ns=100_000_000,
    )
    decoded_complete, missing_counts = _decoded_image_availability(reader, capture_data)
    export_source_valid = representation.source_valid & decoded_complete
    action_path = hand_output_dir / "action_57d.npz"
    runs = _save_action_arrays(action_path, representation, export_source_valid)
    lerobot_root = capture_root / "lerobot"
    export_lerobot_episodes(
        _lerobot_episodes(reader, capture_data, representation, runs),
        lerobot_root,
        fps=recovery_config.fps,
    )
    summary = {
        "schema_version": 1,
        "input_mcap": str(input_mcap),
        "processed_mcap": str(processed_mcap),
        "vio_cached": None if vio_result is None else vio_result.cached,
        "device": device,
        "visualize": bool(visualize),
        "fps": int(recovery_config.fps),
        "max_frame_gap_ms": 100.0,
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
        "transition_count": sum(len(run) - 1 for run in runs),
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
            if visualize
            else []
        ),
        "recovery_config": asdict(recovery_config),
    }
    _write_json(capture_root / "pipeline_summary.json", summary)
    return summary
