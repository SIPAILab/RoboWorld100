"""End-to-end capture orchestration and output schema."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from .geometry import build_virtual_crop, compose_world_virtual, invert_rigid, transform_points
from .models import project_mano_joints_to_crops
from .optimization import (
    ViewConstraint,
    fit_world_hand_pose_from_crops,
    optimize_global_translation,
)
from .sync import nearest_unique_indices
from .tracking import BBoxSource, clean_bbox_sequence

SIDES = ("left", "right")
MASTER_PRIORITY = (2, 3, 1, 4, 0, 5)
CACHE_SCHEMA_VERSION = 5
DETECTION_CACHE_SCHEMA_VERSION = 4


@dataclass
class PredictionArrays:
    timestamp_ns: np.ndarray
    valid: np.ndarray
    view_mask: np.ndarray
    bbox_source: np.ndarray
    master_camera: np.ndarray
    global_transl: np.ndarray
    global_orient: np.ndarray
    hand_pose: np.ndarray
    betas: np.ndarray
    joints_3d: np.ndarray
    detection_confidence: np.ndarray
    reprojection_residual: np.ndarray
    valid_view_count: np.ndarray

    @classmethod
    def empty(cls, timestamp_ns: np.ndarray) -> "PredictionArrays":
        timestamps = np.asarray(timestamp_ns, dtype=np.int64)
        count = timestamps.size

        def nan(shape: tuple[int, ...]) -> np.ndarray:
            return np.full(shape, np.nan, dtype=np.float32)

        return cls(
            timestamp_ns=timestamps,
            valid=np.zeros((count, 2), dtype=bool),
            view_mask=np.zeros((count, 2, 6), dtype=bool),
            bbox_source=np.zeros((count, 2, 6), dtype=np.uint8),
            master_camera=np.full((count, 2), -1, dtype=np.int8),
            global_transl=nan((count, 2, 3)),
            global_orient=nan((count, 2, 1, 3, 3)),
            hand_pose=nan((count, 2, 15, 3, 3)),
            betas=nan((count, 2, 10)),
            joints_3d=nan((count, 2, 21, 3)),
            detection_confidence=nan((count, 2, 6)),
            reprojection_residual=nan((count, 2, 6)),
            valid_view_count=np.zeros((count, 2), dtype=np.uint8),
        )

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **self.__dict__)
        temporary.replace(destination)

    @classmethod
    def load(cls, path: str | Path) -> "PredictionArrays":
        with np.load(path) as data:
            return cls(**{name: data[name] for name in cls.__dataclass_fields__})


@dataclass(frozen=True)
class RecoveryConfig:
    detector: str
    hggt_checkpoint: str
    mano_model_dir: str
    confidence: float = 0.3
    sync_tolerance_ns: int = 1_000_000
    crop_size: int = 518
    crop_padding: float = 1.2
    max_bbox_gap: int = 2
    min_views: int = 2
    fps: float = 15.0
    force: bool = False
    evaluate: bool = True
    visualize: bool = True


@dataclass
class DetectionCache:
    timestamp_ns: np.ndarray
    raw_bbox: np.ndarray
    bbox: np.ndarray
    bbox_source: np.ndarray
    confidence: np.ndarray
    track_id: np.ndarray

    @classmethod
    def empty(cls, timestamp_ns: np.ndarray) -> "DetectionCache":
        count = len(timestamp_ns)
        return cls(
            np.asarray(timestamp_ns, dtype=np.int64),
            np.full((count, 2, 6, 4), np.nan, dtype=np.float32),
            np.full((count, 2, 6, 4), np.nan, dtype=np.float32),
            np.zeros((count, 2, 6), dtype=np.uint8),
            np.full((count, 2, 6), np.nan, dtype=np.float32),
            np.full((count, 2, 6), -1, dtype=np.int32),
        )

    def save(self, path: str | Path) -> None:
        _atomic_savez(path, self.__dict__)

    @classmethod
    def load(cls, path: str | Path) -> "DetectionCache":
        with np.load(path) as data:
            return cls(**{name: data[name] for name in cls.__dataclass_fields__})


@dataclass
class RawHGGTArrays:
    timestamp_ns: np.ndarray
    valid: np.ndarray
    view_mask: np.ndarray
    master_camera: np.ndarray
    hand_pose_axis_angle: np.ndarray
    betas: np.ndarray
    translation: np.ndarray
    joints: np.ndarray
    vertices: np.ndarray
    pose_encoding: np.ndarray

    @classmethod
    def empty(cls, timestamp_ns: np.ndarray) -> "RawHGGTArrays":
        count = len(timestamp_ns)

        def nan(shape: tuple[int, ...]) -> np.ndarray:
            return np.full(shape, np.nan, dtype=np.float32)

        return cls(
            np.asarray(timestamp_ns, dtype=np.int64),
            np.zeros((count, 2), dtype=bool),
            np.zeros((count, 2, 6), dtype=bool),
            np.full((count, 2), -1, dtype=np.int8),
            nan((count, 2, 48)),
            nan((count, 2, 10)),
            nan((count, 2, 3)),
            nan((count, 2, 21, 3)),
            nan((count, 2, 778, 3)),
            nan((count, 2, 6, 9)),
        )

    def save(self, path: str | Path) -> None:
        _atomic_savez(path, self.__dict__)

    @classmethod
    def load(cls, path: str | Path) -> "RawHGGTArrays":
        with np.load(path) as data:
            return cls(**{name: data[name] for name in cls.__dataclass_fields__})


def _atomic_savez(path: str | Path, arrays: dict[str, np.ndarray]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(destination)


def _uses_timeline(arrays: Any, timestamp_ns: np.ndarray) -> bool:
    return np.array_equal(
        np.asarray(arrays.timestamp_ns, dtype=np.int64),
        np.asarray(timestamp_ns, dtype=np.int64),
    )


def _repair_confidences(cache: DetectionCache, side: int, camera: int) -> None:
    sources = cache.bbox_source[:, side, camera]
    values = cache.confidence[:, side, camera]
    repaired = np.flatnonzero(sources == BBoxSource.REPAIRED)
    raw = np.flatnonzero(sources == BBoxSource.RAW)
    for index in repaired:
        before = raw[raw < index]
        after = raw[raw > index]
        if before.size and after.size:
            left, right = before[-1], after[0]
            weight = (index - left) / (right - left)
            values[index] = values[left] * (1.0 - weight) + values[right] * weight


def run_detection_stage(
    reader: Any,
    capture_data: Any,
    detector: Any,
    *,
    max_delta_ns: int = 1_000_000,
    max_gap: int = 2,
) -> DetectionCache:
    """Decode once, detect with isolated trackers, align, then repair short gaps."""
    anchors = capture_data.timeline.timestamp_ns
    selected_timestamps = [
        {
            int(capture_data.camera_samples[f"camera{camera_id}"][source_index])
            for source_index in capture_data.timeline.camera_indices[:, camera_id]
            if source_index >= 0
        }
        for camera_id in range(6)
    ]
    per_camera: list[list[tuple[int, tuple[Any, Any]]]] = [[] for _ in range(6)]
    for camera_id, timestamp_ns, bgr in reader.iter_decoded_images():
        if int(timestamp_ns) not in selected_timestamps[camera_id]:
            continue
        selected = detector.detect(f"camera{camera_id}", bgr)
        per_camera[camera_id].append((timestamp_ns, selected))
    cache = DetectionCache.empty(anchors)
    for camera_id, samples in enumerate(per_camera):
        timestamps = np.asarray([sample[0] for sample in samples], dtype=np.int64)
        matched = nearest_unique_indices(anchors, timestamps, max_delta_ns=max_delta_ns)
        for frame_index, sample_index in enumerate(matched):
            if sample_index < 0:
                continue
            for side, detection in enumerate(samples[int(sample_index)][1]):
                if detection is None:
                    continue
                cache.raw_bbox[frame_index, side, camera_id] = detection.xyxy
                cache.bbox[frame_index, side, camera_id] = detection.xyxy
                cache.bbox_source[frame_index, side, camera_id] = BBoxSource.RAW
                cache.confidence[frame_index, side, camera_id] = detection.confidence
                cache.track_id[frame_index, side, camera_id] = (
                    -1 if detection.track_id is None else detection.track_id
                )
        for side in range(2):
            boxes = [
                None if not np.isfinite(value).all() else value
                for value in cache.bbox[:, side, camera_id]
            ]
            cleaned, sources = clean_bbox_sequence(boxes, max_gap=max_gap)
            for frame_index, (box, source) in enumerate(zip(cleaned, sources)):
                if box is not None:
                    cache.bbox[frame_index, side, camera_id] = box
                cache.bbox_source[frame_index, side, camera_id] = source
            _repair_confidences(cache, side, camera_id)
    return cache


def iter_synchronized_frames(
    reader: Any,
    capture_data: Any,
) -> Iterator[tuple[int, dict[int, np.ndarray]]]:
    """Stream camera2-anchored frame bundles without caching the capture."""
    timeline = capture_data.timeline
    count = len(timeline.timestamp_ns)
    timestamp_to_anchor: list[dict[int, int]] = [dict() for _ in range(6)]
    for anchor_index in range(count):
        for camera_id in range(6):
            source_index = int(timeline.camera_indices[anchor_index, camera_id])
            if source_index >= 0:
                timestamp = int(capture_data.camera_samples[f"camera{camera_id}"][source_index])
                timestamp_to_anchor[camera_id][timestamp] = anchor_index
    pending: dict[int, dict[int, np.ndarray]] = {}
    latest = np.full(6, np.iinfo(np.int64).min, dtype=np.int64)
    next_anchor = 0
    for camera_id, timestamp_ns, image in reader.iter_decoded_images():
        latest[camera_id] = max(latest[camera_id], timestamp_ns)
        anchor_index = timestamp_to_anchor[camera_id].get(int(timestamp_ns))
        if anchor_index is not None:
            pending.setdefault(anchor_index, {})[camera_id] = image
        while next_anchor < count and np.all(
            latest > timeline.timestamp_ns[next_anchor] + 1_000_000
        ):
            yield next_anchor, pending.pop(next_anchor, {})
            next_anchor += 1
    while next_anchor < count:
        yield next_anchor, pending.pop(next_anchor, {})
        next_anchor += 1


def run_hggt_stage(
    reader: Any,
    capture_data: Any,
    detections: DetectionCache,
    predictor: Any,
    mano_decoder: Any,
    *,
    crop_size: int = 518,
    crop_padding: float = 1.2,
    min_views: int = 2,
) -> RawHGGTArrays:
    raw = RawHGGTArrays.empty(capture_data.timeline.timestamp_ns)
    for frame_index, frames in iter_synchronized_frames(reader, capture_data):
        for side in range(2):
            ordered = [
                camera_id
                for camera_id in MASTER_PRIORITY
                if camera_id in frames
                and np.isfinite(detections.bbox[frame_index, side, camera_id]).all()
            ]
            if len(ordered) < min_views:
                continue
            crops: list[np.ndarray] = []
            accepted: list[int] = []
            for camera_id in ordered:
                calibration = capture_data.calibrations[f"camera{camera_id}"]
                try:
                    crop = build_virtual_crop(
                        calibration.camera,
                        detections.bbox[frame_index, side, camera_id],
                        image_size=crop_size,
                        padding=crop_padding,
                    )
                except ValueError:
                    continue
                crops.append(crop.rectify(frames[camera_id]))
                accepted.append(camera_id)
            if len(crops) < min_views:
                continue
            result = predictor.predict(crops, left_hand=(side == 0))
            if result.pose_encoding is None or result.pose_encoding.shape != (
                len(accepted),
                9,
            ):
                continue
            decoded = mano_decoder.decode(
                result.hand_pose,
                result.betas,
                result.translation,
                left_hand=(side == 0),
            )
            raw.valid[frame_index, side] = True
            raw.view_mask[frame_index, side, accepted] = True
            raw.master_camera[frame_index, side] = accepted[0]
            raw.hand_pose_axis_angle[frame_index, side] = result.hand_pose
            raw.betas[frame_index, side] = result.betas
            raw.translation[frame_index, side] = result.translation
            raw.joints[frame_index, side] = decoded.joints
            raw.vertices[frame_index, side] = decoded.vertices
            raw.pose_encoding[frame_index, side, accepted] = result.pose_encoding
    return raw


def finalize_predictions(
    capture_data: Any,
    detections: DetectionCache,
    raw: RawHGGTArrays,
    mano_decoder: Any,
    *,
    crop_size: int = 518,
    crop_padding: float = 1.2,
) -> PredictionArrays:
    predictions = PredictionArrays.empty(capture_data.timeline.timestamp_ns)
    predictions.bbox_source[:] = detections.bbox_source
    predictions.detection_confidence[:] = detections.confidence
    fixed_shapes = np.full((2, 10), np.nan, dtype=np.float32)
    for side in range(2):
        confidence_values = detections.confidence[:, side]
        confidence_count = np.count_nonzero(np.isfinite(confidence_values), axis=1)
        confidence = np.full(len(confidence_values), np.nan, dtype=np.float64)
        np.divide(
            np.nansum(confidence_values, axis=1),
            confidence_count,
            out=confidence,
            where=confidence_count > 0,
        )
        quality = (
            raw.valid[:, side] & (raw.view_mask[:, side].sum(axis=1) >= 3) & (confidence >= 0.5)
        )
        fixed_shapes[side] = aggregate_hand_shape(raw.betas[:, side], quality)

    for frame_index in range(len(predictions.timestamp_ns)):
        vio_index = int(capture_data.timeline.vio_indices[frame_index])
        if vio_index < 0:
            continue
        transform_world_body = capture_data.vio[vio_index].transform_world_body
        transform_world_camera = [
            transform_world_body
            @ capture_data.calibrations[f"camera{camera_id}"].transform_body_camera
            for camera_id in range(6)
        ]
        for side in range(2):
            if not raw.valid[frame_index, side] or not np.isfinite(fixed_shapes[side]).all():
                continue
            view_ids = np.flatnonzero(raw.view_mask[frame_index, side]).tolist()
            master = int(raw.master_camera[frame_index, side])
            if len(view_ids) < 2 or master not in view_ids:
                continue
            master_calibration = capture_data.calibrations[f"camera{master}"]
            try:
                master_crop = build_virtual_crop(
                    master_calibration.camera,
                    detections.bbox[frame_index, side, master],
                    image_size=crop_size,
                    padding=crop_padding,
                )
            except ValueError:
                continue
            transform_world_master = compose_world_virtual(
                transform_world_body,
                master_calibration.transform_body_camera,
                master_crop.transform_camera_virtual,
            )
            decoded = mano_decoder.decode(
                raw.hand_pose_axis_angle[frame_index, side],
                fixed_shapes[side],
                np.zeros(3),
                left_hand=(side == 0),
            )
            ordered_views = [camera_id for camera_id in MASTER_PRIORITY if camera_id in view_ids]
            crops = []
            for camera_id in ordered_views:
                calibration = capture_data.calibrations[f"camera{camera_id}"]
                try:
                    crops.append(
                        build_virtual_crop(
                            calibration.camera,
                            detections.bbox[frame_index, side, camera_id],
                            image_size=crop_size,
                            padding=crop_padding,
                        )
                    )
                except ValueError:
                    crops = []
                    break

            fitted_world = None
            if crops:
                canonical_joints = raw.joints[frame_index, side].astype(np.float64).copy()
                if side == 0:
                    canonical_joints[:, 0] *= -1.0
                try:
                    crop_pixels, pixel_valid = project_mano_joints_to_crops(
                        canonical_joints,
                        raw.pose_encoding[frame_index, side, ordered_views],
                        image_size=crop_size,
                        left_hand=(side == 0),
                    )
                    fitted_world = fit_world_hand_pose_from_crops(
                        crop_pixels,
                        crops,
                        np.stack(
                            [transform_world_camera[camera_id] for camera_id in ordered_views]
                        ),
                        decoded.joints,
                        pixel_valid=pixel_valid,
                    )
                except (ValueError, np.linalg.LinAlgError):
                    fitted_world = None

            if fitted_world is not None and fitted_world.success:
                inlier_view_ids = [
                    camera_id
                    for camera_id, inlier in zip(ordered_views, fitted_world.inlier_views)
                    if inlier
                ]
                predictions.valid[frame_index, side] = True
                predictions.view_mask[frame_index, side, inlier_view_ids] = True
                predictions.master_camera[frame_index, side] = master
                predictions.valid_view_count[frame_index, side] = len(inlier_view_ids)
                predictions.global_transl[frame_index, side] = fitted_world.translation_world_hand
                predictions.global_orient[frame_index, side, 0] = (
                    fitted_world.rotation_world_hand @ decoded.global_orient
                )
                predictions.hand_pose[frame_index, side] = decoded.hand_pose
                predictions.betas[frame_index, side] = fixed_shapes[side]
                predictions.joints_3d[frame_index, side] = fitted_world.joints_world
                for camera_id, residual in zip(ordered_views, fitted_world.view_residuals):
                    predictions.reprojection_residual[frame_index, side, camera_id] = residual
                continue

            # Preserve coverage when the learned camera head is geometrically
            # degenerate by falling back to the detector-bbox translation fit.
            constraints: list[ViewConstraint] = []
            for camera_id in view_ids:
                calibration = capture_data.calibrations[f"camera{camera_id}"]
                transform_camera_master = (
                    invert_rigid(transform_world_camera[camera_id]) @ transform_world_master
                )
                constraints.append(
                    ViewConstraint(
                        calibration.camera,
                        transform_camera_master,
                        detections.bbox[frame_index, side, camera_id],
                        camera_id,
                        float(detections.confidence[frame_index, side, camera_id]),
                    )
                )
            initial = raw.translation[frame_index, side].astype(np.float64)
            if side == 0:
                initial[0] *= -1.0
            optimized = optimize_global_translation(decoded.vertices, constraints, initial=initial)
            if not optimized.success:
                continue
            joints_master = decoded.joints + optimized.translation
            joints_world = transform_points(transform_world_master, joints_master)
            translation_world = transform_points(
                transform_world_master, optimized.translation[None]
            )[0]
            world_global_orient = transform_world_master[:3, :3] @ decoded.global_orient
            predictions.valid[frame_index, side] = True
            predictions.view_mask[frame_index, side, view_ids] = True
            predictions.master_camera[frame_index, side] = master
            predictions.valid_view_count[frame_index, side] = len(view_ids)
            predictions.global_transl[frame_index, side] = translation_world
            predictions.global_orient[frame_index, side, 0] = world_global_orient
            predictions.hand_pose[frame_index, side] = decoded.hand_pose
            predictions.betas[frame_index, side] = fixed_shapes[side]
            predictions.joints_3d[frame_index, side] = joints_world
            per_view = np.sqrt(np.mean(optimized.view_residuals * optimized.view_residuals, axis=1))
            for constraint, residual in zip(constraints, per_view):
                predictions.reprojection_residual[frame_index, side, constraint.camera_id] = (
                    residual
                )
    return predictions


def aligned_ground_truth(
    anchors_ns: np.ndarray,
    ground_truth: dict[str, Sequence[Any]],
    *,
    max_delta_ns: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align evaluation-only GT to camera2 anchors."""
    count = len(anchors_ns)
    valid = np.zeros((count, 2), dtype=bool)
    joints = np.full((count, 2, 21, 3), np.nan, dtype=np.float32)
    wrist_orientation = np.full((count, 2, 3, 3), np.nan, dtype=np.float32)
    from .geometry import quaternion_xyzw_to_matrix

    for side, name in enumerate(SIDES):
        samples = list(ground_truth[name])
        timestamps = np.asarray([sample.timestamp_ns for sample in samples], dtype=np.int64)
        matches = nearest_unique_indices(
            np.asarray(anchors_ns, dtype=np.int64), timestamps, max_delta_ns=max_delta_ns
        )
        for frame_index, sample_index in enumerate(matches):
            if sample_index < 0:
                continue
            sample = samples[int(sample_index)]
            valid[frame_index, side] = sample.is_valid
            if sample.is_valid:
                joints[frame_index, side] = sample.joints_3d
                quat = sample.global_orientations_xyzw[0]
                # The recorded left wrist quaternion is a tracking-skeleton
                # frame that is not rigidly related to its own 21 GT joints,
                # so it is not comparable to a MANO root orientation.  Keep
                # it out of the rotation metric instead of fitting a GT-based
                # convention correction. Joint-position evaluation is valid
                # for both hands.
                if side == 1 and np.isfinite(quat).all() and np.linalg.norm(quat) > 1e-8:
                    wrist_orientation[frame_index, side] = quaternion_xyzw_to_matrix(quat)
    return valid, joints, wrist_orientation


def make_evaluation_input(
    capture: Path,
    capture_data: Any,
    predictions: PredictionArrays,
) -> dict[str, Any]:
    """Read GT only after inference and construct the array-only evaluator input."""
    from .mcap_io import GroundTruthReader

    ground_truth = GroundTruthReader(capture).read()
    gt_valid, gt_joints, gt_orientation = aligned_ground_truth(
        predictions.timestamp_ns, ground_truth
    )
    return {
        "pred_valid": predictions.valid,
        "pred_joints_3d": predictions.joints_3d,
        "gt_valid": gt_valid,
        "gt_joints_3d": gt_joints,
        "synchronized": capture_data.timeline.fully_synchronized,
        "pred_global_orient": predictions.global_orient,
        "gt_global_orient": gt_orientation,
    }


def render_capture_videos(
    reader: Any,
    capture_data: Any,
    detections: DetectionCache,
    predictions: PredictionArrays,
    output_dir: Path,
    *,
    ground_truth_joints: np.ndarray | None = None,
    relative_error: np.ndarray | None = None,
    fps: float = 30.0,
) -> None:
    from .optimization import projected_joint_in_bbox_ratio
    from .visualization import MP4Sink, render_mosaic_frame

    prediction_path = output_dir / "reprojection_prediction.mp4"
    compare_path = output_dir / "reprojection_compare_gt.mp4"
    with (
        MP4Sink(prediction_path, fps=fps) as prediction_sink,
        MP4Sink(compare_path, fps=fps) as compare_sink,
    ):
        for frame_index, frames in iter_synchronized_frames(reader, capture_data):
            if len(frames) != 6:
                # Complete videos preserve the timeline; missing camera decode is
                # shown as black instead of reusing a boundary image.
                base_shape = next(iter(frames.values())).shape if frames else (1300, 1600, 3)
                ordered_frames = [
                    frames.get(camera_id, np.zeros(base_shape, dtype=np.uint8))
                    for camera_id in range(6)
                ]
            else:
                ordered_frames = [frames[camera_id] for camera_id in range(6)]
            vio_index = int(capture_data.timeline.vio_indices[frame_index])
            if vio_index < 0:
                transforms = [np.eye(4) for _ in range(6)]
            else:
                world_body = capture_data.vio[vio_index].transform_world_body
                transforms = [
                    world_body
                    @ capture_data.calibrations[f"camera{camera_id}"].transform_body_camera
                    for camera_id in range(6)
                ]
            cameras = [
                capture_data.calibrations[f"camera{camera_id}"].camera for camera_id in range(6)
            ]
            ratios = np.full((2, 6), np.nan, dtype=np.float32)
            for side in range(2):
                if not predictions.valid[frame_index, side]:
                    continue
                for camera_id in range(6):
                    if not np.isfinite(detections.bbox[frame_index, side, camera_id]).all():
                        continue
                    constraint = ViewConstraint(
                        cameras[camera_id],
                        invert_rigid(transforms[camera_id]),
                        detections.bbox[frame_index, side, camera_id],
                        camera_id,
                    )
                    # Here the "master" space is world, so T_camera_master is
                    # exactly T_camera_world.
                    ratios[side, camera_id] = projected_joint_in_bbox_ratio(
                        predictions.joints_3d[frame_index, side], constraint
                    )
            kwargs = dict(
                raw_bboxes=detections.raw_bbox[frame_index],
                clean_bboxes=detections.bbox[frame_index],
                bbox_source=detections.bbox_source[frame_index],
                valid=predictions.valid[frame_index],
                view_counts=predictions.valid_view_count[frame_index],
                timestamp_ns=int(predictions.timestamp_ns[frame_index]),
                relative_error=None if relative_error is None else relative_error[frame_index],
                in_bbox_ratio=ratios,
            )
            prediction_sink.write(
                render_mosaic_frame(
                    ordered_frames,
                    cameras,
                    transforms,
                    predictions.joints_3d[frame_index],
                    **kwargs,
                )
            )
            compare_sink.write(
                render_mosaic_frame(
                    ordered_frames,
                    cameras,
                    transforms,
                    predictions.joints_3d[frame_index],
                    gt_joints_world=None
                    if ground_truth_joints is None
                    else ground_truth_joints[frame_index],
                    **kwargs,
                )
            )


def recover_capture(
    capture: str | Path,
    output_root: str | Path,
    config: RecoveryConfig,
    *,
    device: str,
    predictor: Any | None = None,
    mano_decoder: Any | None = None,
) -> tuple[PredictionArrays, Any, DetectionCache]:
    """Run/resume all inference stages for one capture (never reads GT)."""
    from .detector import SixCameraHandDetector
    from .mcap_io import InferenceCaptureReader
    from .models import HGGTPredictor, ManoDecoder

    source = Path(capture)
    output_dir = Path(output_root) / source.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    reader = InferenceCaptureReader(source)
    capture_data = reader.read(output_fps=config.fps)
    detection_path = output_dir / "detection_cache.npz"
    raw_path = output_dir / "raw_hggt.npz"
    prediction_path = output_dir / "predictions.npz"
    manifest_path = output_dir / "cache_manifest.json"
    keys = stage_cache_keys(source, config)
    try:
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    except (OSError, json.JSONDecodeError):
        manifest = {}

    detections = None
    if (
        detection_path.exists()
        and manifest.get("detection") == keys["detection"]
        and not config.force
    ):
        candidate = DetectionCache.load(detection_path)
        if _uses_timeline(candidate, capture_data.timeline.timestamp_ns):
            detections = candidate
    if detections is None:
        detector = SixCameraHandDetector(config.detector, conf=config.confidence, device=device)
        detections = run_detection_stage(
            reader,
            capture_data,
            detector,
            max_delta_ns=config.sync_tolerance_ns,
            max_gap=config.max_bbox_gap,
        )
        detections.save(detection_path)
        manifest = {"detection": keys["detection"]}
        _write_cache_manifest(manifest_path, manifest)

    predictions = None
    if (
        prediction_path.exists()
        and manifest.get("predictions") == keys["predictions"]
        and not config.force
    ):
        candidate = PredictionArrays.load(prediction_path)
        if _uses_timeline(candidate, capture_data.timeline.timestamp_ns):
            predictions = candidate
    if predictions is None:
        if mano_decoder is None:
            mano_decoder = ManoDecoder.from_model_directory(config.mano_model_dir, device=device)
        raw = None
        if raw_path.exists() and manifest.get("raw_hggt") == keys["raw_hggt"] and not config.force:
            candidate = RawHGGTArrays.load(raw_path)
            if _uses_timeline(candidate, capture_data.timeline.timestamp_ns):
                raw = candidate
        if raw is None:
            if predictor is None:
                predictor = HGGTPredictor.from_checkpoint(
                    config.hggt_checkpoint,
                    device=device,
                    image_size=config.crop_size,
                )
            raw = run_hggt_stage(
                reader,
                capture_data,
                detections,
                predictor,
                mano_decoder,
                crop_size=config.crop_size,
                crop_padding=config.crop_padding,
                min_views=config.min_views,
            )
            raw.save(raw_path)
            manifest["raw_hggt"] = keys["raw_hggt"]
            manifest.pop("predictions", None)
            _write_cache_manifest(manifest_path, manifest)
        predictions = finalize_predictions(
            capture_data,
            detections,
            raw,
            mano_decoder,
            crop_size=config.crop_size,
            crop_padding=config.crop_padding,
        )
        predictions.save(prediction_path)
        manifest["predictions"] = keys["predictions"]
        _write_cache_manifest(manifest_path, manifest)
    write_metadata(output_dir / "metadata.json", config, capture=source)
    return predictions, capture_data, detections


def aggregate_hand_shape(betas: np.ndarray, quality_mask: np.ndarray) -> np.ndarray:
    """Robustly fix one MANO shape per capture and side."""
    values = np.asarray(betas, dtype=np.float64)
    quality = np.asarray(quality_mask, dtype=bool)
    if values.ndim != 2 or values.shape[1] != 10 or quality.shape != (values.shape[0],):
        raise ValueError("betas must be [N,10] and quality_mask [N]")
    finite = np.isfinite(values).all(axis=1)
    selected = values[finite & quality]
    if selected.size == 0:
        selected = values[finite]
    if selected.size == 0:
        return np.full(10, np.nan, dtype=np.float32)
    center = np.median(selected, axis=0)
    deviation = np.median(np.abs(selected - center), axis=0)
    scale = np.maximum(1.4826 * deviation, 1e-6)
    keep = np.all(np.abs(selected - center) <= 4.0 * scale, axis=1)
    if np.any(keep):
        center = np.median(selected[keep], axis=0)
    return center.astype(np.float32)


def shard_captures(
    captures: Sequence[Path],
    devices: Sequence[int],
) -> dict[int, list[Path]]:
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("devices must be a non-empty unique sequence")
    # MCAP size is a useful, cheap proxy for decoded frame count.  Assign the
    # largest captures first to the currently lightest device so one worker
    # does not become the critical path merely because of input ordering.
    device_order = {device: index for index, device in enumerate(devices)}
    shards: dict[int, list[Path]] = {device: [] for device in devices}
    loads = {device: 0 for device in devices}
    weighted = sorted(
        ((Path(capture), Path(capture).stat().st_size) for capture in captures),
        key=lambda item: (-item[1], str(item[0])),
    )
    for capture, weight in weighted:
        device = min(devices, key=lambda candidate: (loads[candidate], device_order[candidate]))
        shards[device].append(capture)
        loads[device] += weight
    return shards


def write_metadata(path: str | Path, config: RecoveryConfig, *, capture: Path) -> None:
    payload: dict[str, Any] = {
        "capture": str(capture.resolve()),
        "units": "metres",
        "coordinate_system": "gt_vio_world",
        "vio_topic": "/robot0/vio/eef_pose",
        "rotation_representation": "3x3 row-major rotation matrix",
        "joint_order": [
            "wrist",
            *[
                f"{finger}{index}"
                for finger in ("thumb", "index", "middle", "ring", "pinky")
                for index in range(4)
            ],
        ],
        "transform_chain": "T_gt_vio_world_body @ T_body_camera",
        "global_pose_solver": (
            "HGGT crop-space joints -> Double-Sphere rays -> robust fixed-scale world SE(3); "
            "detector-bbox translation fallback"
        ),
        "ground_truth_used_for_inference": False,
        "left_gt_root_orientation_comparable": False,
        "parameters": asdict(config),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _sample_file_digest(path: Path, chunk_size: int = 1 << 20) -> str:
    hasher = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as stream:
        offsets = sorted({0, max(0, size // 2 - chunk_size // 2), max(0, size - chunk_size)})
        for offset in offsets:
            stream.seek(offset)
            hasher.update(offset.to_bytes(8, "little"))
            hasher.update(stream.read(chunk_size))
    return hasher.hexdigest()


def _file_signature(path: str | Path) -> dict[str, Any]:
    """Identify a file by content, independent of its checkout path and mtime."""
    resolved = Path(path).resolve()
    return {
        "size": resolved.stat().st_size,
        "sample_sha256": _sample_file_digest(resolved),
    }


def _digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def stage_cache_keys(capture: str | Path, config: RecoveryConfig) -> dict[str, str]:
    """Bind every reusable stage to its input, weights, and geometry parameters."""
    detection = _digest(
        {
            "cache_schema": DETECTION_CACHE_SCHEMA_VERSION,
            "stage_algorithm": "yolo-track-clean-v2",
            "capture": _file_signature(capture),
            "detector": _file_signature(config.detector),
            "confidence": config.confidence,
            "sync_tolerance_ns": config.sync_tolerance_ns,
            "max_bbox_gap": config.max_bbox_gap,
            "output_fps": config.fps,
        }
    )
    raw = _digest(
        {
            "cache_schema": CACHE_SCHEMA_VERSION,
            "stage_algorithm": "ds-crop-hggt-pose-encoding",
            "detection": detection,
            "hggt": _file_signature(config.hggt_checkpoint),
            "crop_size": config.crop_size,
            "crop_padding": config.crop_padding,
            "min_views": config.min_views,
        }
    )
    final = _digest(
        {
            "cache_schema": CACHE_SCHEMA_VERSION,
            "stage_algorithm": "fixed-shape-world-se3",
            "raw": raw,
            "mano": _file_signature(Path(config.mano_model_dir) / "MANO_RIGHT.pkl"),
        }
    )
    return {"detection": detection, "raw_hggt": raw, "predictions": final}


def _write_cache_manifest(path: Path, manifest: dict[str, str]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
