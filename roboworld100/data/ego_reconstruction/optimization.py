"""Calibration-only global translation refinement from multiview detections."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np

from .geometry import DoubleSphereCamera, VirtualCrop, invert_rigid, transform_points


@dataclass(frozen=True)
class ViewConstraint:
    camera: DoubleSphereCamera
    transform_camera_master: np.ndarray
    bbox_xyxy: np.ndarray
    camera_id: int
    confidence: float = 1.0


@dataclass(frozen=True)
class TranslationOptimizationResult:
    translation: np.ndarray
    rms_pixels: float
    success: bool
    view_residuals: np.ndarray


@dataclass(frozen=True)
class WorldHandPoseResult:
    """Fixed-scale local-MANO pose fitted in VIO/world coordinates."""

    joints_world: np.ndarray
    rotation_world_hand: np.ndarray
    translation_world_hand: np.ndarray
    view_residuals: np.ndarray
    inlier_views: np.ndarray
    success: bool


def _failed_world_hand_pose(view_count: int) -> WorldHandPoseResult:
    return WorldHandPoseResult(
        joints_world=np.full((21, 3), np.nan, dtype=np.float64),
        rotation_world_hand=np.full((3, 3), np.nan, dtype=np.float64),
        translation_world_hand=np.full(3, np.nan, dtype=np.float64),
        view_residuals=np.full(view_count, np.nan, dtype=np.float64),
        inlier_views=np.zeros(view_count, dtype=bool),
        success=False,
    )


def _crop_observations_to_world_rays(
    crop_pixels: np.ndarray,
    pixel_valid: np.ndarray,
    crops: Sequence[VirtualCrop],
    transforms_world_camera: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    view_count, joint_count = crop_pixels.shape[:2]
    origins = transforms_world_camera[:, :3, 3].copy()
    directions = np.full((view_count, joint_count, 3), np.nan, dtype=np.float64)
    valid = pixel_valid.copy()
    for view, crop in enumerate(crops):
        inside_crop = (
            (crop_pixels[view, :, 0] >= 0.0)
            & (crop_pixels[view, :, 0] < crop.image_size)
            & (crop_pixels[view, :, 1] >= 0.0)
            & (crop_pixels[view, :, 1] < crop.image_size)
        )
        raw_pixels, crop_valid = crop.crop_pixels_to_raw(crop_pixels[view])
        rays_camera, ray_valid = crop.source.unproject(raw_pixels)
        valid[view] &= inside_crop & crop_valid & ray_valid & crop.source.in_image(raw_pixels)
        rays_world = rays_camera @ transforms_world_camera[view, :3, :3].T
        norms = np.linalg.norm(rays_world, axis=-1)
        valid[view] &= np.isfinite(norms) & (norms > 1e-12)
        directions[view] = rays_world / np.maximum(norms[:, None], 1e-12)
    return origins, directions, valid


def _triangulate_ray_subset(
    origins: np.ndarray,
    directions: np.ndarray,
    valid: np.ndarray,
    views: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    joint_count = directions.shape[1]
    joints = np.full((joint_count, 3), np.nan, dtype=np.float64)
    joint_valid = np.zeros(joint_count, dtype=bool)
    identity = np.eye(3, dtype=np.float64)
    for joint in range(joint_count):
        selected = [view for view in views if valid[view, joint]]
        if len(selected) < 2:
            continue
        lhs = np.zeros((3, 3), dtype=np.float64)
        rhs = np.zeros(3, dtype=np.float64)
        for view in selected:
            direction = directions[view, joint]
            projector = identity - np.outer(direction, direction)
            lhs += projector
            rhs += projector @ origins[view]
        if np.linalg.matrix_rank(lhs, tol=1e-10) < 3 or np.linalg.cond(lhs) > 1e10:
            continue
        joints[joint] = np.linalg.solve(lhs, rhs)
        joint_valid[joint] = True
    return joints, joint_valid


def _fit_fixed_scale_rigid(
    local_joints: np.ndarray,
    world_joints: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    if np.count_nonzero(valid) < 3:
        return None
    local = local_joints[valid]
    world = world_joints[valid]
    local_center = local.mean(axis=0)
    world_center = world.mean(axis=0)
    u, _, vt = np.linalg.svd((local - local_center).T @ (world - world_center))
    correction = np.ones(3)
    if np.linalg.det(u @ vt) < 0.0:
        correction[-1] = -1.0
    row_rotation = (u * correction) @ vt
    rotation_world_hand = row_rotation.T
    translation_world_hand = world_center - local_center @ row_rotation
    return rotation_world_hand, translation_world_hand


def _project_world_joints_to_crops(
    joints_world: np.ndarray,
    crops: Sequence[VirtualCrop],
    transforms_world_camera: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pixels = np.full((len(crops), len(joints_world), 2), np.nan, dtype=np.float64)
    valid = np.zeros((len(crops), len(joints_world)), dtype=bool)
    for view, crop in enumerate(crops):
        transform = transforms_world_camera[view]
        points_camera = (joints_world - transform[:3, 3]) @ transform[:3, :3]
        points_virtual = points_camera @ crop.rotation_camera_virtual
        z = points_virtual[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels[view, :, 0] = (
                crop.intrinsic[0, 0] * points_virtual[:, 0] / z + crop.intrinsic[0, 2]
            )
            pixels[view, :, 1] = (
                crop.intrinsic[1, 1] * points_virtual[:, 1] / z + crop.intrinsic[1, 2]
            )
        valid[view] = (z > 1e-8) & np.isfinite(pixels[view]).all(axis=-1)
    return pixels, valid


def _per_view_reprojection_residuals(
    joints_world: np.ndarray,
    observed_pixels: np.ndarray,
    observed_valid: np.ndarray,
    crops: Sequence[VirtualCrop],
    transforms_world_camera: np.ndarray,
) -> np.ndarray:
    predicted, predicted_valid = _project_world_joints_to_crops(
        joints_world, crops, transforms_world_camera
    )
    residuals = np.full(len(crops), np.nan, dtype=np.float64)
    for view in range(len(crops)):
        compared = observed_valid[view] & predicted_valid[view]
        if np.count_nonzero(compared) < 3:
            continue
        delta = predicted[view, compared] - observed_pixels[view, compared]
        residuals[view] = np.sqrt(np.mean(delta * delta))
    return residuals


def fit_world_hand_pose_from_crops(
    crop_pixels: np.ndarray,
    crops: Sequence[VirtualCrop],
    transforms_world_camera: np.ndarray,
    local_mano_joints: np.ndarray,
    *,
    pixel_valid: np.ndarray | None = None,
    outlier_threshold_px: float = 20.0,
) -> WorldHandPoseResult:
    """Recover a metric fixed-scale MANO pose using calibrated crop rays.

    Candidate poses are initialized by triangulating every usable view pair.
    The candidate supported by the most whole-view inliers is then refined by
    robust SE(3) reprojection while MANO scale and articulation remain fixed.
    ``transforms_world_camera`` must map physical camera coordinates into the
    target VIO/world frame.
    """
    pixels = np.asarray(crop_pixels, dtype=np.float64)
    local = np.asarray(local_mano_joints, dtype=np.float64)
    transforms = np.asarray(transforms_world_camera, dtype=np.float64)
    view_count = len(crops)
    if view_count < 2:
        raise ValueError("at least two views are required")
    if pixels.shape != (view_count, 21, 2):
        raise ValueError(f"crop_pixels must have shape ({view_count}, 21, 2), got {pixels.shape}")
    if local.shape != (21, 3) or not np.isfinite(local).all():
        raise ValueError("local_mano_joints must be finite with shape (21, 3)")
    if transforms.shape != (view_count, 4, 4) or not np.isfinite(transforms).all():
        raise ValueError(f"transforms_world_camera must have shape ({view_count}, 4, 4)")
    if not np.allclose(transforms[:, 3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-8):
        raise ValueError("transforms_world_camera must be homogeneous rigid transforms")
    if not np.isfinite(outlier_threshold_px) or outlier_threshold_px <= 0.0:
        raise ValueError("outlier_threshold_px must be positive and finite")
    if any(not isinstance(crop, VirtualCrop) for crop in crops):
        raise TypeError("crops must contain VirtualCrop instances")
    if pixel_valid is None:
        observed_valid = np.isfinite(pixels).all(axis=-1)
    else:
        observed_valid = np.asarray(pixel_valid, dtype=bool).copy()
        if observed_valid.shape != (view_count, 21):
            raise ValueError(f"pixel_valid must have shape ({view_count}, 21)")
        observed_valid &= np.isfinite(pixels).all(axis=-1)

    origins, directions, ray_valid = _crop_observations_to_world_rays(
        pixels, observed_valid, crops, transforms
    )
    usable_views = np.flatnonzero(np.count_nonzero(ray_valid, axis=1) >= 3)
    if len(usable_views) < 2:
        return _failed_world_hand_pose(view_count)

    best: tuple[int, float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for pair in combinations(usable_views.tolist(), 2):
        triangulated, triangulated_valid = _triangulate_ray_subset(
            origins, directions, ray_valid, pair
        )
        rigid = _fit_fixed_scale_rigid(local, triangulated, triangulated_valid)
        if rigid is None:
            continue
        rotation, translation = rigid
        world = local @ rotation.T + translation
        residuals = _per_view_reprojection_residuals(world, pixels, ray_valid, crops, transforms)
        inliers = np.isfinite(residuals) & (residuals <= outlier_threshold_px)
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count < 2:
            continue
        score = float(np.median(residuals[inliers]))
        candidate = (inlier_count, score, rotation, translation, inliers)
        if best is None or (-candidate[0], candidate[1]) < (-best[0], best[1]):
            best = candidate
    if best is None:
        return _failed_world_hand_pose(view_count)

    _, _, initial_rotation, initial_translation, inlier_views = best

    def refine(
        rotation: np.ndarray, translation: np.ndarray, selected_views: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, object]:
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        selected = np.flatnonzero(selected_views)
        start = np.r_[Rotation.from_matrix(rotation).as_rotvec(), translation]

        def residual(parameters: np.ndarray) -> np.ndarray:
            current_rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
            current_world = local @ current_rotation.T + parameters[3:]
            predicted, prediction_valid = _project_world_joints_to_crops(
                current_world, crops, transforms
            )
            values: list[np.ndarray] = []
            for view in selected:
                mask = ray_valid[view]
                delta = predicted[view, mask] - pixels[view, mask]
                delta[~prediction_valid[view, mask]] = 1000.0
                values.append(delta.reshape(-1))
            return np.concatenate(values)

        fitted = least_squares(
            residual,
            start,
            loss="huber",
            f_scale=4.0,
            max_nfev=200,
        )
        return Rotation.from_rotvec(fitted.x[:3]).as_matrix(), fitted.x[3:], fitted

    rotation, translation, fitted = refine(initial_rotation, initial_translation, inlier_views)
    world_joints = local @ rotation.T + translation
    view_residuals = _per_view_reprojection_residuals(
        world_joints, pixels, ray_valid, crops, transforms
    )
    refined_inliers = np.isfinite(view_residuals) & (view_residuals <= outlier_threshold_px)
    if np.count_nonzero(refined_inliers) >= 2 and not np.array_equal(refined_inliers, inlier_views):
        rotation, translation, fitted = refine(rotation, translation, refined_inliers)
        world_joints = local @ rotation.T + translation
        view_residuals = _per_view_reprojection_residuals(
            world_joints, pixels, ray_valid, crops, transforms
        )
        refined_inliers = np.isfinite(view_residuals) & (view_residuals <= outlier_threshold_px)

    success = bool(
        fitted.success
        and np.count_nonzero(refined_inliers) >= 2
        and np.isfinite(world_joints).all()
        and np.isfinite(rotation).all()
        and np.isfinite(translation).all()
    )
    return WorldHandPoseResult(
        joints_world=world_joints,
        rotation_world_hand=rotation,
        translation_world_hand=translation,
        view_residuals=view_residuals,
        inlier_views=refined_inliers,
        success=success,
    )


def _mesh_bbox(constraint: ViewConstraint, vertices_master: np.ndarray) -> np.ndarray | None:
    camera_points = transform_points(constraint.transform_camera_master, vertices_master)
    pixels, valid = constraint.camera.project(camera_points)
    valid &= constraint.camera.in_image(pixels)
    if np.count_nonzero(valid) < max(4, vertices_master.shape[0] // 5):
        return None
    visible = pixels[valid]
    return np.r_[visible.min(axis=0), visible.max(axis=0)]


def triangulate_bbox_centers(constraints: list[ViewConstraint]) -> np.ndarray:
    """Triangulate detection-center rays into the master virtual frame."""
    lhs = np.zeros((3, 3), dtype=np.float64)
    rhs = np.zeros(3, dtype=np.float64)
    identity = np.eye(3)
    for constraint in constraints:
        bbox = np.asarray(constraint.bbox_xyxy, dtype=np.float64)
        center = (bbox[:2] + bbox[2:]) * 0.5
        ray_camera, valid = constraint.camera.unproject(center)
        if not bool(valid):
            continue
        camera_master = invert_rigid(constraint.transform_camera_master)
        origin = camera_master[:3, 3]
        direction = camera_master[:3, :3] @ ray_camera
        direction /= np.linalg.norm(direction)
        projector = identity - np.outer(direction, direction)
        weight = max(float(constraint.confidence), 0.05)
        lhs += weight * projector
        rhs += weight * projector @ origin
    if np.linalg.matrix_rank(lhs) < 3:
        return np.array([0.0, 0.0, 0.6], dtype=np.float64)
    return np.linalg.solve(lhs, rhs)


def optimize_global_translation(
    local_vertices_master: np.ndarray,
    constraints: list[ViewConstraint],
    *,
    initial: np.ndarray | None = None,
) -> TranslationOptimizationResult:
    """Optimize translation only; pose, shape, and local vertices stay fixed."""
    vertices = np.asarray(local_vertices_master, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("local_vertices_master must be [V,3]")
    if len(constraints) < 2:
        raise ValueError("translation refinement requires at least two views")
    start = (
        triangulate_bbox_centers(constraints)
        if initial is None
        else np.asarray(initial, dtype=np.float64).reshape(3)
    )
    start = np.clip(start, [-3.0, -3.0, 0.031], [3.0, 3.0, 4.0])

    def residual(translation: np.ndarray) -> np.ndarray:
        translated = vertices + translation
        values: list[np.ndarray] = []
        for constraint in constraints:
            predicted = _mesh_bbox(constraint, translated)
            if predicted is None:
                values.append(np.full(4, 500.0))
                continue
            confidence_weight = np.sqrt(max(float(constraint.confidence), 0.05))
            values.append((predicted - np.asarray(constraint.bbox_xyxy)) * confidence_weight)
        return np.concatenate(values)

    from scipy.optimize import least_squares

    fitted = least_squares(
        residual,
        start,
        bounds=([-3.0, -3.0, 0.03], [3.0, 3.0, 4.0]),
        loss="soft_l1",
        f_scale=10.0,
        max_nfev=100,
    )
    raw_residual = residual(fitted.x).reshape(len(constraints), 4)
    return TranslationOptimizationResult(
        translation=fitted.x.astype(np.float64),
        rms_pixels=float(np.sqrt(np.mean(raw_residual * raw_residual))),
        success=bool(fitted.success and np.isfinite(fitted.x).all()),
        view_residuals=raw_residual,
    )


def projected_joint_in_bbox_ratio(
    joints_master: np.ndarray,
    constraint: ViewConstraint,
) -> float:
    camera_points = transform_points(constraint.transform_camera_master, joints_master)
    pixels, valid = constraint.camera.project(camera_points)
    bbox = np.asarray(constraint.bbox_xyxy)
    inside = (
        valid
        & (pixels[:, 0] >= bbox[0])
        & (pixels[:, 0] <= bbox[2])
        & (pixels[:, 1] >= bbox[1])
        & (pixels[:, 1] <= bbox[3])
    )
    return float(np.count_nonzero(inside) / joints_master.shape[0])
