"""NumPy construction of the Cosmos bimanual 57D action representation.

The source hand arrays use the ego-camera frame and the side order used by
``PredictionArrays``: left (0), right (1).  The public adapter deliberately
uses duck typing so importing this module does not pull in the inference
pipeline or any GPU dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

NUM_HAND_JOINTS = 21
FINGERTIP_JOINT_INDICES = (4, 8, 12, 16, 20)
LEFT_HAND_INDEX = 0
RIGHT_HAND_INDEX = 1
ACTION_DIM = 57

CAMERA_POSITION_KEY = "observation.state.camera_position"
CAMERA_ROTATION_KEY = "observation.state.camera_rotation"
HAND_RIGHT_POSITION_KEY = "observation.state.hand_right_cam"
HAND_RIGHT_ROTATION_KEY = "observation.state.hand_right_cam_rotation"
HAND_LEFT_POSITION_KEY = "observation.state.hand_left_cam"
HAND_LEFT_ROTATION_KEY = "observation.state.hand_left_cam_rotation"

# Cosmos right-multiplies the source wrist pose by this transform.  Source
# wrist quaternions below therefore include its inverse so that the aligned
# wrist frame is exactly the MANO global/root frame.
WRIST_FRAME_ALIGNMENT = np.eye(4, dtype=np.float64)
WRIST_FRAME_ALIGNMENT[:3, :3] = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

_ROTATION_ATOL = 1e-5


@dataclass(frozen=True)
class ActionRepresentation:
    """Timeline source columns and valid consecutive 57D transitions.

    Source columns retain the complete input timeline. ``source_valid`` marks
    rows safe to export, while ``source_index`` maps those rows back to the
    original timeline. ``action`` is compact: row ``k`` describes the
    transition from ``action_source_index[k]`` to ``action_target_index[k]``,
    the next valid sampled frame within the configured time-gap limit.
    ``action_valid`` marks each original timeline index that starts one of
    those transitions and is useful for diagnostics.
    """

    timestamp_ns: np.ndarray
    transform_world_ego: np.ndarray
    camera_position: np.ndarray
    camera_rotation: np.ndarray
    hand_right_cam: np.ndarray
    hand_right_cam_rotation: np.ndarray
    hand_left_cam: np.ndarray
    hand_left_cam_rotation: np.ndarray
    source_valid: np.ndarray
    source_index: np.ndarray
    action: np.ndarray
    action_valid: np.ndarray
    action_source_index: np.ndarray
    action_target_index: np.ndarray

    @property
    def action_timestamp_ns(self) -> np.ndarray:
        return self.timestamp_ns[self.action_source_index]

    def source_fields(self, *, valid_only: bool = False) -> Mapping[str, np.ndarray]:
        """Return LeRobot/Cosmos source keys, optionally compacted to valid rows."""
        index: slice | np.ndarray = self.source_index if valid_only else slice(None)
        return {
            CAMERA_POSITION_KEY: self.camera_position[index],
            CAMERA_ROTATION_KEY: self.camera_rotation[index],
            HAND_RIGHT_POSITION_KEY: self.hand_right_cam[index],
            HAND_RIGHT_ROTATION_KEY: self.hand_right_cam_rotation[index],
            HAND_LEFT_POSITION_KEY: self.hand_left_cam[index],
            HAND_LEFT_ROTATION_KEY: self.hand_left_cam_rotation[index],
        }


def _validate_rotation_matrices(rotations: np.ndarray, name: str) -> None:
    matrices = np.asarray(rotations, dtype=np.float64)
    if matrices.shape[-2:] != (3, 3):
        raise ValueError(f"{name} must end in shape (3, 3), got {matrices.shape}")
    if not np.isfinite(matrices).all():
        raise ValueError(f"{name} must contain only finite values")
    flat = matrices.reshape(-1, 3, 3)
    products = np.swapaxes(flat, 1, 2) @ flat
    if not np.allclose(products, np.eye(3), atol=_ROTATION_ATOL, rtol=0.0):
        raise ValueError(f"{name} must contain orthonormal rotation matrices")
    if not np.allclose(np.linalg.det(flat), 1.0, atol=_ROTATION_ATOL, rtol=0.0):
        raise ValueError(f"{name} must contain proper rotations with determinant +1")


def _validate_rigid_transforms(transforms: np.ndarray, name: str) -> None:
    matrices = np.asarray(transforms, dtype=np.float64)
    if matrices.ndim < 2 or matrices.shape[-2:] != (4, 4):
        raise ValueError(f"{name} must end in shape (4, 4), got {matrices.shape}")
    if not np.isfinite(matrices).all():
        raise ValueError(f"{name} must contain only finite values")
    expected = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), matrices.shape[:-2] + (4,))
    if not np.allclose(matrices[..., 3, :], expected, atol=_ROTATION_ATOL, rtol=0.0):
        raise ValueError(f"{name} must contain homogeneous rigid transforms")
    _validate_rotation_matrices(matrices[..., :3, :3], f"{name} rotations")


def _matrix_to_quaternion_xyzw(matrix: np.ndarray) -> np.ndarray:
    """Convert one SO(3) matrix to a normalized xyzw quaternion."""
    rotation = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        quat = np.array(
            [
                (rotation[2, 1] - rotation[1, 2]) / scale,
                (rotation[0, 2] - rotation[2, 0]) / scale,
                (rotation[1, 0] - rotation[0, 1]) / scale,
                0.25 * scale,
            ]
        )
    else:
        axis = int(np.argmax(np.diag(rotation)))
        if axis == 0:
            scale = 2.0 * np.sqrt(max(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2], 0.0))
            quat = np.array(
                [
                    0.25 * scale,
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[2, 1] - rotation[1, 2]) / scale,
                ]
            )
        elif axis == 1:
            scale = 2.0 * np.sqrt(max(1.0 - rotation[0, 0] + rotation[1, 1] - rotation[2, 2], 0.0))
            quat = np.array(
                [
                    (rotation[0, 1] + rotation[1, 0]) / scale,
                    0.25 * scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    (rotation[0, 2] - rotation[2, 0]) / scale,
                ]
            )
        else:
            scale = 2.0 * np.sqrt(max(1.0 - rotation[0, 0] - rotation[1, 1] + rotation[2, 2], 0.0))
            quat = np.array(
                [
                    (rotation[0, 2] + rotation[2, 0]) / scale,
                    (rotation[1, 2] + rotation[2, 1]) / scale,
                    0.25 * scale,
                    (rotation[1, 0] - rotation[0, 1]) / scale,
                ]
            )
    quat /= np.linalg.norm(quat)
    # q and -q encode the same rotation.  A deterministic hemisphere avoids
    # gratuitous sign flips in serialized source columns.
    if quat[3] < 0.0:
        quat = -quat
    return quat


def _quaternion_xyzw_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm([x, y, z, w])
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("quaternion must be finite and nonzero")
    x, y, z, w = np.array([x, y, z, w]) / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _geodesic_rotation_midpoint(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return the shortest-geodesic midpoint of two SO(3) matrices."""
    first_quat = _matrix_to_quaternion_xyzw(first)
    second_quat = _matrix_to_quaternion_xyzw(second)
    if np.dot(first_quat, second_quat) < 0.0:
        second_quat = -second_quat
    midpoint = first_quat + second_quat
    norm = np.linalg.norm(midpoint)
    if norm <= 1e-12:  # Defensive; hemisphere selection makes this unreachable.
        raise ValueError("rotations have an ambiguous geodesic midpoint")
    return _quaternion_xyzw_to_matrix(midpoint / norm)


def _pose(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _invert_rigid(transform: np.ndarray) -> np.ndarray:
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = transform[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ transform[:3, 3]
    return inverse


def _rot6d(rotation: np.ndarray) -> np.ndarray:
    # Cosmos' column convention: complete first column, then second column.
    return rotation[:, :2].T.reshape(6)


def _relative_pose_9d(current: np.ndarray, future: np.ndarray) -> np.ndarray:
    delta = _invert_rigid(current) @ future
    return np.concatenate([delta[:3, 3], _rot6d(delta[:3, :3])])


def world_ego_transforms_from_capture(capture_data: Any) -> tuple[np.ndarray, np.ndarray]:
    """Build ``T_world_ego`` from the camera2/camera3 midpoint at each VIO frame.

    Returns ``(transforms, synchronized_vio)``. Unsynchronized rows contain
    NaNs and are intentionally permitted so they can be rejected by the source
    validity mask rather than aborting an otherwise usable capture.
    """
    timestamps = np.asarray(capture_data.timeline.timestamp_ns)
    vio_indices = np.asarray(capture_data.timeline.vio_indices)
    if timestamps.ndim != 1 or vio_indices.shape != timestamps.shape:
        raise ValueError("capture timeline timestamps and VIO indices must be matching 1D arrays")
    try:
        body_camera2 = np.asarray(
            capture_data.calibrations["camera2"].transform_body_camera, dtype=np.float64
        )
        body_camera3 = np.asarray(
            capture_data.calibrations["camera3"].transform_body_camera, dtype=np.float64
        )
    except (KeyError, AttributeError) as exc:
        raise ValueError("capture_data must provide camera2 and camera3 calibrations") from exc
    _validate_rigid_transforms(body_camera2, "camera2 transform_body_camera")
    _validate_rigid_transforms(body_camera3, "camera3 transform_body_camera")

    synchronized = vio_indices >= 0
    transforms = np.full((len(timestamps), 4, 4), np.nan, dtype=np.float64)
    for frame_index in np.flatnonzero(synchronized):
        vio_index = int(vio_indices[frame_index])
        if vio_index >= len(capture_data.vio):
            raise ValueError(f"VIO index {vio_index} is out of bounds")
        world_body = np.asarray(capture_data.vio[vio_index].transform_world_body, dtype=np.float64)
        _validate_rigid_transforms(world_body, "transform_world_body")
        world_camera2 = world_body @ body_camera2
        world_camera3 = world_body @ body_camera3
        transforms[frame_index] = _pose(
            _geodesic_rotation_midpoint(world_camera2[:3, :3], world_camera3[:3, :3]),
            0.5 * (world_camera2[:3, 3] + world_camera3[:3, 3]),
        )
    return transforms, synchronized


def build_action_representation_from_arrays(
    *,
    timestamp_ns: np.ndarray,
    transform_world_ego: np.ndarray,
    synchronized_vio: np.ndarray,
    hand_valid: np.ndarray,
    hand_root_position_world: np.ndarray,
    hand_root_rotation_world: np.ndarray,
    hand_joints_world: np.ndarray,
    max_transition_delta_ns: int | None = None,
) -> ActionRepresentation:
    """Construct source fields and Cosmos-compatible 57D transitions.

    Hand inputs have shape ``(T, 2, ...)`` in left/right order. Root rotations
    may use either ``(T, 2, 3, 3)`` or the current ``PredictionArrays`` shape
    ``(T, 2, 1, 3, 3)``. Invalid prediction rows may contain NaNs.
    """
    timestamps = np.asarray(timestamp_ns)
    if timestamps.ndim != 1 or not np.issubdtype(timestamps.dtype, np.integer):
        raise ValueError("timestamp_ns must be a 1D integer array")
    timestamps = timestamps.astype(np.int64, copy=False)
    frame_count = len(timestamps)
    if frame_count > 1 and np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamp_ns must be strictly increasing")
    if max_transition_delta_ns is not None and max_transition_delta_ns <= 0:
        raise ValueError("max_transition_delta_ns must be positive when provided")

    world_ego = np.asarray(transform_world_ego, dtype=np.float64)
    synchronized = np.asarray(synchronized_vio, dtype=bool)
    validity = np.asarray(hand_valid, dtype=bool)
    root_position = np.asarray(hand_root_position_world, dtype=np.float64)
    root_rotation = np.asarray(hand_root_rotation_world, dtype=np.float64)
    joints = np.asarray(hand_joints_world, dtype=np.float64)
    if root_rotation.shape == (frame_count, 2, 1, 3, 3):
        root_rotation = root_rotation[:, :, 0]

    expected_shapes = {
        "transform_world_ego": ((frame_count, 4, 4), world_ego.shape),
        "synchronized_vio": ((frame_count,), synchronized.shape),
        "hand_valid": ((frame_count, 2), validity.shape),
        "hand_root_position_world": ((frame_count, 2, 3), root_position.shape),
        "hand_root_rotation_world": ((frame_count, 2, 3, 3), root_rotation.shape),
        "hand_joints_world": ((frame_count, 2, NUM_HAND_JOINTS, 3), joints.shape),
    }
    for name, (expected, actual) in expected_shapes.items():
        if actual != expected:
            raise ValueError(f"{name} must have shape {expected}, got {actual}")

    world_ego_finite = np.isfinite(world_ego).all(axis=(1, 2))
    hand_finite = (
        np.isfinite(root_position).all(axis=(1, 2))
        & np.isfinite(root_rotation).all(axis=(1, 2, 3))
        & np.isfinite(joints).all(axis=(1, 2, 3))
    )
    source_valid = synchronized & validity.all(axis=1) & hand_finite & world_ego_finite
    for frame_index in np.flatnonzero(synchronized & world_ego_finite):
        _validate_rigid_transforms(world_ego[frame_index], "transform_world_ego")
    valid_hand_rotations = root_rotation[source_valid]
    if len(valid_hand_rotations):
        _validate_rotation_matrices(valid_hand_rotations, "hand_root_rotation_world")

    camera_position = np.full((frame_count, 3), np.nan, dtype=np.float64)
    camera_rotation = np.full((frame_count, 4), np.nan, dtype=np.float64)
    hand_positions = np.full((frame_count, 2, NUM_HAND_JOINTS, 3), np.nan, dtype=np.float64)
    hand_rotations = np.full((frame_count, 2, NUM_HAND_JOINTS, 4), np.nan, dtype=np.float64)
    wrist_ego = np.full((frame_count, 2, 4, 4), np.nan, dtype=np.float64)

    for frame_index in np.flatnonzero(source_valid):
        ego = world_ego[frame_index]
        ego_inverse = _invert_rigid(ego)
        camera_position[frame_index] = ego[:3, 3]
        camera_rotation[frame_index] = _matrix_to_quaternion_xyzw(ego[:3, :3])
        for hand_index in (LEFT_HAND_INDEX, RIGHT_HAND_INDEX):
            points_ego = joints[frame_index, hand_index] @ ego[:3, :3] + ego_inverse[:3, 3]
            root_ego_position = (
                root_position[frame_index, hand_index] @ ego[:3, :3] + ego_inverse[:3, 3]
            )
            # The first source point is the wrist translation consumed by the
            # Cosmos loader; enforce the requested MANO root position there.
            points_ego[0] = root_ego_position
            root_ego_rotation = ego[:3, :3].T @ root_rotation[frame_index, hand_index]
            wrist_ego[frame_index, hand_index] = _pose(root_ego_rotation, root_ego_position)
            source_wrist_rotation = root_ego_rotation @ WRIST_FRAME_ALIGNMENT[:3, :3].T
            source_quaternion = _matrix_to_quaternion_xyzw(source_wrist_rotation)
            hand_positions[frame_index, hand_index] = points_ego
            hand_rotations[frame_index, hand_index, :] = source_quaternion

    source_index = np.flatnonzero(source_valid).astype(np.int64)
    candidate_source = source_index[:-1]
    candidate_target = source_index[1:]
    pair_valid = candidate_target == candidate_source + 1
    if max_transition_delta_ns is not None:
        pair_valid &= (
            timestamps[candidate_target] - timestamps[candidate_source] <= max_transition_delta_ns
        )
    action_source_index = candidate_source[pair_valid]
    action_target_index = candidate_target[pair_valid]
    action_valid = np.zeros(max(frame_count - 1, 0), dtype=bool)
    action_valid[action_source_index] = True
    action = np.empty((len(action_source_index), ACTION_DIM), dtype=np.float64)
    for output_index, (frame_index, future_index) in enumerate(
        zip(action_source_index, action_target_index, strict=True)
    ):
        blocks = [_relative_pose_9d(world_ego[frame_index], world_ego[future_index])]
        for hand_index in (RIGHT_HAND_INDEX, LEFT_HAND_INDEX):
            wrist_world_current = world_ego[frame_index] @ wrist_ego[frame_index, hand_index]
            wrist_world_future = world_ego[future_index] @ wrist_ego[future_index, hand_index]
            blocks.append(_relative_pose_9d(wrist_world_current, wrist_world_future))
            future_tips_ego = hand_positions[future_index, hand_index, FINGERTIP_JOINT_INDICES, :]
            wrist_future_inverse = _invert_rigid(wrist_ego[future_index, hand_index])
            future_tips_wrist = (
                future_tips_ego @ wrist_future_inverse[:3, :3].T + wrist_future_inverse[:3, 3]
            )
            blocks.append(future_tips_wrist.reshape(15))
        action[output_index] = np.concatenate(blocks)

    return ActionRepresentation(
        timestamp_ns=timestamps.copy(),
        transform_world_ego=world_ego.copy(),
        camera_position=camera_position.astype(np.float32),
        camera_rotation=camera_rotation.astype(np.float32),
        hand_right_cam=hand_positions[:, RIGHT_HAND_INDEX]
        .reshape(frame_count, -1)
        .astype(np.float32),
        hand_right_cam_rotation=hand_rotations[:, RIGHT_HAND_INDEX]
        .reshape(frame_count, -1)
        .astype(np.float32),
        hand_left_cam=hand_positions[:, LEFT_HAND_INDEX]
        .reshape(frame_count, -1)
        .astype(np.float32),
        hand_left_cam_rotation=hand_rotations[:, LEFT_HAND_INDEX]
        .reshape(frame_count, -1)
        .astype(np.float32),
        source_valid=source_valid,
        source_index=source_index,
        action=action.astype(np.float32),
        action_valid=action_valid,
        action_source_index=action_source_index,
        action_target_index=action_target_index,
    )


def build_action_representation(
    capture_data: Any,
    predictions: Any,
    *,
    max_transition_delta_ns: int | None = None,
) -> ActionRepresentation:
    """Adapt ``CaptureData`` and ``PredictionArrays`` into the array-only builder."""
    transforms, _vio_synchronized = world_ego_transforms_from_capture(capture_data)
    capture_timestamps = np.asarray(capture_data.timeline.timestamp_ns, dtype=np.int64)
    prediction_timestamps = np.asarray(predictions.timestamp_ns, dtype=np.int64)
    if not np.array_equal(capture_timestamps, prediction_timestamps):
        raise ValueError("capture and prediction timestamps must match exactly")
    fully_synchronized = np.asarray(capture_data.timeline.fully_synchronized, dtype=bool)
    if fully_synchronized.shape != capture_timestamps.shape:
        raise ValueError("capture timeline fully_synchronized must match timestamps")
    return build_action_representation_from_arrays(
        timestamp_ns=capture_timestamps,
        transform_world_ego=transforms,
        # Exported LeRobot rows need their six images as well as VIO, so the
        # adapter applies the timeline's complete synchronization contract.
        synchronized_vio=fully_synchronized,
        hand_valid=predictions.valid,
        # MANO's translation parameter is its model origin, not the root joint
        # consumed by Cosmos as the wrist position.
        hand_root_position_world=np.asarray(predictions.joints_3d)[:, :, 0],
        hand_root_rotation_world=predictions.global_orient,
        hand_joints_world=predictions.joints_3d,
        max_transition_delta_ns=max_transition_delta_ns,
    )


__all__ = [
    "ACTION_DIM",
    "ActionRepresentation",
    "CAMERA_POSITION_KEY",
    "CAMERA_ROTATION_KEY",
    "FINGERTIP_JOINT_INDICES",
    "HAND_LEFT_POSITION_KEY",
    "HAND_LEFT_ROTATION_KEY",
    "HAND_RIGHT_POSITION_KEY",
    "HAND_RIGHT_ROTATION_KEY",
    "WRIST_FRAME_ALIGNMENT",
    "build_action_representation",
    "build_action_representation_from_arrays",
    "world_ego_transforms_from_capture",
]
