"""Convert Flexiv absolute TCP targets to/from current-TCP-relative targets."""

from __future__ import annotations

import numpy as np

_QUAT_EPS = 1e-12


def _as_float_array(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _normalize_quaternion(quaternion: np.ndarray, name: str) -> np.ndarray:
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < _QUAT_EPS):
        raise ValueError(f"{name} quaternion has near-zero norm")
    return quaternion / norm


def _quaternion_conjugate(quaternion: np.ndarray) -> np.ndarray:
    result = quaternion.copy()
    result[..., 1:] *= -1
    return result


def _quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        axis=-1,
    )


def _rotate_vector(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    zeros = np.zeros((*vector.shape[:-1], 1), dtype=vector.dtype)
    vector_quaternion = np.concatenate((zeros, vector), axis=-1)
    return _quaternion_multiply(
        _quaternion_multiply(quaternion, vector_quaternion),
        _quaternion_conjugate(quaternion),
    )[..., 1:]


def _canonicalize(quaternion: np.ndarray) -> np.ndarray:
    return np.where(quaternion[..., :1] < 0, -quaternion, quaternion)


def _validate_shapes(state: np.ndarray, action: np.ndarray) -> None:
    if state.ndim < 1 or state.shape[-1] != 30:
        raise ValueError(f"state must have shape (..., 30), got {state.shape}")
    if action.ndim < 1 or action.shape[-1] != 16:
        raise ValueError(f"action must have shape (..., 16), got {action.shape}")
    if state.shape[:-1] != action.shape[:-1]:
        raise ValueError(f"state/action leading shapes differ: {state.shape} vs {action.shape}")


def _relative_arm(state_pose: np.ndarray, absolute_arm: np.ndarray, name: str) -> np.ndarray:
    state_q = _normalize_quaternion(state_pose[..., 3:7], f"{name} state")
    target_q = _normalize_quaternion(absolute_arm[..., 3:7], f"{name} target")
    delta_position = _rotate_vector(
        _quaternion_conjugate(state_q),
        absolute_arm[..., :3] - state_pose[..., :3],
    )
    delta_q = _normalize_quaternion(
        _quaternion_multiply(_quaternion_conjugate(state_q), target_q),
        f"{name} relative",
    )
    delta_q = _canonicalize(delta_q)
    return np.concatenate((delta_position, delta_q, absolute_arm[..., 7:8]), axis=-1)


def _absolute_arm(state_pose: np.ndarray, relative_arm: np.ndarray, name: str) -> np.ndarray:
    state_q = _normalize_quaternion(state_pose[..., 3:7], f"{name} state")
    delta_q = _normalize_quaternion(relative_arm[..., 3:7], f"{name} relative")
    position = state_pose[..., :3] + _rotate_vector(state_q, relative_arm[..., :3])
    target_q = _canonicalize(
        _normalize_quaternion(_quaternion_multiply(state_q, delta_q), f"{name} target")
    )
    return np.concatenate((position, target_q, relative_arm[..., 7:8]), axis=-1)


def absolute_to_relative_action(state, action) -> np.ndarray:
    """Return local relative pose + absolute gripper for each arm.

    State poses are read from columns 16:23 and 23:30. Absolute arm targets
    are read from action columns 0:8 and 8:16.
    """
    state_array = _as_float_array(state, "state")
    action_array = _as_float_array(action, "action")
    _validate_shapes(state_array, action_array)
    left = _relative_arm(state_array[..., 16:23], action_array[..., :8], "left")
    right = _relative_arm(state_array[..., 23:30], action_array[..., 8:16], "right")
    return np.concatenate((left, right), axis=-1)


def relative_to_absolute_action(state, relative_action) -> np.ndarray:
    """Reconstruct absolute TCP targets from the current state and relative action."""
    state_array = _as_float_array(state, "state")
    action_array = _as_float_array(relative_action, "relative action")
    _validate_shapes(state_array, action_array)
    left = _absolute_arm(state_array[..., 16:23], action_array[..., :8], "left")
    right = _absolute_arm(state_array[..., 23:30], action_array[..., 8:16], "right")
    return np.concatenate((left, right), axis=-1)
