"""Window-level endpoint discrepancies in frozen training units."""

import numpy as np


def rot6d_to_matrix(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape[-1:] != (6,) or not np.isfinite(value).all():
        raise ValueError("expected finite rotation columns")
    a = value[..., :3]
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("degenerate first rotation column")
    a = a / norm
    b = value[..., 3:6] - (a * value[..., 3:6]).sum(-1, keepdims=True) * a
    norm = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("degenerate second rotation column")
    b = b / norm
    return np.stack((a, b, np.cross(a, b)), axis=-1)


def rotation_error_deg(a, b):
    relative = np.swapaxes(a, -1, -2) @ b
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.rad2deg(np.arccos(cosine))


def matching_predictions(pred, gt, shape):
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if (
        pred.shape != gt.shape
        or pred.ndim != len(shape) + 1
        or pred.shape[1:] != shape
        or len(pred) < 1
    ):
        raise ValueError(f"expected paired [N,{shape}], got{pred.shape}/{gt.shape}")
    if not np.isfinite(pred).all() or not np.isfinite(gt).all():
        raise ValueError("nonfinite IDM predictions")
    return pred, gt


def endpoint_metrics(pred, gt, gripper_scale):
    scale = np.asarray(gripper_scale, dtype=np.float64)
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("positive two-arm gripper normalization ranges required")
    result = {}
    for i, arm in enumerate(("left", "right")):
        p, y = pred[arm + "_pose"], gt[arm + "_pose"]
        result[arm + "_position_mm"] = np.linalg.norm(p[:, :3, 3] - y[:, :3, 3], axis=1) * 1000
        result[arm + "_rotation_deg"] = rotation_error_deg(p[:, :3, :3], y[:, :3, :3])
        result[arm + "_gripper_native"] = np.abs(pred[arm + "_gripper"] - gt[arm + "_gripper"])
        result[arm + "_gripper_train_range"] = result[arm + "_gripper_native"] / scale[i]
    for key in ("position_mm", "rotation_deg", "gripper_native", "gripper_train_range"):
        result[key] = (result["left_" + key] + result["right_" + key]) / 2
    return result


def pose20_metrics(pred, gt, gripper_scale):
    pred, gt = matching_predictions(pred, gt, (20,))
    endpoints = []
    for values in (pred, gt):
        item = {}
        for arm, offset in [("left", 0), ("right", 10)]:
            pose = np.tile(np.eye(4), (len(values), 1, 1))
            pose[:, :3, 3] = values[:, offset : offset + 3]
            pose[:, :3, :3] = rot6d_to_matrix(values[:, offset + 3 : offset + 9])
            item[arm + "_pose"] = pose
            item[arm + "_gripper"] = values[:, offset + 9]
        endpoints.append(item)
    return endpoint_metrics(*endpoints, gripper_scale)


def ego_metrics(pred, gt):
    pred, gt = matching_predictions(pred, gt, (57,))
    result = {}
    for name, offset in [("camera", 0), ("right_wrist", 9), ("left_wrist", 33)]:
        result[name + "_position_mm"] = (
            np.linalg.norm(pred[:, offset : offset + 3] - gt[:, offset : offset + 3], axis=1) * 1000
        )
        result[name + "_rotation_deg"] = rotation_error_deg(
            rot6d_to_matrix(pred[:, offset + 3 : offset + 9]),
            rot6d_to_matrix(gt[:, offset + 3 : offset + 9]),
        )
    for name, offset in [("right_fingertip", 18), ("left_fingertip", 42)]:
        result[name + "_mm"] = (
            np.linalg.norm(
                (pred[:, offset : offset + 15] - gt[:, offset : offset + 15]).reshape(-1, 5, 3),
                axis=-1,
            ).mean(-1)
            * 1000
        )
    return result


def pose10_metrics(pred, gt, gripper_scale):
    """UMI single-tool relative pose; normalize width by the fixed training range."""
    pred, gt = matching_predictions(pred, gt, (10,))
    scale = float(gripper_scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("positive UMI gripper scale required")
    grip = np.abs(pred[:, 9] - gt[:, 9])
    return dict(
        position_mm=np.linalg.norm(pred[:, :3] - gt[:, :3], axis=1) * 1000,
        rotation_deg=rotation_error_deg(rot6d_to_matrix(pred[:, 3:9]), rot6d_to_matrix(gt[:, 3:9])),
        gripper_native=grip,
        gripper_mm=grip * 1000,
        gripper_train_range=grip / scale,
    )


def position_error_mm(pred, gt):
    return 1000 * np.linalg.norm(
        np.asarray(pred, dtype=float) - np.asarray(gt, dtype=float), axis=-1
    )


def normalized_gripper_error(pred, gt, q01, q99):
    scale = np.asarray(q99, dtype=float) - q01
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Expected positive frozen training range")
    return np.abs(np.asarray(pred, dtype=float) - gt) / scale


def trajectory_metrics(windows):
    return {name: float(np.mean(values, dtype=np.float64)) for name, values in windows.items()}
