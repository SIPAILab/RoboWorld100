"""Benchmark RGB mosaics, acquisition timestamps and transition labels."""

import numpy as np

from ._flexiv import absolute_to_relative_action as flexiv_relative_tcp
from .ego_reconstruction.action_representation import build_action_representation_from_arrays

__all__ = [
    "model_canvas",
    "validate_episode",
    "validate_transitions",
    "compose_mosaic",
    "relative_pose_9d",
    "flexiv_relative_tcp",
    "tianji_action_16d",
    "ego_action_57d",
]

VIEW_NAMES = {
    "aloha": ("front", "left", "right"),
    "astribot": ("head_left", "left", "right"),
    "simulation": ("cam_high", "cam_left_wrist", "cam_right_wrist"),
    "tianji": ("left_eye", "right_eye", "left_wrist", "right_wrist"),
    "flexiv": ("left_wrist", "right_wrist"),
    "gripper": ("left_image", "right_image"),
    "finger": ("cam1_image", "cam4_image", "finger1_image", "finger2_image"),
    "umi_single": ("camera0",),
    "ego": ("camera2",),
}


MODEL_SIZE = {
    "aloha": (544, 640),
    "astribot": (544, 640),
    "simulation": (544, 640),
    "tianji": (352, 640),
    "flexiv": (256, 640),
    "gripper": (256, 640),
    "finger": (528, 640),
    "umi_single": (224, 224),
    "ego": (528, 640),
}


def model_canvas(platform, video):
    """Apply the model's bottom/right reflection padding to native prepared RGB."""
    return resize_canvas(video, *MODEL_SIZE[platform])


def _rgb_video(video):
    frames = np.asarray(video)
    if (
        frames.ndim != 4
        or frames.shape[-1] != 3
        or frames.dtype != np.uint8
        or min(frames.shape) < 1
    ):
        raise ValueError("video must contain uint8 RGB frames [T,H,W,3]")
    return frames


def resize_canvas(video, height, width):
    frames = _rgb_video(video)
    h, w = frames.shape[1:3]
    ratio = min(height / h, width / w, 1.0)
    rh, rw = int(h * ratio + 0.5), int(w * ratio + 0.5)
    if (rh, rw) != (h, w):
        import torch
        from torchvision.transforms import functional as F

        frames = (
            F.resize(
                torch.from_numpy(frames.copy()).permute(0, 3, 1, 2),
                [rh, rw],
                interpolation=F.InterpolationMode.BICUBIC,
                antialias=True,
            )
            .permute(0, 2, 3, 1)
            .numpy()
        )
    dh, dw = height - rh, width - rw
    if dh == dw == 0:
        return frames
    mode = "edge" if dh >= rh or dw >= rw else "reflect"
    return np.pad(frames, ((0, 0), (0, dh), (0, dw), (0, 0)), mode=mode)


def validate_episode(video, actions, timestamps_ns, action_dim):
    validate_transitions(len(_rgb_video(video)), actions, timestamps_ns, action_dim)


def validate_transitions(frame_count, actions, timestamps_ns, action_dim):
    """Validate the action and acquisition timeline independently of image layout."""
    labels, times = np.asarray(actions), np.asarray(timestamps_ns)
    if frame_count < 2 or labels.shape != (frame_count - 1, action_dim):
        raise ValueError("each pair of consecutive frames needs one transition action")
    if not np.isfinite(labels).all():
        raise ValueError("actions must be finite")
    if (
        times.shape != (frame_count,)
        or times.dtype.kind not in "iu"
        or np.any(times[1:] <= times[:-1])
    ):
        raise ValueError("timestamps_ns must be strictly increasing integer frame timestamps")


def relative_pose_9d(current, future):
    """Express the future pose in the starting frame, with column-major rot6d."""
    a, b = (np.asarray(x, dtype=np.float64) for x in (current, future))
    if (
        a.shape != b.shape
        or a.shape[-2:] != (4, 4)
        or not all(np.isfinite(x).all() for x in (a, b))
    ):
        raise ValueError("expected matching finite homogeneous transforms")
    rt = a[..., :3, :3].swapaxes(-1, -2)
    pos = (rt @ (b[..., :3, 3:] - a[..., :3, 3:]))[..., 0]
    rot = rt @ b[..., :3, :3]
    return np.concatenate((pos, rot[..., :, 0], rot[..., :, 1]), axis=-1)


def ego_action_57d(**fields):
    """Return valid camera, right wrist/tips and left wrist/tips transition rows."""
    fields.setdefault("max_transition_delta_ns", 100_000_000)
    return build_action_representation_from_arrays(**fields).action


def tianji_action_16d(commands):
    rows = np.asarray(commands)
    if rows.ndim != 2 or rows.shape[1] != 30 or not np.isfinite(rows).all():
        raise ValueError("expected finite [T,30] Tianji commands")
    return rows[:, [*range(7), 28, *range(7, 14), 29]]


def _area_axis(image, size, axis):
    """Average unit-width source pixels over each destination pixel footprint."""
    samples = np.moveaxis(image, axis, 0)
    edges = np.linspace(0, len(samples), size + 1)
    indices = edges.astype(int)
    fraction = (edges - indices).reshape((-1, 1, 1))
    integral = np.concatenate([np.zeros_like(samples[:1]), samples.cumsum(axis=0)])
    boundary = integral[indices] + fraction * samples[np.minimum(indices, len(samples) - 1)]
    return np.moveaxis(np.diff(boundary, axis=0) * (size / len(samples)), 0, axis)


def _linear_axis(image, size, axis):
    samples = np.moveaxis(image, axis, 0)
    coords = np.clip((np.arange(size) + 0.5) * len(samples) / size - 0.5, 0, len(samples) - 1)
    left = coords.astype(int)
    fraction = (coords - left).reshape((-1, 1, 1))
    blended = (
        samples[left] * (1 - fraction) + samples[np.minimum(left + 1, len(samples) - 1)] * fraction
    )
    return np.moveaxis(blended, 0, axis)


def resize(frame, width, height, *, linear_up=False):
    if frame.shape[:2] == (height, width):
        return frame
    try:
        import cv2
    except ImportError:
        resample = _linear_axis if linear_up and height > frame.shape[0] else _area_axis
        result = resample(resample(frame.astype(np.float64), height, 0), width, 1)
        return np.clip(np.rint(result), 0, 255).astype(np.uint8)

    method = cv2.INTER_LINEAR if linear_up and height > frame.shape[0] else cv2.INTER_AREA
    return cv2.resize(frame, (width, height), interpolation=method)


def letterbox(frame, width, height):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (width - w) // 2, (height - h) // 2
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[y : y + h, x : x + w] = resize(frame, w, h, linear_up=True)
    return canvas


def compose_mosaic(platform, *views):
    """Compose one RGB frame in VIEW_NAMES order. Ego consumes camera 2."""
    if len(views) != len(VIEW_NAMES[platform]):
        raise ValueError(f"{platform} requires {VIEW_NAMES[platform]}")
    if any(v.ndim != 3 or v.shape[2] != 3 or v.dtype != np.uint8 for v in views):
        raise ValueError("views must be uint8 RGB")
    if platform in ("aloha", "astribot"):
        front, left, right = views
        wrists = np.hstack([resize(v, 320, 180) for v in (left, right)])
        canvas = np.vstack((resize(front, 640, 360), wrists))
    elif platform == "tianji":
        a, b, c, d = [resize(v, 320, 180) for v in views]
        canvas = np.vstack((np.hstack((a, b)), np.hstack((c, d))))[:-12]
    elif platform == "simulation":
        canvas = np.zeros((544, 640, 3), dtype=np.uint8)
        for v, (x, y, w, h) in zip(
            views, ((80, 2, 480, 360), (40, 362, 240, 180), (360, 362, 240, 180))
        ):
            canvas[y : y + h, x : x + w] = resize(v, w, h)
        return canvas
    elif platform == "flexiv":
        shapes = {v.shape[:2] for v in views}
        if shapes == {(1296, 1600)}:
            return np.hstack([resize(v[8:-8], 320, 256) for v in views])
        if shapes == {(480, 640)}:
            return np.hstack([letterbox(v, 320, 256) for v in views])
        raise ValueError("Flexiv wrist frames must be 1296x1600 or 480x640")
    elif platform == "gripper":
        return np.hstack([resize(v, round(v.shape[1] * 256 / v.shape[0]), 256) for v in views])
    elif platform == "finger":
        a, b, c, d = [letterbox(v, 320, 260) for v in views]
        return np.vstack((np.hstack((a, b)), np.hstack((c, d))))
    elif platform == "umi_single":
        return resize(views[0], 224, 224)
    else:
        return letterbox(views[0], 640, 520)
    return np.pad(canvas, ((2, 2), (0, 0), (0, 0)), mode="reflect")
