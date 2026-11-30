"""Thin HGGT and MANO adapters with explicit input/output contracts."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .geometry import axis_angle_to_matrix, mirror_left_prediction

FINGERTIP_VERTEX_IDS = np.array([745, 317, 445, 556, 673], dtype=np.int64)
MANO_TO_21_ORDER = np.array(
    [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20],
    dtype=np.int64,
)


def _quaternion_xyzw_to_matrix_batch(quaternions: np.ndarray) -> np.ndarray:
    """Convert finite, non-zero XYZW quaternions to rotation matrices."""
    quat = np.asarray(quaternions, dtype=np.float64)
    norms = np.linalg.norm(quat, axis=-1)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 1e-8):
        raise ValueError("pose_encoding quaternions must be finite and non-zero")
    x, y, z, w = np.moveaxis(quat / norms[..., None], -1, 0)
    return np.stack(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(quat.shape[:-1] + (3, 3))


def project_mano_joints_to_crops(
    joints_master: np.ndarray,
    pose_encoding: np.ndarray,
    *,
    image_size: int = 518,
    left_hand: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Project canonical right-MANO joints into HGGT input-crop pixels.

    HGGT predicts absolute world-to-camera poses.  MANO joints, however, are
    expressed in the first input view, so cameras are first made relative via
    ``E_i @ inv(E_0)``.  For a left hand the network saw horizontally flipped
    crops; projection is performed in that canonical (right-hand) space and the
    returned pixels are unflipped back to the original crop.

    Args:
        joints_master: Translated canonical right-MANO joints, shape ``[21,3]``.
        pose_encoding: HGGT ``[tx,ty,tz,qx,qy,qz,qw,fov_h,fov_w]``, shape
            ``[S,9]``.  Angles are radians and quaternions are scalar-last.
        image_size: Square HGGT crop side length.
        left_hand: Whether HGGT inputs were horizontally flipped.

    Returns:
        ``(pixels, valid)`` with shapes ``[S,21,2]`` and ``[S,21]``.  A joint
        is valid only when it is in front of the predicted camera and lies in
        the crop.  Invalid pixels are NaN.
    """
    joints = np.asarray(joints_master, dtype=np.float64)
    encoding = np.asarray(pose_encoding, dtype=np.float64)
    if joints.shape != (21, 3):
        raise ValueError(f"joints_master must have shape (21, 3), got {joints.shape}")
    if encoding.ndim != 2 or encoding.shape[1] != 9 or encoding.shape[0] < 1:
        raise ValueError(f"pose_encoding must have shape (S, 9), got {encoding.shape}")
    if not np.isfinite(joints).all() or not np.isfinite(encoding).all():
        raise ValueError("joints_master and pose_encoding must contain only finite values")
    if not isinstance(image_size, (int, np.integer)) or int(image_size) <= 1:
        raise ValueError("image_size must be an integer greater than one")
    size = int(image_size)

    fov = encoding[:, 7:9]
    if np.any(fov <= 1e-6) or np.any(fov >= np.pi - 1e-6):
        raise ValueError("pose_encoding FOV values must lie strictly between 0 and pi")
    rotations = _quaternion_xyzw_to_matrix_batch(encoding[:, 3:7])
    extrinsics = np.broadcast_to(np.eye(4, dtype=np.float64), (len(encoding), 4, 4)).copy()
    extrinsics[:, :3, :3] = rotations
    extrinsics[:, :3, 3] = encoding[:, :3]
    relative = extrinsics @ np.linalg.inv(extrinsics[0])

    camera_points = np.einsum("sij,nj->sni", relative[:, :3, :3], joints)
    camera_points += relative[:, None, :3, 3]
    z = camera_points[..., 2]
    center = size / 2.0
    fy = center / np.tan(fov[:, 0] / 2.0)
    fx = center / np.tan(fov[:, 1] / 2.0)
    pixels = np.empty((len(encoding), 21, 2), dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        pixels[..., 0] = fx[:, None] * camera_points[..., 0] / z + center
        pixels[..., 1] = fy[:, None] * camera_points[..., 1] / z + center
    if left_hand:
        pixels[..., 0] = (size - 1.0) - pixels[..., 0]

    valid = (
        (z > 1e-8)
        & np.isfinite(pixels).all(axis=-1)
        & (pixels[..., 0] >= 0.0)
        & (pixels[..., 0] < size)
        & (pixels[..., 1] >= 0.0)
        & (pixels[..., 1] < size)
    )
    pixels[~valid] = np.nan
    return pixels, valid


@dataclass(frozen=True)
class RawHGGTResult:
    hand_pose: np.ndarray
    betas: np.ndarray
    translation: np.ndarray
    pose_encoding: np.ndarray | None


@dataclass(frozen=True)
class DecodedHand:
    vertices: np.ndarray
    joints: np.ndarray
    global_orient: np.ndarray
    hand_pose: np.ndarray


def decode_rotation_matrices(
    raw_hand_pose: np.ndarray,
    mano_pose_mean: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode HGGT's mean-relative 48D pose into actual MANO rotations."""
    pose = np.asarray(raw_hand_pose, dtype=np.float64).reshape(48)
    mean = np.asarray(mano_pose_mean, dtype=np.float64).reshape(-1)
    if mean.size == 45:
        mean = np.concatenate([np.zeros(3), mean])
    if mean.size != 48:
        raise ValueError(f"MANO pose mean must have 45 or 48 values, got {mean.size}")
    actual = pose.copy()
    actual[3:] += mean[3:]
    rotations = axis_angle_to_matrix(actual.reshape(16, 3))
    return rotations[0], rotations[1:]


def load_checkpoint(checkpoint, image_size, device):
    import torch

    root = os.environ.get("ROBOWORLD100_THIRD_PARTY_ROOT")
    if root:
        checkout = Path(root).expanduser().resolve() / "hggt"
        if not (checkout / "hggt" / "models" / "hggt.py").is_file():
            raise ImportError(f"Expected an HGGT checkout at {checkout}")
        if str(checkout) not in sys.path:
            sys.path.insert(0, str(checkout))
    from hggt.models.hggt import HGGT

    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("model", payload)
    model = HGGT(
        img_size=image_size,
        patch_size=14,
        embed_dim=1024,
        enable_camera=True,
        enable_point=False,
        enable_depth=False,
        enable_mano=True,
        mano_qk_norm=any("cross_attn_trunk" in k and "q_norm" in k for k in state),
    )
    missing = model.load_state_dict(state, strict=False).missing_keys
    for component in ("aggregator.", "camera_head.", "mano_head."):
        if not any(key.startswith(component) for key in state) or any(
            key.startswith(component) for key in missing
        ):
            raise ValueError(f"Incomplete HGGT checkpoint component {component}")
    return model.eval().to(device)


class HGGTPredictor:
    def __init__(self, model: Any, *, device: str = "cuda:0", image_size: int = 518) -> None:
        self.model = model
        self.device = device
        self.image_size = int(image_size)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        device: str = "cuda:0",
        image_size: int = 518,
    ) -> "HGGTPredictor":
        model = load_checkpoint(str(checkpoint), image_size, device)
        return cls(model, device=device, image_size=image_size)

    def predict(
        self,
        crops_bgr: Sequence[np.ndarray],
        *,
        left_hand: bool = False,
    ) -> RawHGGTResult:
        """Run one hand at one timestamp with 2–6 ordered views."""
        import cv2
        import torch

        if not 2 <= len(crops_bgr) <= 6:
            raise ValueError(f"HGGT requires 2 to 6 valid views, got {len(crops_bgr)}")
        tensors = []
        for crop in crops_bgr:
            image = np.asarray(crop)
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("each crop must be an HxWx3 BGR image")
            if image.shape[:2] != (self.image_size, self.image_size):
                image = cv2.resize(image, (self.image_size, self.image_size))
            if left_hand:
                image = image[:, ::-1]
            rgb = np.ascontiguousarray(image[..., ::-1])
            tensors.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
        images = torch.stack(tensors).unsqueeze(0).to(self.device)
        device_type = str(self.device).split(":", 1)[0]
        use_amp = device_type == "cuda"
        dtype = torch.bfloat16 if use_amp else torch.float32
        with (
            torch.inference_mode(),
            torch.autocast(device_type=device_type, dtype=dtype, enabled=use_amp),
        ):
            predictions = self.model(images)
        if "mano_params" not in predictions:
            raise RuntimeError("HGGT output has no mano_params")
        params = predictions["mano_params"]
        pose_encoding = predictions.get("pose_enc")
        return RawHGGTResult(
            hand_pose=params["hand_pose"][0].float().cpu().numpy(),
            betas=params["betas"][0].float().cpu().numpy(),
            translation=params["transl"][0].float().cpu().numpy(),
            pose_encoding=None if pose_encoding is None else pose_encoding[0].float().cpu().numpy(),
        )


class ManoDecoder:
    """Decode the bundled right MANO model without importing HGGT internals."""

    def __init__(self, model: Any, *, device: str = "cuda:0") -> None:
        self.model = model
        self.device = device
        mean = model.pose_mean.detach().cpu().numpy()
        self.pose_mean = mean.reshape(-1)

    @classmethod
    def from_model_directory(
        cls,
        model_directory: str | Path,
        *,
        device: str = "cuda:0",
    ) -> "ManoDecoder":
        # The official MANO pickle references chumpy. Chumpy 0.70 still calls
        # inspect.getargspec, removed in Python 3.11; the compatible signature
        # object from getfullargspec is sufficient while unpickling its arrays.
        import inspect

        if not hasattr(inspect, "getargspec"):
            inspect.getargspec = inspect.getfullargspec  # type: ignore[attr-defined]
        for legacy_name, builtin in {
            "bool": bool,
            "int": int,
            "float": float,
            "complex": complex,
            "object": object,
            "unicode": str,
            "str": str,
        }.items():
            if legacy_name not in np.__dict__:
                setattr(np, legacy_name, builtin)
        import smplx

        model = smplx.MANO(
            model_path=str(model_directory),
            use_pca=False,
            flat_hand_mean=False,
            is_rhand=True,
            create_transl=False,
        ).to(device)
        model.eval()
        return cls(model, device=device)

    def decode(
        self,
        raw_hand_pose: np.ndarray,
        betas: np.ndarray,
        translation: np.ndarray | None = None,
        *,
        left_hand: bool = False,
    ) -> DecodedHand:
        import torch

        pose = np.asarray(raw_hand_pose, dtype=np.float32).reshape(48)
        shape = np.asarray(betas, dtype=np.float32).reshape(10)
        transl = (
            np.zeros(3, dtype=np.float32)
            if translation is None
            else np.asarray(translation, dtype=np.float32).reshape(3)
        )
        with torch.inference_mode():
            output = self.model(
                global_orient=torch.from_numpy(pose[:3]).unsqueeze(0).to(self.device),
                hand_pose=torch.from_numpy(pose[3:]).unsqueeze(0).to(self.device),
                betas=torch.from_numpy(shape).unsqueeze(0).to(self.device),
            )
        vertices = output.vertices[0].float().cpu().numpy() + transl
        base_joints = output.joints[0, :16].float().cpu().numpy() + transl
        tips = vertices[FINGERTIP_VERTEX_IDS]
        joints = np.concatenate([base_joints, tips], axis=0)[MANO_TO_21_ORDER]
        global_orient, local_pose = decode_rotation_matrices(pose, self.pose_mean)
        rotations = np.concatenate([global_orient[None], local_pose], axis=0)
        if left_hand:
            vertices, rotations, _ = mirror_left_prediction(vertices, rotations, transl)
            joints, _, transl = mirror_left_prediction(joints, rotations, transl)
            global_orient, local_pose = rotations[0], rotations[1:]
        return DecodedHand(vertices, joints, global_orient, local_pose)
