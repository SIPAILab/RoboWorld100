"""Camera, crop, rotation, and rigid-transform geometry.

The Double Sphere equations follow the model in Usenko et al.  Coordinates
are camera coordinates (+x right, +y down, +z forward); pixels are in the
original distorted image.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class DoubleSphereCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    xi: float
    alpha: float
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("focal lengths must be positive")
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError("Double Sphere alpha must be in [0, 1)")

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (..., 3) camera points to distorted pixels.

        Returns ``(pixels, valid)``. Invalid pixels are NaN. Image bounds are
        deliberately not part of validity, so callers can distinguish model
        visibility from cropping by the sensor.
        """
        xyz = np.asarray(points, dtype=np.float64)
        if xyz.shape[-1] != 3:
            raise ValueError(f"points must end in 3 coordinates, got {xyz.shape}")
        x, y, z = np.moveaxis(xyz, -1, 0)
        d1 = np.linalg.norm(xyz, axis=-1)
        z_xi = self.xi * d1 + z
        d2 = np.sqrt(x * x + y * y + z_xi * z_xi)
        denom = self.alpha * d2 + (1.0 - self.alpha) * z_xi

        if self.alpha <= 0.5:
            w1 = self.alpha / (1.0 - self.alpha)
        else:
            w1 = (1.0 - self.alpha) / self.alpha
        root = 2.0 * w1 * self.xi + self.xi * self.xi + 1.0
        w2 = (w1 + self.xi) / np.sqrt(max(root, _EPS))
        valid = (d1 > _EPS) & (z > -w2 * d1) & (denom > _EPS)

        pixels = np.full(xyz.shape[:-1] + (2,), np.nan, dtype=np.float64)
        pixels[..., 0] = np.where(valid, self.fx * x / denom + self.cx, np.nan)
        pixels[..., 1] = np.where(valid, self.fy * y / denom + self.cy, np.nan)
        return pixels, valid

    def unproject(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unproject distorted pixels to unit camera rays."""
        uv = np.asarray(pixels, dtype=np.float64)
        if uv.shape[-1] != 2:
            raise ValueError(f"pixels must end in 2 coordinates, got {uv.shape}")
        mx = (uv[..., 0] - self.cx) / self.fx
        my = (uv[..., 1] - self.cy) / self.fy
        r2 = mx * mx + my * my
        sqrt_arg = 1.0 - (2.0 * self.alpha - 1.0) * r2
        domain = sqrt_arg >= 0.0
        safe_sqrt = np.sqrt(np.maximum(sqrt_arg, 0.0))
        mz_denom = self.alpha * safe_sqrt + 1.0 - self.alpha
        domain &= np.abs(mz_denom) > _EPS
        mz = (1.0 - self.alpha * self.alpha * r2) / np.where(np.abs(mz_denom) > _EPS, mz_denom, 1.0)
        k_arg = mz * mz + (1.0 - self.xi * self.xi) * r2
        domain &= k_arg >= 0.0
        k_denom = mz * mz + r2
        domain &= k_denom > _EPS
        k = (mz * self.xi + np.sqrt(np.maximum(k_arg, 0.0))) / np.where(
            k_denom > _EPS, k_denom, 1.0
        )
        rays = np.stack([k * mx, k * my, k * mz - self.xi], axis=-1)
        norms = np.linalg.norm(rays, axis=-1, keepdims=True)
        domain &= norms[..., 0] > _EPS
        rays = rays / np.maximum(norms, _EPS)
        rays = np.where(domain[..., None], rays, np.nan)
        return rays, domain

    def in_image(self, pixels: np.ndarray) -> np.ndarray:
        uv = np.asarray(pixels)
        return (
            np.isfinite(uv).all(axis=-1)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] < self.width)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < self.height)
        )


@dataclass(frozen=True)
class VirtualCrop:
    """A square pinhole view tangent to a Double Sphere camera ray.

    ``rotation_camera_virtual`` maps virtual-camera vectors into the physical
    camera. It is also the rotational part of ``T_camera_virtual``.
    """

    source: DoubleSphereCamera
    rotation_camera_virtual: np.ndarray
    intrinsic: np.ndarray
    image_size: int
    padding: float

    @property
    def transform_camera_virtual(self) -> np.ndarray:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.rotation_camera_virtual
        return transform

    def raw_pixels_to_crop(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rays_camera, source_valid = self.source.unproject(pixels)
        rays_virtual = rays_camera @ self.rotation_camera_virtual
        z = rays_virtual[..., 2]
        valid = source_valid & (z > _EPS)
        out = np.full(rays_virtual.shape[:-1] + (2,), np.nan, dtype=np.float64)
        out[..., 0] = np.where(
            valid,
            self.intrinsic[0, 0] * rays_virtual[..., 0] / z + self.intrinsic[0, 2],
            np.nan,
        )
        out[..., 1] = np.where(
            valid,
            self.intrinsic[1, 1] * rays_virtual[..., 1] / z + self.intrinsic[1, 2],
            np.nan,
        )
        return out, valid

    def crop_pixels_to_raw(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv = np.asarray(pixels, dtype=np.float64)
        x = (uv[..., 0] - self.intrinsic[0, 2]) / self.intrinsic[0, 0]
        y = (uv[..., 1] - self.intrinsic[1, 2]) / self.intrinsic[1, 1]
        rays_virtual = np.stack([x, y, np.ones_like(x)], axis=-1)
        rays_virtual /= np.linalg.norm(rays_virtual, axis=-1, keepdims=True)
        rays_camera = rays_virtual @ self.rotation_camera_virtual.T
        return self.source.project(rays_camera)

    def rectify(self, bgr: np.ndarray) -> np.ndarray:
        """Resample an original BGR frame into this virtual view."""
        import cv2

        coords = np.arange(self.image_size, dtype=np.float64)
        grid_x, grid_y = np.meshgrid(coords, coords)
        raw, valid = self.crop_pixels_to_raw(np.stack([grid_x, grid_y], axis=-1))
        map_x = raw[..., 0].astype(np.float32)
        map_y = raw[..., 1].astype(np.float32)
        map_x[~valid] = -1.0
        map_y[~valid] = -1.0
        return cv2.remap(
            bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= _EPS:
        raise ValueError("cannot normalize a zero vector")
    return vector / norm


def build_virtual_crop(
    camera: DoubleSphereCamera,
    bbox_xyxy: np.ndarray,
    *,
    image_size: int = 518,
    padding: float = 1.2,
) -> VirtualCrop:
    """Build a distortion-aware hand crop from a raw-image bounding box."""
    bbox = np.asarray(bbox_xyxy, dtype=np.float64)
    if bbox.shape != (4,) or not np.isfinite(bbox).all():
        raise ValueError("bbox must be four finite xyxy values")
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must have positive width and height")
    if image_size <= 1 or padding < 1.0:
        raise ValueError("image_size must exceed one and padding must be >= 1")

    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5])
    center_ray, valid = camera.unproject(center)
    if not bool(valid):
        raise ValueError("bbox center is outside the Double Sphere domain")
    z_axis = _normalize(center_ray)
    reference_y = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(reference_y, z_axis)
    if np.linalg.norm(x_axis) < 1e-8:
        x_axis = np.cross(np.array([0.0, 0.0, 1.0]), z_axis)
    x_axis = _normalize(x_axis)
    y_axis = _normalize(np.cross(z_axis, x_axis))
    rotation_camera_virtual = np.column_stack([x_axis, y_axis, z_axis])

    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    rays_camera, corner_valid = camera.unproject(corners)
    if not corner_valid.all():
        raise ValueError("bbox corners are outside the Double Sphere domain")
    rays_virtual = rays_camera @ rotation_camera_virtual
    if np.any(rays_virtual[:, 2] <= _EPS):
        raise ValueError("bbox crosses the virtual camera horizon")
    slopes = np.abs(rays_virtual[:, :2] / rays_virtual[:, 2:3])
    extent = float(np.max(slopes)) * padding
    if extent <= _EPS:
        raise ValueError("bbox has no angular extent")
    principal = (image_size - 1.0) / 2.0
    focal = principal / extent
    intrinsic = np.array(
        [[focal, 0.0, principal], [0.0, focal, principal], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return VirtualCrop(camera, rotation_camera_virtual, intrinsic, image_size, padding)


def quaternion_xyzw_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    quat = np.asarray(quaternion, dtype=np.float64)
    if quat.shape != (4,):
        raise ValueError("quaternion must be [x, y, z, w]")
    return quaternion_xyzw_to_matrix_batch(quat, min_norm=_EPS)


def quaternion_xyzw_to_matrix_batch(quaternions: np.ndarray, *, min_norm=1e-8) -> np.ndarray:
    """Convert finite, non-zero XYZW quaternions to rotation matrices."""
    quat = np.asarray(quaternions, dtype=np.float64)
    norms = np.linalg.norm(quat, axis=-1)
    if np.any(~np.isfinite(norms)) or np.any(norms <= min_norm):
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


def axis_angle_to_matrix(axis_angle: np.ndarray) -> np.ndarray:
    """Convert (..., 3) axis-angle vectors to (..., 3, 3) matrices."""
    vectors = np.asarray(axis_angle, dtype=np.float64)
    if vectors.shape[-1] != 3:
        raise ValueError("axis_angle must end in three values")
    flat = vectors.reshape(-1, 3)
    output = np.empty((flat.shape[0], 3, 3), dtype=np.float64)
    identity = np.eye(3, dtype=np.float64)
    for index, vector in enumerate(flat):
        theta = float(np.linalg.norm(vector))
        if theta <= 1e-10:
            # First-order form retains useful behavior for tiny optimizer steps.
            x, y, z = vector
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
            output[index] = identity + skew
            continue
        axis = vector / theta
        x, y, z = axis
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)
        output[index] = identity + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)
    return output.reshape(vectors.shape[:-1] + (3, 3))


def mirror_left_prediction(
    points: np.ndarray,
    rotations: np.ndarray,
    translation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undo the horizontal reflection used for left-hand HGGT inputs."""
    reflection = np.diag([-1.0, 1.0, 1.0])
    pts = np.asarray(points, dtype=np.float64) @ reflection
    rots = reflection @ np.asarray(rotations, dtype=np.float64) @ reflection
    transl = reflection @ np.asarray(translation, dtype=np.float64)
    return pts, rots, transl


def compose_world_virtual(
    transform_world_body: np.ndarray,
    transform_body_camera: np.ndarray,
    transform_camera_virtual: np.ndarray,
) -> np.ndarray:
    """Apply the output contract's exact world/body/camera/virtual chain."""
    return transform_world_body @ transform_body_camera @ transform_camera_virtual


def invert_rigid(transform: np.ndarray) -> np.ndarray:
    matrix = np.asarray(transform, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError("transform must be 4x4")
    inverse = np.eye(4, dtype=np.float64)
    inverse[:3, :3] = matrix[:3, :3].T
    inverse[:3, 3] = -inverse[:3, :3] @ matrix[:3, 3]
    return inverse


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    matrix = np.asarray(transform, dtype=np.float64)
    xyz = np.asarray(points, dtype=np.float64)
    return xyz @ matrix[:3, :3].T + matrix[:3, 3]
