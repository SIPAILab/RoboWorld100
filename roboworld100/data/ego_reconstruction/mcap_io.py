"""Narrow, GT-safe MCAP input for the six-camera hand-pose pipeline.

The inference reader deliberately has a fixed topic and protobuf contract.  It
does not instantiate messages from descriptors embedded in an MCAP and it
never requests annotation or hand-tracking channels.  Ground truth is exposed
by a separate reader so evaluation data cannot accidentally enter inference.

``T_b_c`` in the camera calibration is interpreted literally as camera-to-base
(``T_body_camera``); it is not inverted.  VIO messages describe
``T_world_eef`` and the pipeline body convention is obtained with
``T_world_body = T_world_eef @ R_BODY``.
"""

from __future__ import annotations

import struct
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from .geometry import DoubleSphereCamera, quaternion_xyzw_to_matrix
from .sync import nearest_unique_indices

CAMERA_IDS = tuple(range(6))
CAMERA_NAMES = tuple(f"camera{camera_id}" for camera_id in CAMERA_IDS)
CAMERA2_ID = 2
SYNC_TOLERANCE_NS = 1_000_000

VIO_TOPIC = "/robot0/vio/eef_pose"
CAMERA_IMAGE_TOPICS = {
    camera_id: f"/robot0/sensor/camera{camera_id}/compressed" for camera_id in CAMERA_IDS
}
CAMERA_INFO_TOPICS = {
    camera_id: f"/robot0/sensor/camera{camera_id}/camera_info" for camera_id in CAMERA_IDS
}
GT_TOPICS = {
    "left": "/robot0/handtracking/left",
    "right": "/robot0/handtracking/right",
}

INFERENCE_TOPICS = frozenset(
    [VIO_TOPIC, *CAMERA_IMAGE_TOPICS.values(), *CAMERA_INFO_TOPICS.values()]
)

# These checks intentionally cover both current capture names and likely
# historical spellings.  They are checked before the generic allowlist so a
# request fails with an explicit data-leak error instead of an "unknown topic".
_FORBIDDEN_TOPIC_MARKERS = (
    "/handtracking",
    "/handtracking_raw",
    "/pre/hand_keypoints2d",
    "/annotation",
    "/annotations",
    "/label",
    "/labels",
)

EXPECTED_SCHEMAS = {
    **{topic: "foxglove.CompressedImage" for topic in CAMERA_IMAGE_TOPICS.values()},
    **{topic: "foxglove.CameraCalibration" for topic in CAMERA_INFO_TOPICS.values()},
    VIO_TOPIC: "foxglove.PoseInFrame",
    **{topic: "foxglove.HandPointFrameInfo" for topic in GT_TOPICS.values()},
}

# Homogeneous version of the dataset's EEF-to-body convention rotation.
R_BODY = np.eye(4, dtype=np.float64)
R_BODY[:3, :3] = np.array(
    [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


@dataclass(frozen=True)
class RawRecord:
    topic: str
    schema_name: str
    log_time_ns: int
    publish_time_ns: int
    data: bytes


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: int
    camera: DoubleSphereCamera
    transform_body_camera: np.ndarray

    def __post_init__(self) -> None:
        transform = np.asarray(self.transform_body_camera, dtype=np.float64)
        if transform.shape != (4, 4):
            raise ValueError("transform_body_camera must have shape (4, 4)")
        object.__setattr__(self, "transform_body_camera", transform)


@dataclass(frozen=True)
class VioPose:
    timestamp_ns: int
    transform_world_eef: np.ndarray
    transform_world_body: np.ndarray


@dataclass(frozen=True)
class CaptureTimeline:
    """Selected camera2 anchors and nearest indices for cameras 0..5 and VIO."""

    timestamp_ns: np.ndarray
    camera_indices: np.ndarray
    vio_indices: np.ndarray

    @property
    def camera_mask(self) -> np.ndarray:
        return self.camera_indices >= 0

    @property
    def vio_mask(self) -> np.ndarray:
        return self.vio_indices >= 0

    @property
    def fully_synchronized(self) -> np.ndarray:
        return self.vio_mask & self.camera_mask.all(axis=1)


@dataclass(frozen=True)
class CaptureData:
    path: Path
    # Timestamp arrays only.  Compressed payloads are intentionally streamed
    # in a separate MCAP pass by iter_decoded_images().
    camera_samples: Mapping[str, np.ndarray]
    calibrations: Mapping[str, CameraCalibration]
    vio: tuple[VioPose, ...]
    timeline: CaptureTimeline


@dataclass(frozen=True)
class GroundTruthSample:
    timestamp_ns: int
    side: str
    is_valid: bool
    joints_3d: np.ndarray
    bone_names: tuple[str, ...]
    global_orientations_xyzw: np.ndarray


def _is_forbidden_topic(topic: str) -> bool:
    lowered = topic.lower()
    return any(marker in lowered for marker in _FORBIDDEN_TOPIC_MARKERS)


def _validate_inference_topics(topics: Iterable[str]) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(str(topic) for topic in topics))
    forbidden = [topic for topic in requested if _is_forbidden_topic(topic)]
    if forbidden:
        raise PermissionError(
            "InferenceCaptureReader refuses ground-truth/annotation topic(s): "
            + ", ".join(forbidden)
        )
    unknown = [topic for topic in requested if topic not in INFERENCE_TOPICS]
    if unknown:
        raise ValueError("topic(s) are outside the inference allowlist: " + ", ".join(unknown))
    return requested


def _varint(buffer: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while offset < len(buffer) and shift < 70:
        byte = buffer[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7
    raise ValueError("truncated or overlong protobuf varint")


def _protobuf_fields(buffer: bytes) -> Iterator[tuple[int, int, Any]]:
    """Yield protobuf fields without consulting embedded MCAP descriptors."""
    offset = 0
    while offset < len(buffer):
        tag, offset = _varint(buffer, offset)
        number, wire_type = tag >> 3, tag & 7
        if number == 0:
            raise ValueError("protobuf field number zero is invalid")
        if wire_type == 0:
            value, offset = _varint(buffer, offset)
        elif wire_type == 1:
            if offset + 8 > len(buffer):
                raise ValueError("truncated protobuf fixed64 field")
            value = buffer[offset : offset + 8]
            offset += 8
        elif wire_type == 2:
            length, offset = _varint(buffer, offset)
            end = offset + length
            if end > len(buffer):
                raise ValueError("truncated protobuf length-delimited field")
            value = buffer[offset:end]
            offset = end
        elif wire_type == 5:
            if offset + 4 > len(buffer):
                raise ValueError("truncated protobuf fixed32 field")
            value = buffer[offset : offset + 4]
            offset += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        yield number, wire_type, value


def _field_values(buffer: bytes) -> dict[int, list[tuple[int, Any]]]:
    fields: dict[int, list[tuple[int, Any]]] = {}
    for number, wire_type, value in _protobuf_fields(buffer):
        fields.setdefault(number, []).append((wire_type, value))
    return fields


def _last_bytes(fields: Mapping[int, list[tuple[int, Any]]], number: int) -> bytes:
    values = fields.get(number, [])
    if not values:
        return b""
    wire_type, value = values[-1]
    if wire_type != 2:
        raise ValueError(f"protobuf field {number} is not length-delimited")
    return bytes(value)


def _last_varint(fields: Mapping[int, list[tuple[int, Any]]], number: int) -> int:
    values = fields.get(number, [])
    if not values:
        return 0
    wire_type, value = values[-1]
    if wire_type != 0:
        raise ValueError(f"protobuf field {number} is not a varint")
    return int(value)


def _last_uint32(fields: Mapping[int, list[tuple[int, Any]]], number: int) -> int:
    """Read protobuf uint32/fixed32 while tolerating historical schemas."""
    values = fields.get(number, [])
    if not values:
        return 0
    wire_type, value = values[-1]
    if wire_type == 0:
        return int(value)
    if wire_type == 5:
        return int(struct.unpack("<I", value)[0])
    raise ValueError(f"protobuf field {number} is not uint32/fixed32")


def _repeated_doubles(fields: Mapping[int, list[tuple[int, Any]]], number: int) -> list[float]:
    result: list[float] = []
    for wire_type, value in fields.get(number, []):
        if wire_type == 1:
            result.append(struct.unpack("<d", value)[0])
        elif wire_type == 2:
            raw = bytes(value)
            if len(raw) % 8:
                raise ValueError(f"packed double field {number} has invalid length {len(raw)}")
            result.extend(item[0] for item in struct.iter_unpack("<d", raw))
        else:
            raise ValueError(f"protobuf field {number} is not repeated double")
    return result


def _xyz_from_bytes(buffer: bytes) -> np.ndarray:
    fields = _field_values(buffer)
    values = []
    for number in (1, 2, 3):
        raw = fields.get(number, [])
        values.append(struct.unpack("<d", raw[-1][1])[0] if raw else 0.0)
    return np.asarray(values, dtype=np.float64)


def _quat_from_bytes(buffer: bytes) -> np.ndarray:
    fields = _field_values(buffer)
    values = []
    for number in (1, 2, 3, 4):
        raw = fields.get(number, [])
        values.append(struct.unpack("<d", raw[-1][1])[0] if raw else (1.0 if number == 4 else 0.0))
    return np.asarray(values, dtype=np.float64)


def transform_from_translation_quaternion(values: Sequence[float]) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (7,):
        raise ValueError(f"expected [tx,ty,tz,qx,qy,qz,qw], got shape {values.shape}")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_xyzw_to_matrix(values[3:])
    transform[:3, 3] = values[:3]
    return transform


def parse_compressed_image(message: bytes | Any) -> tuple[bytes, str]:
    if not isinstance(message, (bytes, bytearray, memoryview)):
        return bytes(message.data), str(message.format)
    fields = _field_values(bytes(message))
    return _last_bytes(fields, 2), _last_bytes(fields, 3).decode("utf-8", "replace")


def parse_camera_calibration(message: bytes | Any, camera_id: int) -> CameraCalibration:
    """Parse the fixed foxglove.CameraCalibration contract."""
    if isinstance(message, (bytes, bytearray, memoryview)):
        fields = _field_values(bytes(message))
        width = _last_uint32(fields, 2)
        height = _last_uint32(fields, 3)
        model = _last_bytes(fields, 4).decode("utf-8", "replace")
        distortion = _repeated_doubles(fields, 5)
        intrinsic = _repeated_doubles(fields, 6)
        transform_values = _repeated_doubles(fields, 10)
    else:
        width = int(message.width)
        height = int(message.height)
        model = str(message.distortion_model)
        distortion = [float(value) for value in message.D]
        intrinsic = [float(value) for value in message.K]
        transform_values = [float(value) for value in message.T_b_c]

    if model.strip().lower() not in {"ds", "double_sphere", "double sphere"}:
        raise ValueError(f"camera{camera_id} is not Double Sphere: {model!r}")
    if len(distortion) >= 6:
        # Ego6 records D=[fx,fy,cx,cy,xi,alpha].  K is retained in some
        # recordings but D is the authoritative DS calibration.
        fx, fy, cx, cy, xi, alpha = distortion[:6]
    elif len(intrinsic) == 9 and len(distortion) >= 2:
        fx, fy, cx, cy = intrinsic[0], intrinsic[4], intrinsic[2], intrinsic[5]
        xi, alpha = distortion[-2:]
    else:
        raise ValueError(f"camera{camera_id} has incomplete Double Sphere intrinsics")
    if width <= 0 or height <= 0:
        raise ValueError(f"camera{camera_id} has invalid resolution {width}x{height}")
    transform = transform_from_translation_quaternion(transform_values)
    camera = DoubleSphereCamera(fx, fy, cx, cy, xi, alpha, width, height)
    return CameraCalibration(camera_id, camera, transform)


def parse_vio_pose(message: bytes | Any, timestamp_ns: int) -> VioPose:
    """Parse PoseInFrame and apply the fixed EEF-to-body convention."""
    if isinstance(message, (bytes, bytearray, memoryview)):
        fields = _field_values(bytes(message))
        pose_fields = _field_values(_last_bytes(fields, 3))
        position = _xyz_from_bytes(_last_bytes(pose_fields, 1))
        quaternion = _quat_from_bytes(_last_bytes(pose_fields, 2))
    else:
        position = np.array(
            [message.pose.position.x, message.pose.position.y, message.pose.position.z],
            dtype=np.float64,
        )
        quaternion = np.array(
            [
                message.pose.orientation.x,
                message.pose.orientation.y,
                message.pose.orientation.z,
                message.pose.orientation.w,
            ],
            dtype=np.float64,
        )
    world_eef = np.eye(4, dtype=np.float64)
    world_eef[:3, :3] = quaternion_xyzw_to_matrix(quaternion)
    world_eef[:3, 3] = position
    return VioPose(int(timestamp_ns), world_eef, world_eef @ R_BODY)


def build_timeline(
    camera_samples: Mapping[str, np.ndarray],
    vio: Sequence[VioPose],
    *,
    max_delta_ns: int = SYNC_TOLERANCE_NS,
) -> CaptureTimeline:
    anchors = np.asarray(camera_samples["camera2"], dtype=np.int64)
    camera_indices = np.full((anchors.size, len(CAMERA_IDS)), -1, dtype=np.int64)
    for camera_id, camera_name in zip(CAMERA_IDS, CAMERA_NAMES):
        timestamps = np.asarray(camera_samples[camera_name], dtype=np.int64)
        if camera_id == CAMERA2_ID:
            camera_indices[:, camera_id] = np.arange(anchors.size, dtype=np.int64)
        else:
            camera_indices[:, camera_id] = nearest_unique_indices(
                anchors, timestamps, max_delta_ns=max_delta_ns
            )
    vio_timestamps = np.asarray([pose.timestamp_ns for pose in vio], dtype=np.int64)
    vio_indices = nearest_unique_indices(anchors, vio_timestamps, max_delta_ns=max_delta_ns)
    return CaptureTimeline(anchors, camera_indices, vio_indices)


def sample_timeline(timeline: CaptureTimeline, output_fps: float) -> CaptureTimeline:
    """Select a real, fully synchronized frame timeline at ``output_fps``.

    Sampling is performed only from camera2 frames that already have all six
    cameras and a VIO pose within the synchronization tolerance.  It therefore
    never creates duplicate camera frames or synthetic VIO poses.  Requested
    rates above the available synchronized VIO rate are rejected.
    """
    fps = float(output_fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("output_fps must be finite and positive")

    eligible = np.flatnonzero(timeline.fully_synchronized)
    if eligible.size < 2:
        raise ValueError("fewer than two fully synchronized camera/VIO frames are available")
    timestamps = timeline.timestamp_ns[eligible]
    positive_deltas = np.diff(timestamps)
    positive_deltas = positive_deltas[positive_deltas > 0]
    if not positive_deltas.size:
        raise ValueError("fully synchronized frame timestamps must be strictly increasing")

    native_period_ns = float(np.median(positive_deltas))
    requested_period_ns = 1_000_000_000.0 / fps
    # Allow ordinary clock jitter and integer-FPS rounding around the native
    # cadence, but never pretend that a 15 Hz VIO stream can provide 30 Hz poses.
    if requested_period_ns < native_period_ns * 0.95:
        native_fps = 1_000_000_000.0 / native_period_ns
        raise ValueError(
            f"requested output FPS {fps:g} exceeds synchronized VIO rate {native_fps:.3f} FPS"
        )

    if requested_period_ns <= native_period_ns * 1.05:
        selected = eligible
    else:
        start_ns = int(timestamps[0])
        bucket = np.rint((timestamps.astype(np.float64) - start_ns) / requested_period_ns).astype(
            np.int64
        )
        selected_positions: list[int] = []
        for bucket_id in np.unique(bucket):
            positions = np.flatnonzero(bucket == bucket_id)
            target_ns = start_ns + float(bucket_id) * requested_period_ns
            nearest = positions[
                int(np.argmin(np.abs(timestamps[positions].astype(np.float64) - target_ns)))
            ]
            selected_positions.append(int(nearest))
        selected = eligible[np.asarray(selected_positions, dtype=np.int64)]

    return CaptureTimeline(
        timestamp_ns=timeline.timestamp_ns[selected],
        camera_indices=timeline.camera_indices[selected],
        vio_indices=timeline.vio_indices[selected],
    )


def _default_record_source(path: Path, topics: tuple[str, ...]) -> Iterator[RawRecord]:
    try:
        from mcap.reader import make_reader
    except ImportError as exc:  # pragma: no cover - exercised in deployed environment
        raise RuntimeError("reading MCAP files requires the 'mcap' package") from exc

    with path.open("rb") as stream:
        reader = make_reader(stream)
        for schema, channel, message in reader.iter_messages(topics=list(topics)):
            yield RawRecord(
                topic=str(channel.topic),
                schema_name=str(schema.name if schema is not None else ""),
                log_time_ns=int(message.log_time),
                publish_time_ns=int(message.publish_time),
                data=bytes(message.data),
            )


def _camera_id_from_topic(topic: str) -> int:
    for camera_id in CAMERA_IDS:
        if topic in (CAMERA_IMAGE_TOPICS[camera_id], CAMERA_INFO_TOPICS[camera_id]):
            return camera_id
    raise ValueError(f"not a fixed Ego6 camera topic: {topic}")


def _check_schema(record: RawRecord) -> None:
    expected = EXPECTED_SCHEMAS.get(record.topic)
    if expected is not None and record.schema_name and record.schema_name != expected:
        raise ValueError(
            f"topic {record.topic} uses schema {record.schema_name!r}, expected {expected!r}"
        )


def _normalize_h264_bytestream(data: bytes) -> bytes:
    if not data or data.startswith((b"\x00\x00\x01", b"\x00\x00\x00\x01")):
        return data
    output = bytearray()
    offset = 0
    while offset + 4 <= len(data):
        nal_length = int.from_bytes(data[offset : offset + 4], "big")
        offset += 4
        if nal_length <= 0 or offset + nal_length > len(data):
            output.clear()
            break
        output.extend(b"\x00\x00\x00\x01")
        output.extend(data[offset : offset + nal_length])
        offset += nal_length
    if output and offset == len(data):
        return bytes(output)
    if data and data[0] & 0x1F in {1, 2, 3, 4, 5, 6, 7, 8, 9, 12}:
        return b"\x00\x00\x00\x01" + data
    return data


class StatefulImageDecoder:
    """Stateful compressed-image decoder; create exactly one per camera.

    H.264 decode state and its timestamp queue are never shared across camera
    topics.  A packet that produces no frame produces no output; the decoder
    does not substitute a previous image.
    """

    def __init__(self) -> None:
        self._codec: Any | None = None
        self._pending_timestamps: deque[int] = deque()

    def _ensure_codec(self) -> Any:
        if self._codec is None:
            try:
                import av
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError("H.264 decoding requires PyAV ('av')") from exc
            self._codec = av.CodecContext.create("h264", "r")
        return self._codec

    def decode(
        self, data: bytes, format_hint: str, timestamp_ns: int
    ) -> list[tuple[int, np.ndarray]]:
        hint = format_hint.lower()
        is_jpeg = "jpeg" in hint or "jpg" in hint or data.startswith(b"\xff\xd8\xff")
        if is_jpeg:
            try:
                import cv2
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError("JPEG decoding requires OpenCV ('cv2')") from exc
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            return [] if image is None else [(int(timestamp_ns), image)]

        codec = self._ensure_codec()
        self._pending_timestamps.append(int(timestamp_ns))
        try:
            import av

            frames = codec.decode(av.Packet(_normalize_h264_bytestream(data)))
        except Exception:
            # A corrupt packet is missing data, not permission to reuse a
            # previous frame.  Discard its pending association if possible.
            if self._pending_timestamps:
                self._pending_timestamps.pop()
            return []
        # Captures are low-latency Annex-B streams without B-frame reordering.
        # If a leading P packet cannot be decoded before the first IDR it is a
        # genuinely missing frame; keeping its timestamp would falsely assign
        # the later IDR image to that missing boundary sample.
        if not frames:
            if self._pending_timestamps:
                self._pending_timestamps.pop()
            return []
        decoded: list[tuple[int, np.ndarray]] = []
        for frame in frames:
            frame_time = (
                self._pending_timestamps.popleft()
                if self._pending_timestamps
                else int(timestamp_ns)
            )
            decoded.append((frame_time, frame.to_ndarray(format="bgr24")))
        return decoded

    def flush(self) -> list[tuple[int, np.ndarray]]:
        if self._codec is None:
            return []
        try:
            frames = self._codec.decode(None)
        except Exception:
            frames = []
        decoded = []
        for frame in frames:
            timestamp = self._pending_timestamps.popleft() if self._pending_timestamps else -1
            decoded.append((timestamp, frame.to_ndarray(format="bgr24")))
        self._pending_timestamps.clear()
        return decoded


class InferenceCaptureReader:
    """Read only inference-safe topics from one Ego6 capture."""

    def __init__(
        self,
        path: str | Path,
        *,
        decoder_factory: Callable[[int], Any] | None = None,
        record_source: Callable[[Path, tuple[str, ...]], Iterable[RawRecord]] | None = None,
    ) -> None:
        self.path = Path(path)
        self._decoder_factory = decoder_factory or (lambda _camera_id: StatefulImageDecoder())
        self._record_source = record_source or _default_record_source

    @property
    def allowed_topics(self) -> frozenset[str]:
        return INFERENCE_TOPICS

    def iter_raw(self, topics: Iterable[str]) -> Iterator[RawRecord]:
        """Yield raw records after applying the inference allowlist."""
        checked = _validate_inference_topics(topics)
        for record in self._record_source(self.path, checked):
            if record.topic not in checked:
                raise RuntimeError(f"record source returned unrequested topic {record.topic}")
            _check_schema(record)
            yield record

    def read(
        self,
        *,
        require_complete: bool = True,
        output_fps: float | None = None,
    ) -> CaptureData:
        timestamps: dict[str, list[int]] = {name: [] for name in CAMERA_NAMES}
        calibrations: dict[str, CameraCalibration] = {}
        vio: list[VioPose] = []
        for record in self.iter_raw(INFERENCE_TOPICS):
            if record.topic == VIO_TOPIC:
                vio.append(parse_vio_pose(record.data, record.log_time_ns))
            elif record.topic in CAMERA_IMAGE_TOPICS.values():
                camera_id = _camera_id_from_topic(record.topic)
                timestamps[f"camera{camera_id}"].append(record.log_time_ns)
            elif record.topic in CAMERA_INFO_TOPICS.values():
                camera_id = _camera_id_from_topic(record.topic)
                calibrations[f"camera{camera_id}"] = parse_camera_calibration(
                    record.data, camera_id
                )

        arrays = {
            name: np.asarray(sorted(values), dtype=np.int64) for name, values in timestamps.items()
        }
        vio.sort(key=lambda sample: sample.timestamp_ns)
        if require_complete:
            missing_images = [name for name, values in arrays.items() if not values.size]
            missing_calibrations = [name for name in CAMERA_NAMES if name not in calibrations]
            if missing_images or missing_calibrations or not vio:
                raise RuntimeError(
                    "incomplete capture; missing image timelines="
                    f"{missing_images}, calibrations={missing_calibrations}, vio={not bool(vio)}"
                )
        timeline = build_timeline(arrays, vio)
        if output_fps is not None:
            timeline = sample_timeline(timeline, output_fps)
        return CaptureData(self.path, arrays, calibrations, tuple(vio), timeline)

    def iter_decoded_images(
        self,
        camera_ids: Iterable[int] = CAMERA_IDS,
    ) -> Iterator[tuple[int, int, np.ndarray]]:
        """Stream ``(camera_id, log_time_ns, bgr)`` without caching payloads."""
        selected = tuple(dict.fromkeys(int(camera_id) for camera_id in camera_ids))
        invalid = [camera_id for camera_id in selected if camera_id not in CAMERA_IDS]
        if invalid:
            raise ValueError(f"camera ids outside 0..5: {invalid}")
        decoders = {camera_id: self._decoder_factory(camera_id) for camera_id in selected}
        topics = tuple(CAMERA_IMAGE_TOPICS[camera_id] for camera_id in selected)
        for record in self.iter_raw(topics):
            camera_id = _camera_id_from_topic(record.topic)
            data, format_hint = parse_compressed_image(record.data)
            for timestamp_ns, image in decoders[camera_id].decode(
                data, format_hint, record.log_time_ns
            ):
                yield camera_id, int(timestamp_ns), image
        for camera_id in selected:
            for timestamp_ns, image in decoders[camera_id].flush():
                if timestamp_ns >= 0:
                    yield camera_id, int(timestamp_ns), image


def _parse_hand_sample(message: bytes | Any, timestamp_ns: int, side: str) -> GroundTruthSample:
    if isinstance(message, (bytes, bytearray, memoryview)):
        fields = _field_values(bytes(message))
        is_valid = bool(_last_varint(fields, 3))
        bone_payloads = [bytes(value) for wire, value in fields.get(2, []) if wire == 2]
        names: list[str] = []
        joints: list[np.ndarray] = []
        orientations: list[np.ndarray] = []
        for payload in bone_payloads:
            bone_fields = _field_values(payload)
            names.append(_last_bytes(bone_fields, 1).decode("utf-8", "replace"))
            global_fields = _field_values(_last_bytes(bone_fields, 3))
            joints.append(_xyz_from_bytes(_last_bytes(global_fields, 1)))
            orientations.append(_quat_from_bytes(_last_bytes(global_fields, 4)))
    else:
        is_valid = bool(message.is_valid)
        names = [str(bone.bone_name) for bone in message.bone_data]
        joints = [
            np.array(
                [bone.to_global.position.x, bone.to_global.position.y, bone.to_global.position.z],
                dtype=np.float64,
            )
            for bone in message.bone_data
        ]
        orientations = [
            np.array(
                [
                    bone.to_global.orientation.x,
                    bone.to_global.orientation.y,
                    bone.to_global.orientation.z,
                    bone.to_global.orientation.w,
                ],
                dtype=np.float64,
            )
            for bone in message.bone_data
        ]
    if is_valid and len(joints) != 21:
        raise ValueError(f"valid {side} ground truth has {len(joints)} joints, expected 21")
    if not is_valid:
        joint_array = np.full((21, 3), np.nan, dtype=np.float64)
        orientation_array = np.full((21, 4), np.nan, dtype=np.float64)
    else:
        joint_array = np.asarray(joints, dtype=np.float64)
        orientation_array = np.asarray(orientations, dtype=np.float64)
    return GroundTruthSample(
        int(timestamp_ns), side, is_valid, joint_array, tuple(names), orientation_array
    )


class GroundTruthReader:
    """Evaluation-only reader for the two hand-tracking channels."""

    def __init__(
        self,
        path: str | Path,
        *,
        record_source: Callable[[Path, tuple[str, ...]], Iterable[RawRecord]] | None = None,
    ) -> None:
        self.path = Path(path)
        self._record_source = record_source or _default_record_source

    def iter_samples(self, sides: Iterable[str] = ("left", "right")) -> Iterator[GroundTruthSample]:
        selected = tuple(dict.fromkeys(str(side) for side in sides))
        invalid = [side for side in selected if side not in GT_TOPICS]
        if invalid:
            raise ValueError(f"unknown hand side(s): {invalid}")
        topics = tuple(GT_TOPICS[side] for side in selected)
        for record in self._record_source(self.path, topics):
            if record.topic not in topics:
                raise RuntimeError(f"record source returned unrequested topic {record.topic}")
            _check_schema(record)
            side = "left" if record.topic == GT_TOPICS["left"] else "right"
            yield _parse_hand_sample(record.data, record.log_time_ns, side)

    def read(self) -> dict[str, tuple[GroundTruthSample, ...]]:
        samples: dict[str, list[GroundTruthSample]] = {"left": [], "right": []}
        for sample in self.iter_samples():
            samples[sample.side].append(sample)
        for side in samples:
            samples[side].sort(key=lambda sample: sample.timestamp_ns)
        return {side: tuple(values) for side, values in samples.items()}


__all__ = [
    "CAMERA_IDS",
    "CAMERA_IMAGE_TOPICS",
    "CAMERA_INFO_TOPICS",
    "GT_TOPICS",
    "INFERENCE_TOPICS",
    "VIO_TOPIC",
    "R_BODY",
    "CameraCalibration",
    "CaptureData",
    "CaptureTimeline",
    "GroundTruthReader",
    "GroundTruthSample",
    "InferenceCaptureReader",
    "RawRecord",
    "StatefulImageDecoder",
    "VioPose",
    "build_timeline",
    "sample_timeline",
    "parse_camera_calibration",
    "parse_vio_pose",
    "quaternion_xyzw_to_matrix",
    "transform_from_translation_quaternion",
]
