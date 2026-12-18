"""Timestamp alignment and MCAP decoding shared by bimanual DAS devices."""

import hashlib
import math
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..calibration import calibrate_gripper, raw_gripper
from ..contracts import letterbox, relative_pose_9d, resize
from ..ego_reconstruction.geometry import quaternion_xyzw_to_matrix_batch
from ..ego_reconstruction.mcap_io import _protobuf_fields as _parse_fields
from .base import PlatformDataAdapter, Source


def _double(raw: bytes) -> float:
    return float(struct.unpack("<d", raw)[0])


def _vec3(data: bytes) -> list[float]:
    values = {
        field: _double(value)
        for field, wire, value in _parse_fields(data)
        if wire == 1 and field in (1, 2, 3)
    }
    return [values.get(1, 0.0), values.get(2, 0.0), values.get(3, 0.0)]


def _quat_xyzw(data: bytes) -> list[float]:
    values = {
        field: _double(value)
        for field, wire, value in _parse_fields(data)
        if wire == 1 and field in (1, 2, 3, 4)
    }
    return [values.get(1, 0.0), values.get(2, 0.0), values.get(3, 0.0), values.get(4, 1.0)]


def _parse_pose_in_frame(data: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    position = None
    quat = None
    for field, wire, value in _parse_fields(data):
        if field != 3 or wire != 2:
            continue
        for pose_field, pose_wire, pose_value in _parse_fields(value):
            if pose_field == 1 and pose_wire == 2:
                position = _vec3(pose_value)
            elif pose_field == 2 and pose_wire == 2:
                quat = _quat_xyzw(pose_value)
    if position is None or quat is None:
        return None
    return np.asarray(position, dtype=np.float32), np.asarray(quat, dtype=np.float32)


def _parse_magnetic_encoder(data: bytes) -> float | None:
    for field, wire, value in _parse_fields(data):
        if field == 3 and wire == 1:
            return _double(value)
    return None


def _parse_compressed_image(data: bytes) -> tuple[str | None, bytes | None]:
    fmt = None
    payload = None
    for field, wire, value in _parse_fields(data):
        if field == 2 and wire == 2:
            payload = value
        elif field == 3 and wire == 2:
            fmt = value.decode("utf-8", "replace")
    return fmt, payload


def nearest_indices(times_ns, query_ns, tolerance_ns=None):
    times = np.asarray(times_ns, dtype=np.int64)
    query = np.asarray(query_ns, dtype=np.int64)
    if times.ndim != 1 or not len(times) or np.any(times[1:] < times[:-1]):
        raise ValueError("expected a nonempty ordered stream")
    after = np.minimum(np.searchsorted(times, query), len(times) - 1)
    before = np.maximum(after - 1, 0)
    indices = np.where(abs(times[before] - query) <= abs(times[after] - query), before, after)
    if tolerance_ns is not None and np.any(abs(times[indices] - query) > tolerance_ns):
        raise ValueError("nearest timestamp exceeds the 40 ms synchronization tolerance")
    return indices


class DasAdapter(PlatformDataAdapter):
    action_dim, fps = 20, 15
    tolerance_ns = None
    topics: dict

    def discover(self, root):
        root = Path(root)
        mcaps = sorted(root.glob("*.mcap"))
        if mcaps:
            return [Source(path.name, path) for path in mcaps]
        from .lerobot import is_lerobot_dataset

        if is_lerobot_dataset(root):
            return super().discover(root)
        return []

    def read(self, source, config):
        if source.path.is_dir():
            return super().read(source, config)
        import av
        from mcap.reader import make_reader

        topics = {**self.topics, **config.get("topics", {})}
        keys = {topic: key for key, topic in topics.items()}
        streams = defaultdict(list)
        decoders = {key: av.CodecContext.create("h264", "r") for key in self.views}
        with source.path.open("rb") as stream:
            for _, channel, message in make_reader(stream).iter_messages(topics=list(keys)):
                key = keys[channel.topic]
                if key in decoders:
                    fmt, payload = _parse_compressed_image(message.data)
                    if fmt == "h264" and payload:
                        try:
                            decoded = decoders[key].decode(av.Packet(payload))
                        except av.error.InvalidDataError:
                            if self.platform == "finger":
                                continue
                            raise
                        for frame in decoded:
                            rgb = frame.to_ndarray(format="rgb24")
                            if self.platform == "finger":
                                rgb = letterbox(rgb, 320, 260)
                            else:
                                rgb = resize(rgb, round(rgb.shape[1] * 256 / rgb.shape[0]), 256)
                            streams[key].append((message.log_time, rgb))
                else:
                    value = (
                        _parse_pose_in_frame(message.data)
                        if key.endswith("_pose")
                        else _parse_magnetic_encoder(message.data)
                    )
                    if value is not None:
                        if key.endswith("_pose"):
                            value = np.concatenate(value)
                        streams[key].append((message.log_time, value))
        if self.platform == "finger":
            calibration = extract(source.path)
        else:
            calibration = None
        fields = self.align_streams(streams)
        if calibration:
            fields["camera_calibration"] = calibration
        return fields

    def align_streams(self, streams):
        required = [*self.views, "left_pose", "right_pose"]
        if self.tolerance_ns is not None:
            required += ["left_gripper", "right_gripper"]
        if any(not len(streams.get(k, [])) for k in required):
            raise ValueError("missing required DAS stream")
        times = {
            k: np.array([t for t, _ in records], dtype=np.int64)
            for k, records in streams.items()
            if len(records)
        }
        start, end = max(times[k][0] for k in required), min(times[k][-1] for k in required)
        target = np.arange(start, end + 1, round(1e9 / self.fps), dtype=np.int64)
        if len(target) < 2:
            raise ValueError("fewer than two common DAS frames")
        fields = {"timestamps_ns": target}
        for key, ts in times.items():
            indices = nearest_indices(ts, target, self.tolerance_ns)
            fields[key] = np.stack([streams[key][i][1] for i in indices])
        return fields

    def transform(self, fields, source_episode_id, config=None):
        for ep in super().transform(fields, source_episode_id, config):
            if "camera_calibration" in fields:
                ep.metadata["camera_calibration"] = fields["camera_calibration"]
            yield ep

    def actions(self, fields, config):
        arms = []
        for side in ("left", "right"):
            pose = np.asarray(fields[f"{side}_pose"])
            n = len(fields["timestamps_ns"])
            if pose.shape != (n, 7):
                raise ValueError("DAS poses require aligned xyz + xyzw rows")
            mats = np.tile(np.eye(4), (n, 1, 1))
            mats[:, :3, :3] = quaternion_xyzw_to_matrix_batch(pose[:, 3:])
            mats[:, :3, 3] = pose[:, :3]
            grip = fields.get(f"{side}_gripper")
            if grip is None and self.platform == "gripper":
                opening = np.zeros(n)
            elif self.platform == "finger":
                opening = raw_gripper(grip)
            else:
                closed, opened = config.get(f"{side}_gripper_range", (0.0, 0.1))
                opening = calibrate_gripper(grip, closed, opened)
            if opening.shape != (n,):
                raise ValueError("gripper must provide one scalar per frame")
            arms.extend([relative_pose_9d(mats[:-1], mats[1:]), opening[:-1, None]])
        return np.concatenate(arms, axis=1)


TOPICS = tuple(f"/robot{i}/sensor/camera0/camera_info" for i in (1, 2))


def normalize_recorded_cameras(messages):
    cameras = []
    for topic in TOPICS:
        if topic not in messages:
            raise ValueError(f"missing recorded wrist calibration: {topic}")
        value = messages[topic]
        data = value["data"]
        params = [float(x) for x in data.get("D", [])]
        if (
            data.get("distortion_model") != "ds"
            or len(params) != 6
            or not all(math.isfinite(x) for x in params)
        ):
            raise ValueError(f"unsupported recorded calibration: {topic}")
        cameras.append(
            dict(
                topic=topic,
                model="ds",
                width=int(data["width"]),
                height=int(data["height"]),
                parameters=params,
                payload_sha256=value["payload_sha256"],
                schema_sha256=value["schema_sha256"],
            )
        )
    return cameras


def _decoder(schema):
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    files = descriptor_pb2.FileDescriptorSet.FromString(schema.data)
    pool = descriptor_pool.DescriptorPool()
    remaining = list(files.file)
    while remaining:
        later = []
        for file in remaining:
            try:
                pool.AddSerializedFile(file.SerializeToString())
            except (KeyError, TypeError):
                later.append(file)
        if len(later) == len(remaining):
            raise ValueError("unresolved calibration protobuf dependencies")
        remaining = later
    return message_factory.GetMessageClass(pool.FindMessageTypeByName(schema.name))


def extract(path):
    from google.protobuf import json_format
    from mcap.reader import make_reader

    messages = {}
    classes = {}
    with Path(path).open("rb") as stream:
        for schema, channel, message in make_reader(stream).iter_messages(topics=list(TOPICS)):
            if channel.topic in messages:
                continue
            if schema.encoding != "protobuf":
                raise ValueError("calibration encoding must be protobuf")
            key = hashlib.sha256(schema.data).hexdigest()
            if key not in classes:
                classes[key] = _decoder(schema)
            decoded = classes[key].FromString(message.data)
            messages[channel.topic] = dict(
                data=json_format.MessageToDict(decoded, preserving_proto_field_name=True),
                schema_sha256=key,
                payload_sha256=hashlib.sha256(message.data).hexdigest(),
                log_time=message.log_time,
            )
            if len(messages) == len(TOPICS):
                break
    return normalize_recorded_cameras(messages)


class GripperAdapter(DasAdapter):
    platform = "gripper"
    topics = {
        "left_image": "/robot0/sensor/camera0/compressed",
        "right_image": "/robot1/sensor/camera0/compressed",
        "left_pose": "/robot0/vio/eef_pose",
        "right_pose": "/robot1/vio/eef_pose",
        "left_gripper": "/robot0/sensor/magnetic_encoder",
        "right_gripper": "/robot1/sensor/magnetic_encoder",
    }


class FingerAdapter(DasAdapter):
    platform = "finger"
    tolerance_ns = 40_000_000
    topics = {
        "cam1_image": "/robot0/sensor/camera1/compressed",
        "cam4_image": "/robot0/sensor/camera4/compressed",
        "finger1_image": "/robot1/sensor/camera0/compressed",
        "finger2_image": "/robot2/sensor/camera0/compressed",
        "left_pose": "/robot1/finger/eef_pose",
        "right_pose": "/robot2/finger/eef_pose",
        "left_gripper": "/robot1/sensor/magnetic_encoder",
        "right_gripper": "/robot2/sensor/magnetic_encoder",
    }
