"""Read actual Finger wrist calibration from each selected source MCAP."""

import hashlib
import math
from pathlib import Path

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
