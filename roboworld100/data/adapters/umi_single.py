"""15 Hz nearest-unique UMI demonstrations with calibrated opening width."""

import json
import pickle
from pathlib import Path

import numpy as np

from ..calibration import calibrate_gripper
from ..contracts import relative_pose_9d
from ..ego_reconstruction.geometry import axis_angle_to_matrix
from ._das import nearest_indices
from .base import PlatformDataAdapter, Source
from .readers import decode_video, read_rows


class UmiAdapter(PlatformDataAdapter):
    platform, action_dim, fps = "umi_single", 10, 15

    def discover(self, root):
        root = Path(root)
        path = root / "dataset_plan.pkl"
        if not path.exists():
            return super().discover(root)
        # The native UMI plan is a trusted Python pickle.
        with path.open("rb") as stream:
            plan = pickle.load(stream)
        return [
            Source(Path(item["cameras"][0]["video_path"]).parts[0], root, item) for item in plan
        ]

    def gripper_range(self, planned):
        # A native device calibration takes precedence over a fitted width range.
        roots = {src.path for src, _ in planned if "grippers" in src.record}
        ranges = set()
        for root in roots:
            for parent in (root / "demos", root / "_umi_meta"):
                for path in sorted(parent.glob("gripper_calibration*/gripper_range.json")):
                    values = json.loads(path.read_text())
                    ranges.add((float(values["min_width"]), float(values["max_width"])))
        if len(ranges) > 1:
            raise ValueError("multiple UMI device calibrations: specify gripper_range")
        if ranges:
            return list(ranges.pop())
        widths = [
            np.asarray(self.widths(src)).reshape(-1) for src, split in planned if split == "train"
        ]
        if not widths:
            raise ValueError("UMI needs training widths or a device gripper_range")
        values = np.concatenate(widths)
        return [float(values.min()), float(values.max())]

    def widths(self, source):
        if "grippers" in source.record:
            return source.record["grippers"][0]["gripper_width"]
        return read_rows(source, ["source.gripper_width"])["source.gripper_width"]

    def read(self, source, config):
        if "grippers" not in source.record:
            return super().read(source, config)
        item = source.record
        camera = item["cameras"][0]
        path = source.path / "demos" / camera["video_path"]
        import cv2

        cap = cv2.VideoCapture(str(path))
        try:
            rate = cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
        if not rate > 0:
            raise ValueError(f"unreadable UMI video {path.name}")
        stamp = np.asarray(item["episode_timestamps"])
        first, end = camera.get("video_start_end", [0, None])
        if end is not None and first + len(stamp) > end:
            raise ValueError("UMI timestamps exceed the recorded video interval")
        return dict(
            timestamps_ns=np.rint(stamp * 1e9).astype(np.int64),
            timestamp_seconds=stamp,
            camera0=decode_video(path, first / rate, len(stamp), (224, 224)),
            pose=item["grippers"][0]["tcp_pose"],
            width=self.widths(source),
        )

    def transform(self, fields, source_episode_id, config=None):
        times = np.asarray(fields["timestamps_ns"])
        if (
            times.ndim != 1
            or len(times) < 2
            or times.dtype.kind not in "iu"
            or np.any(times[1:] <= times[:-1])
        ):
            raise ValueError("UMI needs increasing acquisition timestamps")
        if "timestamp_seconds" in fields:
            # Preserve the source converter's floating-point sampling grid.
            seconds = np.asarray(fields["timestamp_seconds"], dtype=np.float64)
            step = 1.0 / self.fps
            query = np.arange(seconds[0], seconds[-1] + step * 0.25, step)
            query = query[query <= seconds[-1] + 1e-9]
            after = np.minimum(np.searchsorted(seconds, query), len(seconds) - 1)
            before = np.maximum(after - 1, 0)
            selected = np.where(
                abs(seconds[before] - query) <= abs(seconds[after] - query), before, after
            )
            output_times = np.rint(query * 1e9).astype(np.int64)
        else:
            offset = times - times[0]
            count = (int(offset[-1]) + 1) * self.fps // 1_000_000_000 + 1
            query = np.rint(np.arange(count) * (1e9 / self.fps)).astype(np.int64)
            selected = nearest_indices(offset, query)
            output_times = times[0] + query
        keep = np.r_[True, selected[1:] != selected[:-1]]
        idx = selected[keep]
        sample = {key: np.asarray(fields[key])[idx] for key in ("camera0", "pose", "width")}
        sample.update(timestamps_ns=output_times[keep], source_indices=idx)
        yield from super().transform(sample, source_episode_id, config)

    def actions(self, fields, config):
        pose = np.asarray(fields["pose"])
        n = len(fields["timestamps_ns"])
        if pose.shape != (n, 6):
            raise ValueError("UMI native pose must contain xyz and a rotation vector")
        mats = np.tile(np.eye(4), (n, 1, 1))
        mats[:, :3, :3] = axis_angle_to_matrix(pose[:, 3:])
        mats[:, :3, 3] = pose[:, :3]
        width = np.asarray(fields["width"]).reshape(n)
        opening = calibrate_gripper(width, *config["gripper_range"])
        return np.column_stack((relative_pose_9d(mats[:-1], mats[1:]), opening[:-1]))
