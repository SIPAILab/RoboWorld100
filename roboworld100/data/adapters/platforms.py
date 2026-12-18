"""Native robot commands, measured states, ARX captures and UMI plans."""

import json
import pickle
from pathlib import Path

import numpy as np

from ..calibration import calibrate_gripper
from ..contracts import flexiv_relative_tcp, relative_pose_9d, tianji_action_16d
from ..ego_reconstruction.geometry import axis_angle_to_matrix
from .base import NextStateAdapter, PlatformDataAdapter, Source
from .lerobot import decode_video, read_rows, shard
from .mcap import nearest_indices


class AlohaAdapter(NextStateAdapter):
    platform, action_dim, fps = "aloha", 14, 30


class AstribotAdapter(NextStateAdapter):
    platform, action_dim, fps = "astribot", 25, 30


class TianjiAdapter(PlatformDataAdapter):
    platform, action_dim, fps = "tianji", 16, 10

    def actions(self, fields, config):
        return tianji_action_16d(fields["command"])[:-1]


class FlexivAdapter(PlatformDataAdapter):
    platform, action_dim, fps = "flexiv", 16, 30

    # Native task-profile exclusions, indexed before split sampling.
    _excluded = {
        "cup_tea_add": ({55, 114, 153}, {51}),
        "plug_ethernet_into_dock": ({112}, set()),
        "stack_building_blocks": ({3}, set()),
        "stack_hanoi_disks": ({60, 75, 77, 84, 98, 148, 165}, {24}),
    }

    def eligible_pools(self, sources, pools):
        first = sources[0]
        tasks = first.record.get("tasks", [])
        slug = first.path.name.removeprefix("20260826_").removesuffix("_lerobot")
        severe, invalid_train = self._excluded.get(
            slug, self._excluded.get(next(iter(tasks), ""), (set(), set()))
        )
        indices = {src.episode_id: src.record["episode_index"] for src in sources}
        return {
            split: [
                key
                for key in ids
                if indices[key] not in (severe | invalid_train if split == "train" else severe)
            ]
            for split, ids in pools.items()
        }

    def actions(self, fields, config):
        if "action_is_valid" in fields and not np.all(np.asarray(fields["action_is_valid"]) > 0):
            raise ValueError("invalid Flexiv action row")
        return flexiv_relative_tcp(fields["state"], fields["command"])[:-1]

    def convert(self, source, config):
        for episode in super().convert(source, config):
            episode.metadata["source_path"] = str(
                shard(source.path, "data", source.record, "data", "parquet").resolve()
            )
            episode.metadata["source_episode_index"] = int(source.record["episode_index"])
            yield episode


class SimulationAdapter(NextStateAdapter):
    platform, action_dim, fps = "simulation", 14, 25

    def discover(self, root):
        files = sorted(Path(root).glob("*.hdf5"))
        if not files:
            return super().discover(root)
        import h5py

        sources = []
        for path in files:
            with h5py.File(path, "r") as capture:
                if capture.attrs.get("capture_hz") != self.fps or not capture.attrs.get(
                    "success", False
                ):
                    continue
                if "post-action" not in str(capture.attrs.get("recording_transition", "")):
                    continue
                count = len(capture["observations/robodojo.state"])
                if count >= 2:
                    sources.append(
                        Source(
                            path.name,
                            path,
                            {
                                "length": count,
                                "created_at": str(capture.attrs.get("created_at", "")),
                            },
                        )
                    )
        return sorted(sources, key=lambda src: (src.record["created_at"], src.episode_id))

    def read(self, source, config):
        if source.path.suffix != ".hdf5":
            return super().read(source, config)
        import h5py

        with h5py.File(source.path, "r") as capture:
            if (
                capture.attrs["capture_hz"] != self.fps
                or not capture.attrs["success"]
                or "post-action" not in str(capture.attrs["recording_transition"])
            ):
                raise ValueError("expected a successful 25 Hz post-action capture")
            if json.loads(capture.attrs["camera_names"]) != [
                "cam_head",
                "cam_left_wrist",
                "cam_right_wrist",
            ]:
                raise ValueError("unexpected ARX camera ordering")
            state = capture["observations/robodojo.state"][:]
            fields = dict(
                state=state,
                command=capture["observations/robodojo.action"][:],
                timestamps_ns=np.arange(len(state), dtype=np.int64) * 40_000_000,
                applied_ns=capture["timing/action_applied_timestamp_ns"][:],
                observed_ns=capture["timing/observation_timestamp_ns"][:],
            )
            for i, key in enumerate(self.views):
                fields[key] = capture[f"observations/camera.{i}.rgb"][:]
        return fields

    def actions(self, fields, config):
        if "command" in fields and not np.array_equal(fields["state"], fields["command"]):
            raise ValueError("ARX state and applied action disagree")
        if "observed_ns" in fields and np.any(fields["observed_ns"] < fields["applied_ns"]):
            raise ValueError("ARX observation precedes applied action")
        return super().actions(fields, config)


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
        release_ranges = {
            tuple(float(x) for x in src.record["_release_source"]["gripper_range"])
            for src, _ in planned
            if isinstance(src.record.get("_release_source"), dict)
            and "gripper_range" in src.record["_release_source"]
        }
        if len(release_ranges) > 1:
            raise ValueError("multiple UMI release calibrations: specify gripper_range")
        if release_ranges:
            return list(release_ranges.pop())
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
        if "precomputed_actions" in fields:
            yield from super().transform(fields, source_episode_id, config)
            return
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
