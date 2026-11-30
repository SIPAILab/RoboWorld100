"""ARX post-action state, including the applied gripper targets."""

import json
from pathlib import Path

import numpy as np

from .base import NextStateAdapter, Source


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
