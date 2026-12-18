"""Export action-connected LeRobot segments with original camera/VIO timestamps."""

from pathlib import Path

import numpy as np

from ..contracts import compose_mosaic
from ..ego_segments import split_segments, transition_runs
from .base import PlatformDataAdapter, Source


def _source_mapping(capture, table, ids, actions):
    paths = list((capture / "hand_pose").glob("*/action_57d.npz"))
    if not paths and {"timestamp_ns", "source_frame_index"} <= set(table.column_names):
        return np.asarray(table["source_frame_index"]), np.asarray(table["timestamp_ns"])
    if len(paths) != 1:
        raise ValueError(
            "Ego acquisition timestamps require the capture's action_57d.npz or source columns"
        )
    with np.load(paths[0], allow_pickle=False) as z:
        src, dst = z["action_source_index"], z["action_target_index"]
        indices = np.concatenate(transition_runs(src, dst))
        same = ids[:-1] == ids[1:]
        if (
            len(indices) != len(table)
            or not np.array_equal(indices[:-1][same], src)
            or not np.array_equal(indices[1:][same], dst)
            or not np.allclose(actions[:-1][same], z["action"], rtol=0, atol=1e-6)
        ):
            raise ValueError("LeRobot and reconstructed transition mappings disagree")
        key = "observation.state.camera_position"
        if not np.array_equal(table[key].to_pylist(), z[key][indices]):
            raise ValueError("LeRobot and reconstructed camera positions disagree")
        if not np.isin(indices, z["source_index"]).all():
            raise ValueError("LeRobot contains invalid reconstruction rows")
        return indices, z["timestamp_ns"][indices]


class EgoAdapter(PlatformDataAdapter):
    platform, action_dim, fps = "ego", 57, 15

    def discover(self, root):
        root = Path(root)
        from .lerobot import is_release_lerobot

        if is_release_lerobot(root):
            return super().discover(root)
        mcaps = sorted(root.glob("*.mcap"))
        if mcaps:
            captures = [root / "output" / m.stem / "lerobot" for m in mcaps]
            if not all((p / "data").is_dir() for p in captures):
                raise FileNotFoundError(
                    "a selected MCAP has no matching reconstructed LeRobot capture"
                )
        elif (root / "data").is_dir():
            captures = [root]
        elif (root / "lerobot" / "data").is_dir():
            captures = [root / "lerobot"]
        else:
            captures = sorted(p.parent for p in root.rglob("lerobot/data") if p.is_dir())
        return [Source(p.parent.name if p.name == "lerobot" else p.name, p) for p in captures]

    def read(self, source, config):
        if "episode_index" in source.record and "data/chunk_index" in source.record:
            return super().read(source, config)
        import cv2
        import pyarrow.parquet as pq

        root = source.path
        paths = sorted((root / "data").glob("chunk-*/file-*.parquet"))
        table = pq.read_table(paths)
        ids = np.asarray(table["episode_index"])
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if not np.array_equal(table["index"], np.arange(len(table))):
            raise ValueError("LeRobot row ordering must match the camera stream")
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        expected_frames = np.concatenate(
            [np.arange(size) for size in np.diff(np.r_[starts, len(ids)])]
        )
        if not np.array_equal(table["frame_index"], expected_frames):
            raise ValueError("LeRobot segment frame indexes must restart from zero")
        indices, times = _source_mapping(root.parent, table, ids, actions)
        videos = root / "videos"
        folder = videos / "observation.images.camera2"
        if not folder.is_dir():
            folder = videos / "observation.images.main"
        frames = []
        for path in sorted(folder.glob("chunk-*/file-*.mp4")):
            cap = cv2.VideoCapture(str(path))
            try:
                if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - self.fps) > 0.01:
                    raise ValueError("Ego requires a readable 15 Hz camera 2 video")
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frames.append(compose_mosaic("ego", cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            finally:
                cap.release()
        if len(frames) != len(ids):
            raise ValueError("camera 2 video length disagrees with parquet rows")
        states = [
            np.asarray(table[k].to_pylist())
            for k in table.column_names
            if k.startswith("observation.state.")
        ]
        return dict(
            camera2=frames,
            action=actions,
            timestamps_ns=times,
            source_indices=indices,
            episode_ids=ids,
            pose_fields=states,
        )

    def actions(self, fields, config):
        return np.asarray(fields["action"])[:-1]

    def transform(self, fields, source_episode_id, config=None):
        if "precomputed_actions" in fields:
            yield from super().transform(fields, source_episode_id, config)
            return
        times = fields["timestamps_ns"]
        n = len(times)
        if len(fields["camera2"]) != n or np.shape(fields["action"]) != (n, self.action_dim):
            raise ValueError(
                "Ego requires one camera 2 frame and one LeRobot action row per timestamp"
            )
        segments = split_segments(
            source_episode_id,
            times,
            images_valid=fields.get("images_valid", np.ones(n, bool)),
            vio_valid=fields.get("vio_valid", np.ones(n, bool)),
            hand_valid=fields.get("hand_valid", np.ones((n, 2), bool)),
            source_indices=fields.get("source_indices"),
            episode_ids=fields.get("episode_ids"),
            pose_fields=fields.get("pose_fields", ()),
        )
        if not segments:
            raise ValueError("Ego source has no valid transitions")
        for seg in segments:
            rows = seg.rows
            sample = dict(
                camera2=[fields["camera2"][i] for i in rows],
                action=np.asarray(fields["action"])[rows],
                timestamps_ns=seg.timestamps_ns,
                source_indices=seg.source_indices,
            )
            (ep,) = super().transform(sample, source_episode_id, config)
            ep.segment_id = seg.segment_id
            if "episode_ids" in fields:
                ep.metadata["lerobot_episode_index"] = int(fields["episode_ids"][rows[0]])
            yield ep
