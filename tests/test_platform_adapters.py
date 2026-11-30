import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from roboworld100 import load_platforms
from roboworld100.data.adapters import get_adapter, list_adapters
from roboworld100.data.calibration import NormalizationStats

ROOT = Path(__file__).resolve().parents[1]


def test_registry_and_configs_match_catalog():
    specs = load_platforms()
    assert set(list_adapters()) == {k.lower().replace(" ", "_") for k in specs}
    for key, spec in specs.items():
        adapter = get_adapter(key)
        config = yaml.safe_load(
            (ROOT / "configs" / "platforms" / f"{adapter.platform}.yaml").read_text()
        )
        assert config["platform"] == key
        assert config["action_dim"] == adapter.action_dim == spec.action_dim
        assert config["rate_hz"] == adapter.fps


@pytest.mark.parametrize("platform", list_adapters())
def test_synthetic_episode_transform_and_export(platform):
    adapter = get_adapter(platform)
    n = 3
    times = np.rint(np.arange(n) * 1e9 / adapter.fps).astype(np.int64)
    native_shape = (1296, 1600) if platform == "flexiv" else (16, 20)
    fields = {
        k: np.full((n, *native_shape, 3), i + 1, np.uint8) for i, k in enumerate(adapter.views)
    }
    fields["timestamps_ns"] = times
    cfg = {}
    if platform in ("aloha", "simulation", "astribot"):
        fields["state"] = np.arange(n * adapter.action_dim).reshape(n, -1)
        expected = fields["state"][1:]
    elif platform == "tianji":
        fields["command"] = np.arange(n * 30).reshape(n, -1)
        expected = fields["command"][:-1, [*range(7), 28, *range(7, 14), 29]]
    elif platform == "flexiv":
        state = np.zeros((n, 30))
        state[:, [19, 26]] = 1
        target = np.tile([0, 0, 0, 1, 0, 0, 0, 0.5] * 2, (n, 1))
        target[:, 0] = [2, 4, 8]
        fields.update(state=state, command=target)
        expected = target[:-1]
    elif platform in ("gripper", "finger"):
        pose = np.tile([0, 0, 0, 0, 0, 0, 1], (n, 1))
        pose[:, 0] = [0, 1, 3]
        expected = np.zeros((2, 20))
        for offset, side in ((0, "left"), (10, "right")):
            fields[side + "_pose"] = pose
            fields[side + "_gripper"] = np.array([0.05, 0.2, 2.0])
            expected[:, offset] = [1, 2]
            expected[:, [offset + 3, offset + 7]] = 1
            expected[:, offset + 9] = [0.5, 1] if platform == "gripper" else [0.05, 0.2]
    elif platform == "umi_single":
        fields["pose"] = np.zeros((n, 6))
        fields["pose"][:, 1] = [0, 2, 3]
        fields["width"] = [1, 3, 5]
        cfg["gripper_range"] = [1, 5]
        expected = np.zeros((2, 10))
        expected[:, 1] = [2, 1]
        expected[:, [3, 7]] = 1
        expected[:, -1] = [0, 0.5]
    else:
        fields["action"] = np.arange(n * 57).reshape(n, -1)
        expected = fields["action"][:-1]
    (ep,) = adapter.transform(fields, "capture", cfg)
    np.testing.assert_allclose(ep.actions, expected)
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp) / "episode"
        adapter.export(ep, out, "eval")
        meta = json.loads((out / "metadata.json").read_text())
        assert meta["source_episode_id"] == "capture" and meta["split"] == "eval"
        with np.load(out / "episode.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["actions"], ep.actions)
            np.testing.assert_array_equal(z["source_frame_indices"], np.arange(n))
            np.testing.assert_array_equal(z["timestamps_ns"], times)


def test_finger_rejects_stream_over_40ms():
    adapter = get_adapter("finger")
    keys = list(adapter.views) + ["left_pose", "right_pose", "left_gripper", "right_gripper"]

    def stream(times):
        return [(t, i) for i, t in enumerate(times)]

    fields = {k: stream([0, 66_666_667, 133_333_334]) for k in keys}
    fields["cam1_image"] = stream([0, 106_666_667, 133_333_334])
    assert adapter.align_streams(fields)["cam1_image"][1] == 1
    fields["cam1_image"] = stream([0, 106_666_668, 133_333_334])
    with pytest.raises(ValueError, match="40 ms"):
        adapter.align_streams(fields)


def test_ego_boundaries_and_original_timestamp_provenance():
    times = (
        np.array([0, 100, 201, 270, 330, 390, 450, 510, 570, 630, 690, 750, 810, 870]) * 1_000_000
    )
    valid = np.ones((len(times), 2), bool)
    valid[4, 1] = False
    pose = np.ones((len(times), 4))
    pose[7] = np.nan
    images = np.ones((len(times), 6), bool)
    images[10, 1] = False
    vio = np.ones(len(times), bool)
    vio[-1] = False
    actions = np.repeat(np.arange(len(times))[:, None], 57, axis=1)
    fields = dict(
        timestamps_ns=times,
        action=actions,
        hand_valid=valid,
        images_valid=images,
        vio_valid=vio,
        pose_fields=[pose],
        camera2=np.zeros((len(times), 2, 2, 3), np.uint8),
    )
    episodes = list(get_adapter("ego").transform(fields, "one"))
    expected = [[0, 1], [2, 3], [5, 6], [8, 9], [11, 12]]
    assert [ep.source_indices.tolist() for ep in episodes] == expected
    for i, (ep, rows) in enumerate(zip(episodes, expected)):
        assert ep.segment_id == i and ep.source_episode_id == "one"
        np.testing.assert_array_equal(ep.timestamps_ns, times[rows])
        np.testing.assert_array_equal(ep.actions, actions[rows[:-1]])


@pytest.mark.parametrize("script", ["prepare_data.py", "reconstruct_ego_hands.py"])
def test_cli_help_and_dry_run(script):
    cmd = [sys.executable, str(ROOT / "scripts" / script)]
    help_text = subprocess.check_output(cmd + ["--help"], text=True)
    assert all(
        option in help_text
        for option in ("--platform", "--input-dir", "--output-dir", "--config", "--dry-run")
    )
    with tempfile.TemporaryDirectory() as root:
        out = Path(root) / "absent"
        result = subprocess.check_output(
            cmd
            + [
                "--config",
                str(ROOT / "configs/platforms/ego.yaml"),
                "--output-dir",
                str(out),
                "--dry-run",
            ],
            text=True,
        )
        assert json.loads(result)["platform"] == "ego" and not out.exists()


def test_prepare_simulation_from_hdf5():
    import h5py

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        src = root / "raw"
        src.mkdir()
        for i in range(3):
            with h5py.File(src / f"{i}.hdf5", "w") as h5:
                h5.attrs.update(
                    capture_hz=25,
                    success=True,
                    recording_transition="post-action",
                    camera_names=json.dumps(["cam_head", "cam_left_wrist", "cam_right_wrist"]),
                )
                state = np.ones((3, 14)) * i
                for key in ("state", "action"):
                    h5["observations/robodojo." + key] = state
                for cam in range(3):
                    h5[f"observations/camera.{cam}.rgb"] = np.zeros((3, 4, 5, 3), np.uint8)
                for key in ("observation", "action_applied"):
                    h5[f"timing/{key}_timestamp_ns"] = np.arange(3) * 40_000_000
        cfg = root / "config.yaml"
        cfg.write_text(
            yaml.safe_dump(
                dict(platform="Simulation", split_counts=dict(train=1, eval=1, long_rollout=1))
            )
        )
        dest = root / "prepared"
        preview = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "scripts/prepare_data.py"),
                "--config",
                str(cfg),
                "--input-dir",
                str(src),
                "--output-dir",
                str(dest),
                "--dry-run",
            ],
            text=True,
        )
        assert len(json.loads(preview)["sources"]["train"]) == 1 and not dest.exists()
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/prepare_data.py"),
                "--config",
                str(cfg),
                "--input-dir",
                str(src),
                "--output-dir",
                str(dest),
            ],
            check=True,
        )
        episodes = json.loads((dest / "episodes.json").read_text())
        assert {ep["split"] for ep in episodes} == {"train", "eval", "long_rollout"}
        (train,) = (ep for ep in episodes if ep["split"] == "train")
        stats = NormalizationStats.load(dest / "normalization_stats.json")
        assert stats.count == 2
        np.testing.assert_array_equal(
            stats.q01, np.full(14, int(Path(train["source_episode_id"]).stem))
        )


def write_video(path, levels, fps):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 24))
    assert writer.isOpened()
    try:
        for level in levels:
            writer.write(np.full((24, 32, 3), level, np.uint8))
    finally:
        writer.release()


def test_native_ego_parquet_mp4_and_original_transition_join():
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as temp:
        capture = Path(temp) / "capture"
        root = capture / "lerobot"
        folder = root / "data" / "chunk-000"
        folder.mkdir(parents=True)
        ids = [0, 0, 1, 1]
        times = np.array([100, 160, 220, 280, 340, 400]) * 1_000_000
        source_indices = np.array([0, 1, 4, 5])
        key = "observation.state.camera_position"
        positions = np.arange(18).reshape(-1, 3)
        rows = np.repeat(np.arange(4, dtype=np.float32)[:, None], 57, axis=1)
        rows[[1, 3]] = -77  # LeRobot terminal labels must never condition a transition.
        pq.write_table(
            pa.table(
                {
                    "index": list(range(4)),
                    "episode_index": ids,
                    "frame_index": [0, 1, 0, 1],
                    "timestamp": [0, 1 / 15, 0, 1 / 15],
                    "action": rows.tolist(),
                    key: positions[source_indices].tolist(),
                }
            ),
            folder / "file-000.parquet",
        )
        pose_dir = capture / "hand_pose" / "capture"
        pose_dir.mkdir(parents=True)
        np.savez(
            pose_dir / "action_57d.npz",
            timestamp_ns=times,
            action_source_index=[0, 4],
            action_target_index=[1, 5],
            action=rows[[0, 2]],
            source_index=source_indices,
            **{key: positions},
        )
        for camera, levels in [("camera2", [20, 60, 100, 140]), ("camera1", [250] * 4)]:
            write_video(
                root / "videos" / ("observation.images." + camera) / "chunk-000" / "file-000.mp4",
                levels,
                15,
            )
        adapter = get_adapter("ego")
        (src,) = adapter.discover(capture)
        a, b = adapter.convert(src, {})
        assert a.source_episode_id == b.source_episode_id == "capture"
        np.testing.assert_array_equal(a.timestamps_ns, times[:2])
        np.testing.assert_array_equal(b.source_indices, [4, 5])
        np.testing.assert_array_equal(b.timestamps_ns, times[4:])
        assert np.all(b.actions == 2) and b.segment_id == 1
        np.testing.assert_allclose(b.video[:, 260, 320, 0], [100, 140], atol=7)


def test_native_aloha_shared_shard_offsets():
    import pyarrow as pa
    import pyarrow.parquet as pq

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        data = root / "data" / "chunk-000"
        data.mkdir(parents=True)
        states = np.arange(6 * 14).reshape(6, 14)
        pq.write_table(
            pa.table(
                {
                    "episode_index": [0] * 3 + [1] * 3,
                    "frame_index": [0, 1, 2] * 2,
                    "timestamp": [0, 1 / 30, 2 / 30] * 2,
                    "observation.state": states.tolist(),
                }
            ),
            data / "file-000.parquet",
        )
        records = [
            dict(episode_index=i, length=3, **{"data/chunk_index": 0, "data/file_index": 0})
            for i in range(2)
        ]
        for key in ("front", "left", "right"):
            prefix = "videos/observation.images." + key
            write_video(
                root / prefix / "chunk-000" / "file-000.mp4", [10, 20, 30, 100, 140, 180], 30
            )
            for i, row in enumerate(records):
                row.update(
                    {
                        prefix + "/chunk_index": 0,
                        prefix + "/file_index": 0,
                        prefix + "/from_timestamp": i * 0.1,
                    }
                )
        meta = root / "meta" / "episodes" / "chunk-000"
        meta.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(records), meta / "file-000.parquet")
        adapter = get_adapter("aloha")
        _, second = adapter.discover(root)
        (ep,) = adapter.convert(second, {})
        np.testing.assert_equal(ep.actions, states[4:])
        np.testing.assert_allclose(ep.video[:, 200, 320, 0], [100, 140, 180], atol=7)
