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
from roboworld100.data.prepare import plan_sources, prepare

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


def write_video(path, levels, fps, size=(32, 24)):
    import cv2

    w, h = size
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    try:
        for level in levels:
            writer.write(np.full((h, w, 3), level, np.uint8))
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


def _write_release_lerobot(
    root,
    platform,
    fps,
    action_dim,
    cameras,
    episodes,
    *,
    sources_meta=None,
    action_is_valid=False,
    bad_action_valid=False,
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    info = {
        "codebase_version": "v3.0",
        "robot_type": platform,
        "fps": fps,
        "total_episodes": len(episodes),
        "features": {
            f"observation.images.{cam}": {"dtype": "video", "shape": [h, w, 3]}
            for cam, (w, h) in cameras.items()
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "meta" / "roboworld100.json").write_text(json.dumps({"task_id": "999"}))
    if sources_meta is not None:
        (root / "meta" / "roboworld100_sources.json").write_text(json.dumps(sources_meta))

    ep_rows = []
    for ep in episodes:
        ep_idx = ep["episode_index"]
        n = ep["length"]
        actions = np.full((n, action_dim), ep_idx + 1.0, dtype=np.float32)
        actions[-1] = 0.0
        valid = [True] * (n - 1) + [False]
        if bad_action_valid:
            valid[-1] = True
        ts = [i / fps for i in range(n)]
        src_ns = [ep.get("t0_ns", 1_000_000_000) + round(i * 1e9 / fps) for i in range(n)]
        src_idx = [ep.get("idx0", 0) + i * ep.get("idx_step", 1) for i in range(n)]
        cols = {
            "episode_index": [ep_idx] * n,
            "frame_index": list(range(n)),
            "timestamp": ts,
            "action": actions.tolist(),
            "action_valid": valid,
            "source_timestamp_ns": src_ns,
            "source_frame_index": src_idx,
            "segment_id": [ep.get("segment_id", 0)] * n,
        }
        if action_is_valid:
            cols["action_is_valid"] = [[1.0]] * n
        pq.write_table(pa.table(cols), root / "data" / "chunk-000" / f"file-{ep_idx:03d}.parquet")
        rec = {
            "episode_index": ep_idx,
            "length": n,
            "source_episode_id": ep["source_episode_id"],
            "split": ep["split"],
            "segment_id": ep.get("segment_id", 0),
            "data/chunk_index": 0,
            "data/file_index": ep_idx,
        }
        for cam, (w, h) in cameras.items():
            prefix = f"videos/observation.images.{cam}"
            levels = [20 + 20 * i for i in range(n)]
            write_video(
                root / prefix / "chunk-000" / f"file-{ep_idx:03d}.mp4",
                levels,
                fps,
                size=(w, h),
            )
            rec.update(
                {
                    f"{prefix}/chunk_index": 0,
                    f"{prefix}/file_index": ep_idx,
                    f"{prefix}/from_timestamp": 0.0,
                }
            )
        ep_rows.append(rec)
    pq.write_table(
        pa.Table.from_pylist(ep_rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )


def test_arx_simulator_alias():
    assert get_adapter("ARX_Simulator").platform == "simulation"
    assert get_adapter("arx_simulator").platform == "simulation"


@pytest.mark.parametrize(
    "platform,cameras,expected_shape,multi_seg,extra_meta",
    [
        ("aloha", {"front": (64, 36), "left": (32, 18), "right": (32, 18)}, (544, 640, 3), False, {}),
        ("astribot", {"head_left": (64, 36), "left": (32, 18), "right": (32, 18)}, (544, 640, 3), False, {}),
        ("tianji", {"left_eye": (96, 54), "right_eye": (96, 54), "left_wrist": (96, 54), "right_wrist": (96, 54)}, (352, 640, 3), False, {}),
        ("simulation", {"cam_head": (64, 48), "cam_left_wrist": (64, 48), "cam_right_wrist": (64, 48)}, (544, 640, 3), False, {}),
        ("flexiv", {"left_gripper_camera_0": (640, 480), "right_gripper_camera_0": (640, 480)}, (256, 640, 3), False, {"action_is_valid": True}),
        ("gripper", {"left_image": (160, 130), "right_image": (160, 130)}, (256, 630, 3), True, {}),
        (
            "finger",
            {"cam1_image": (160, 130), "cam4_image": (160, 130), "finger1_image": (160, 130), "finger2_image": (160, 130)},
            (520, 640, 3),
            False,
            {
                "camera_calibration": [
                    {
                        "topic": f"/robot{i}/sensor/camera0/camera_info",
                        "model": "ds",
                        "width": 1600,
                        "height": 1300,
                        "parameters": [800.0, 800.0, 800.0, 650.0, 0.05, 0.45],
                    }
                    for i in (1, 2)
                ]
            },
        ),
        ("umi_single", {"camera0": (224, 224)}, (224, 224, 3), False, {"gripper_range": [0.0, 0.09], "idx0": 100, "idx_step": 4}),
        ("ego", {"camera2": (160, 130)}, (520, 640, 3), True, {}),
    ],
)
def test_release_lerobot_v3_prepare_all_platforms(
    platform, cameras, expected_shape, multi_seg, extra_meta
):
    adapter = get_adapter(platform)
    episodes = [
        {
            "episode_index": 0,
            "length": 3,
            "source_episode_id": "src_train_0",
            "split": "training",
            "segment_id": 0,
            "idx0": extra_meta.get("idx0", 0),
            "idx_step": extra_meta.get("idx_step", 1),
        },
        {
            "episode_index": 1,
            "length": 3,
            "source_episode_id": "src_train_0" if multi_seg else "src_train_1",
            "split": "training",
            "segment_id": 1 if multi_seg else 0,
            "idx0": extra_meta.get("idx0", 0),
            "idx_step": extra_meta.get("idx_step", 1),
        },
        {
            "episode_index": 2,
            "length": 3,
            "source_episode_id": "src_eval_0",
            "split": "evaluation",
            "segment_id": 0,
            "idx0": extra_meta.get("idx0", 0),
            "idx_step": extra_meta.get("idx_step", 1),
        },
        {
            "episode_index": 3,
            "length": 3,
            "source_episode_id": "src_lr_0",
            "split": "long_rollout",
            "segment_id": 0,
            "idx0": extra_meta.get("idx0", 0),
            "idx_step": extra_meta.get("idx_step", 1),
        },
    ]
    sources_meta = []
    for ep in episodes:
        entry = {"episode_index": ep["episode_index"]}
        if "camera_calibration" in extra_meta:
            entry["camera_calibration"] = extra_meta["camera_calibration"]
        if "gripper_range" in extra_meta:
            entry["gripper_range"] = extra_meta["gripper_range"]
        sources_meta.append(entry)

    counts = {"train": 1 if multi_seg else 2, "eval": 1, "long_rollout": 1}
    with tempfile.TemporaryDirectory() as temp:
        raw, out = Path(temp) / "raw", Path(temp) / "prepared"
        _write_release_lerobot(
            raw,
            platform,
            adapter.fps,
            adapter.action_dim,
            cameras,
            episodes,
            sources_meta=sources_meta,
            action_is_valid=extra_meta.get("action_is_valid", False),
        )
        planned = plan_sources(adapter, raw, counts, seed=1)
        assert [s.record["episode_index"] for s, _ in planned] == [0, 1, 2, 3]
        assert [sp for _, sp in planned] == ["train", "train", "eval", "long_rollout"]
        exported = prepare(adapter, planned, out, {"dataset_id": f"{platform}/test"})
        assert exported == 4
        manifest = json.loads((out / "episodes.json").read_text())
        assert [row["split"] for row in manifest] == ["train", "train", "eval", "long_rollout"]
        if multi_seg:
            assert manifest[0]["segment_id"] == 0 and manifest[1]["segment_id"] == 1
            assert manifest[0]["source_episode_id"] == manifest[1]["source_episode_id"]
        first_dir = out / manifest[0]["path"]
        meta = json.loads((first_dir / "metadata.json").read_text())
        with np.load(first_dir / "episode.npz", allow_pickle=False) as archive:
            assert archive["video"].shape == (3, *expected_shape)
            assert archive["actions"].shape == (2, adapter.action_dim)
            np.testing.assert_allclose(archive["actions"], 1.0)
            if platform == "umi_single":
                np.testing.assert_array_equal(archive["source_frame_indices"], [100, 104, 108])
            if platform == "flexiv":
                assert not archive["video"][:, :8].any() and not archive["video"][:, -8:].any()
        if platform == "finger":
            assert meta["camera_calibration"] == extra_meta["camera_calibration"]
        if platform == "umi_single":
            assert meta["gripper_range"] == [0.0, 0.09]
        if platform == "simulation":
            assert meta["source_views"] == ["cam_head", "cam_left_wrist", "cam_right_wrist"]
        if platform == "flexiv":
            assert meta["source_views"] == ["left_gripper_camera_0", "right_gripper_camera_0"]
            assert Path(meta["source_path"]).is_file() and meta["source_episode_index"] == 0
        if platform == "ego":
            assert meta["lerobot_episode_index"] == 0


def test_release_lerobot_v3_rejects_cross_split_leak_duplicate_segment_and_bad_valid():
    adapter = get_adapter("ego")
    cams = {"camera2": (160, 130)}
    with tempfile.TemporaryDirectory() as temp:
        leak = Path(temp) / "leak"
        _write_release_lerobot(
            leak,
            "ego",
            15,
            57,
            cams,
            [
                {"episode_index": 0, "length": 3, "source_episode_id": "dup", "split": "training", "segment_id": 0},
                {"episode_index": 1, "length": 3, "source_episode_id": "dup", "split": "evaluation", "segment_id": 1},
            ],
        )
        with pytest.raises(ValueError, match="occurs in"):
            plan_sources(adapter, leak, {"train": 1, "eval": 1, "long_rollout": 0}, seed=0)

        dup_seg = Path(temp) / "dup_seg"
        _write_release_lerobot(
            dup_seg,
            "ego",
            15,
            57,
            cams,
            [
                {"episode_index": 0, "length": 3, "source_episode_id": "same", "split": "training", "segment_id": 0},
                {"episode_index": 1, "length": 3, "source_episode_id": "same", "split": "training", "segment_id": 0},
            ],
        )
        with pytest.raises(ValueError, match="ambiguous duplicate"):
            plan_sources(adapter, dup_seg, {"train": 1, "eval": 0, "long_rollout": 0}, seed=0)

        bad_valid = Path(temp) / "bad_valid"
        _write_release_lerobot(
            bad_valid,
            "ego",
            15,
            57,
            cams,
            [
                {"episode_index": 0, "length": 3, "source_episode_id": "ok", "split": "training", "segment_id": 0},
            ],
            bad_action_valid=True,
        )
        (src,) = adapter.discover(bad_valid)
        with pytest.raises(ValueError, match="action_valid"):
            list(adapter.convert(src, {}))
