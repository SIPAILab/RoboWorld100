import numpy as np
import pytest

from roboworld100.eval.idm import metrics
from roboworld100.eval.idm.contracts import (
    PROFILES,
    aligned_content,
    e0_layout,
    endpoint_windows,
    extract_views,
    independent_gripper,
    selection_sources,
)
from roboworld100.eval.idm.evaluate import evaluate_idm
from roboworld100.eval.idm.groot.infer import compose_endpoint
from roboworld100.eval.idm.groot.recalibrate import recalibrate_action_grippers


def test_rotation_columns_and_geodesics():
    rotation = metrics.rot6d_to_matrix([2, 1, 0, 1, 2, 4])
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)
    assert np.linalg.det(rotation) == pytest.approx(1)
    for angle in (0, 90, 180):
        t = np.deg2rad(angle)
        r = metrics.rot6d_to_matrix([np.cos(t), np.sin(t), 0, -np.sin(t), np.cos(t), 0])
        assert metrics.rotation_error_deg(np.eye(3), r) == pytest.approx(angle)
    with pytest.raises(ValueError):
        metrics.rot6d_to_matrix([1, 0, 0, 2, 0, 0])


def test_pose_units_and_effector_aggregation():
    assert metrics.position_error_mm([0.003, 0.004, 0], [0, 0, 0]) == pytest.approx(5)
    assert metrics.normalized_gripper_error(7, 4, 2, 4) == 1.5
    a = np.zeros((2, 20))
    a[:, [3, 7, 13, 17]] = 1
    b = a.copy()
    b[0, 0] = 0.04
    b[:, 19] = 0.5
    w = metrics.pose20_metrics(b, a, [1, 2])
    assert metrics.trajectory_metrics(w)["position_mm"] == pytest.approx(10)
    np.testing.assert_allclose(w["gripper_train_range"], 0.125)


def test_ego_all_eight_components():
    a = np.zeros((2, 57))
    for i in (0, 9, 33):
        a[:, [i + 3, i + 7]] = 1
    b = a.copy()
    for mm, i in enumerate((0, 9, 33), 1):
        b[:, i] = mm / 1000
    b[:, 18:33:3] = 0.004
    b[:, 42:57:3] = 0.005
    got = metrics.trajectory_metrics(metrics.ego_metrics(b, a))
    assert got == pytest.approx(
        dict(
            camera_position_mm=1,
            camera_rotation_deg=0,
            right_wrist_position_mm=2,
            right_wrist_rotation_deg=0,
            left_wrist_position_mm=3,
            left_wrist_rotation_deg=0,
            right_fingertip_mm=4,
            left_fingertip_mm=5,
        )
    )


def test_groot_sequence_rotates_next_translation_and_uses_terminal_gripper():
    a = np.zeros((1, 12, 20))
    a[:, :, [3, 7, 13, 17]] = 1
    a[0, 0, 3:9] = [0, 1, 0, -1, 0, 0]
    a[0, 1:, 0] = 1
    a[0, :, 19] = np.arange(12)
    out = compose_endpoint(a)
    np.testing.assert_allclose(out["left_pose"][0, :3, 3], [0, 11, 0])
    assert out["right_gripper"] == [11]
    with pytest.raises(ValueError):
        compose_endpoint(a[:, :11])


@pytest.mark.parametrize("platform", sorted(PROFILES))
def test_documented_content_and_camera_count(platform):
    h, w = PROFILES[platform]["canvas"]
    native = (
        (520, w) if platform in ("finger", "ego") else (h, 630) if platform == "gripper" else (h, w)
    )
    frame = np.zeros((h, w, 3), np.uint8)
    content, _ = aligned_content(frame, frame, platform, dict(stored_shape=[*native, 3]))
    assert content.shape == (*native, 3)
    if platform != "ego":
        views = extract_views(platform, content)
        assert len(views) == {"finger": 4, "gripper": 2, "flexiv": 2, "umi_single": 1}.get(
            platform, 3
        )
    with pytest.raises(ValueError):
        aligned_content(frame, frame, platform, dict(stored_shape=[h - 1, w, 3]))


def test_simulation_native_midpoints_and_segments():
    result = endpoint_windows("simulation", 52, 25, [(0, 26), (26, 52)])
    np.testing.assert_array_equal(result, [[0, 13], [7, 20], [26, 39], [33, 46]])
    assert e0_layout(np.arange(6).reshape(1, 2, 3)).tolist() == [[0, 1, 2] * 4 + [3, 4, 5] * 5]


def test_independent_gripper_and_calibration():
    assert len(selection_sources()) == 40
    assert not independent_gripper(next(iter(selection_sources())))
    assert independent_gripper("held-out-capture")
    a = recalibrate_action_grippers(
        np.zeros((3, 20)),
        [1, 2, 3, 4],
        [0, 4],
        [0, 4],
        [0, 4],
        [4, 0],
        left_closed=0,
        left_open=4,
        right_closed=4,
        right_open=0,
    )
    np.testing.assert_equal(a[:, [9, 19]], [[0, 0], [0, 0], [1, 1]])


def test_pair_dispatch_uses_same_episode_seed_and_no_cross_gap():
    class Model:
        gripper_scale = 1

        def predict(self, frames, windows, seed):
            calls.append((windows.tolist(), seed))
            x = np.zeros((len(windows), 10))
            x[:, [3, 7]] = 1
            return x

    calls = []
    a = np.zeros((22, 224, 224, 3), np.uint8)
    row = dict(platform="umi_single", fps=15, task_id="task", episode_id="e", split="evaluation")
    score, w = evaluate_idm(a, a, row, [(0, 11), (11, 22)], Model())
    assert calls[0] == calls[1] and w["starts"] == [0, 11] and w["ends"] == [8, 19]
    assert score["position_mm"] == 0


def test_released_ego_checkpoint_describes_normalization_in_words():
    from roboworld100.eval.idm.siglip2.infer import normalization

    c = dict(
        normalization="unchanged A forward train-only", center=np.arange(57), scale=np.ones(57)
    )
    low, scale = normalization("ego", c)
    np.testing.assert_array_equal(low, c["center"])
    np.testing.assert_array_equal(scale, c["scale"])


def test_simulation_chooses_nearest_observed_timestamp():
    ticks = np.arange(26) * 40_000_000
    ticks[13] = 490_000_000
    w = endpoint_windows("simulation", 26, 25, timestamps_ns=ticks)
    assert w[0].tolist() == [0, 14]


def test_siglip2_training_dataset_raw_endpoints_and_frozen_features(model_tmpdir):
    import json

    from roboworld100.eval.idm.siglip2.dataset import EndpointDataset

    root = model_tmpdir
    # Sixteen intervals at 15 Hz provide two supervised UMI endpoints.
    rgb = np.zeros((17, 224, 224, 3), np.uint8)
    rgb[:, 0, 0, 0] = np.arange(17)
    np.save(root / "rgb.npy", rgb)
    targets = np.repeat(np.array([[0.0], [2.0]], np.float32), 10, axis=1)
    np.savez(root / "labels.npz", windows=[[0, 8], [8, 16]], targets=targets)
    row = dict(split="training", source_id="one", video="rgb.npy", fps=15, labels="labels.npz")
    path = root / "train_manifest.jsonl"
    path.write_text(json.dumps(row))

    def encode(frames):
        return np.stack([np.full((1, 256, 1024), f[0, 0, 0], np.float16) for f in frames])

    dataset = EndpointDataset(root, "umi_single", encoder=encode)
    features, y, mask = dataset[1]
    assert features[:, 0, 0].tolist() == [8, 16] and mask.all() and (y == 1).all()
    np.save(root / "features.npy", encode(rgb))
    path.write_text(json.dumps(dict(row, features="features.npy")))
    np.testing.assert_array_equal(EndpointDataset(root, "umi_single")[1][0], features)
    path.write_text(json.dumps(dict(row, split="evaluation")))
    with pytest.raises(ValueError, match="training"):
        EndpointDataset(root, "umi_single", encode)


def test_astribot_retains_source_valid_fk_window_phase():
    frames = np.broadcast_to(np.zeros((544, 640, 3), np.uint8), (39, 544, 640, 3))

    class Head:
        gripper_scale = [1, 1]

        def predict(self, selected, windows, seed):
            np.testing.assert_array_equal(windows, [[6, 22], [22, 38]])
            values = np.zeros((2, 20))
            values[:, [3, 7, 13, 17]] = 1
            return values

    row = dict(
        platform="astribot",
        task_id="t",
        split="evaluation",
        episode_id="e",
        fps=30,
        idm_valid_starts=[6, 22],
    )
    metrics, _ = evaluate_idm(frames, frames, row, [(0, 39)], Head())
    assert metrics["position_mm"] == 0
    with pytest.raises(ValueError, match="audited"):
        evaluate_idm(frames, frames, row, [(0, 15), (15, 39)], Head())
