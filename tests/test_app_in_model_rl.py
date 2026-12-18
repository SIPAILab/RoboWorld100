import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from roboworld100.applications.in_model_rl import reward as r
from roboworld100.applications.in_model_rl.config import ARMS, TASKS, DSRLConfig
from roboworld100.applications.in_model_rl.trainer import InModelRLTrainer, LatentNoisePolicy

SCRIPT = "run_in_model_rl.py"
ROOT = Path(__file__).resolve().parents[1]


def cli(*args, check=True):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        check=check,
    )


def test_gaussian_kl_and_bounded_latent():
    actual = r.gaussian_kl_divergence([[1, 2], [0, 0]], [2, 1], [0, 0], [1, 2])
    expected = [(4 + 1 - 1 + 0.25 + 1 - 1) / 2, (4 - 1 + 0.25 - 1) / 2]
    np.testing.assert_allclose(actual, expected)
    assert r.gaussian_kl_divergence([0], [1], [0], [2]) == pytest.approx((0.25 - 1) / 2 + np.log(2))
    assert r.gaussian_kl_divergence([3], [2], [3], [2]) == 0
    with pytest.raises(ValueError):
        r.gaussian_kl_divergence([0], [0], [1], [1])
    np.testing.assert_allclose(r.latent_noise([0, 1], [1, 2], [0, -1], 0.5), [0, -0.5 * np.tanh(1)])


def test_recursive_joint_projection_and_correction():
    raw = np.array([[5, -8], [9, 8], [-5, 8]], dtype=float)
    prev = [1, -1]
    projected = r.project_action_chunk(raw, prev, [-2, -3], [4, 4], [2, 1])
    np.testing.assert_equal(projected, [[3, -2], [4, -1], [2, 0]])
    assert r.projection_correction_cost(raw, projected, [2, 1]) == pytest.approx(
        (1 + 36 + 6.25 + 81 + 12.25 + 64) / 6
    )
    full = np.zeros((2, 16))
    full[:, [7, 15]] = [[120, -90], [-40, 100]]
    full[:, 0] = [10, 10]
    live = r.project_action_chunk(full, np.zeros(16), -2, 2, 1, project_grippers=True)
    np.testing.assert_array_equal(live[:, [7, 15]], [[1, -1], [0, 0]])
    result = r.project_action_chunk(full, np.zeros(16), -2, 2, 1)
    np.testing.assert_array_equal(result[:, [7, 15]], full[:, [7, 15]])
    assert r.projection_correction_cost(full, result, 1) == (81 + 64) / (2 * 14)
    assert r.velocity_cost(full) == 2 * (100 + 81)
    assert r.acceleration_cost(full) == 2 * (9.5 + 81)
    with pytest.raises(ValueError):
        r.project_action_chunk(raw, prev, 10, 11, 1)


def test_motion_derivatives_history_scaling_and_step_reward():
    v, a = r.command_velocity_and_acceleration(
        [[2.0, -1.0], [3.0, 1.0]], [1.0, 0.0], [1.0, -4.0], 0.5
    )
    np.testing.assert_equal(v, [[2, -2], [2, 4]])
    np.testing.assert_equal(a, [[2, 4], [0, 12]])
    v2, a2 = r.command_velocity_and_acceleration([[3.0, 0.0]], [3.0, 1.0], v[-1], 0.5)
    np.testing.assert_equal(v2, [[0, -2]])
    np.testing.assert_equal(a2, [[-4, -12]])
    vn, an = r.normalized_motion(v, a, [1, 4], [2, 4])
    np.testing.assert_equal(vn, [[2, -0.5], [2, 1]])
    np.testing.assert_equal(an, [[1, 1], [0, 3]])
    np.testing.assert_equal(r.squared_excess([-3, -1, -0.5, 0, 1, 2]), [4, 0, 0, 0, 0, 1])
    np.testing.assert_equal(
        r.huber_penalty([-3, -1, -0.5, 0, 1, 2]), [2.5, 0.5, 0.125, 0, 0.5, 1.5]
    )
    cv, ca = r.velocity_cost(vn), r.acceleration_cost(an)
    assert cv == 11.25
    assert ca == 7.5
    penalty = r.compute_dynamics_penalty(0.25, cv, ca)
    assert penalty == pytest.approx(
        -0.01 * 0.25 - 0.0019738817179516437 * 11.25 - 0.004797940643397393 * 7.5
    )
    assert r.compute_step_reward(0.6, penalty) == pytest.approx(-0.4 + penalty)
    assert r.compute_step_reward(0.6, penalty, 2) == pytest.approx(0.2 + penalty)


def test_frozen_generator_and_sac_reference():
    z = np.linspace(-1, 1, 32)

    def generator(image, state, prompt, noise):
        assert (image, state, prompt) == (1, 2, "task")
        np.testing.assert_equal(noise, np.tile(z, (50, 1)))
        return np.tile(np.arange(50)[:, None], (1, 16))

    np.testing.assert_equal(
        r.generate_action_chunk(generator, 1, 2, "task", z), np.tile(np.arange(5)[:, None], (1, 16))
    )
    assert r.progress_reward(lambda h, p, i: (h[-1], 0.02), [0.2, 0.7], "task", "trial") == 0.7
    targets = r.critic_target(np.array([2.0, 1]), [False, True], [[2, 6], [8, 10]], 0.5, 2)
    np.testing.assert_equal(targets, [3, 1])
    assert r.critic_loss([[2, 1], [4, 1]], targets) == 3.5
    assert r.temperature_loss(2.0, [-1.0, -3.0], -16) == 36
    np.testing.assert_equal(r.update_target_critic([0, 4], [4, 0], 0.25), [1, 3])


def test_exact_table21_and_trainer_boundary():
    values = yaml.safe_load((ROOT / "configs/applications/dsrl_sac.yaml").read_text())
    expected = dict(
        noise_dim=32,
        noise_bound=1.0,
        action_horizon=50,
        executed_action_length=5,
        actor_hidden_dims=(512, 512),
        critic_hidden_dims=(768, 512, 256),
        init_mean_gain=0.01,
        init_pre_tanh_std=0.1,
        kl_coeff=0.01,
        num_critics=5,
        target_critic_subset_size=2,
        target_entropy=-16.0,
        actor_lr=0.00001,
        critic_lr=0.00001,
        temperature_lr=0.0003,
        actor_weight_decay=0.000001,
        critic_weight_decay=0.000001,
        batch_size=128,
        discount=0.99,
        critic_updates_per_actor_update=1,
        utd=1,
        tau=0.005,
        warmup_steps=25000,
        max_training_steps=500000,
        max_episode_steps=240,
        progress_reward_weight=1.0,
        lambda_c=0.01,
        lambda_v=0.001974,
        lambda_a=0.004798,
    )
    assert (
        asdict(DSRLConfig.from_mapping(values["hyperparameters"]))
        == expected
        == asdict(DSRLConfig())
    )
    assert tuple(values["simulator_arms"]) == ARMS and tuple(values["tasks"]) == TASKS
    with pytest.raises(ValueError):
        DSRLConfig.from_mapping(dict(values["hyperparameters"], tau=1))
    assert LatentNoisePolicy.__abstractmethods__ == {"sample"}
    trainer = InModelRLTrainer(DSRLConfig())
    plan = trainer.train("pour_balls", "play_dsrl", dry_run=True)
    assert plan["runtime_config"]["dsrl"]["noise_dim"] == expected["noise_dim"]
    assert "assets.control_sha256" in plan["required_fields"]


def test_rl_cli(model_tmpdir):
    assert "--simulator-arm" in cli("--help").stdout
    out = model_tmpdir / "unused"
    flags = ["--task", "clean_tea_residue", "--simulator-arm", "play_dsrl", "--output-dir", out]
    assert json.loads(cli(*flags, "--dry-run").stdout)["hyperparameters"]["discount"] == 0.99
    failure = cli(*flags, check=False)
    assert failure.returncode and "Fill the live recipe fields" in failure.stderr
    assert not out.exists()


@pytest.mark.parametrize(
    "mode", ["train", "preflight", "world-worker", "prepare-resets", "calibrate"]
)
def test_cli_modes(mode, model_tmpdir):
    out = model_tmpdir / "untouched"
    cmd = ["--mode", mode]
    if mode in ("train", "prepare-resets", "calibrate"):
        cmd.extend(["--output-dir", str(out)])
    plan = json.loads(cli(*cmd, "--dry-run").stdout)
    assert plan["mode"] == mode and not out.exists()
    assert "--dry-run" in cli("--mode", mode, "--help").stdout


def test_prepare_resets_entrypoint(model_tmpdir):
    script = ROOT / "scripts/prepare_rl_resets.py"
    out = model_tmpdir / "resets"
    args = [sys.executable, str(script)]
    assert "--source-dataset" in subprocess.check_output(args + ["--help"], text=True)
    plan = subprocess.check_output(args + ["--dry-run", "--output", str(out)], text=True)
    assert json.loads(plan)["offset"] == 25 and not out.exists()


def test_resets_prepare_supports_release_125_tianji_and_prepared_world_layout(model_tmpdir):
    import cv2
    import pyarrow as pa
    import pyarrow.parquet as pq

    from roboworld100.applications.in_model_rl import resets

    source = model_tmpdir / "tianji_release"
    (source / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (source / "data" / "chunk-000").mkdir(parents=True)
    (source / "meta" / "info.json").write_text(json.dumps({"total_episodes": 125, "fps": 10}))

    n_frames = 4
    state30 = np.ones((n_frames, 30), dtype=np.float32) * 0.25
    ep_rows = []
    data_rows = []
    for ep in range(125):
        split = "training" if ep < 100 else ("evaluation" if ep < 120 else "long_rollout")
        rec = {
            "episode_index": ep,
            "length": n_frames,
            "split": split,
            "data/chunk_index": 0,
            "data/file_index": 0,
        }
        for cam in resets.CAMERA_NAMES:
            prefix = f"videos/observation.images.{cam}"
            rec.update(
                {
                    f"{prefix}/chunk_index": 0,
                    f"{prefix}/file_index": 0,
                    f"{prefix}/from_timestamp": 0.0,
                }
            )
        ep_rows.append(rec)
        for fi in range(n_frames):
            data_rows.append(
                {
                    "episode_index": ep,
                    "frame_index": fi,
                    "timestamp": fi / 10.0,
                    "observation.state": state30[fi].tolist(),
                }
            )
    pq.write_table(
        pa.Table.from_pylist(ep_rows), source / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )
    pq.write_table(pa.Table.from_pylist(data_rows), source / "data" / "chunk-000" / "file-000.parquet")
    for cam in resets.CAMERA_NAMES:
        vpath = source / f"videos/observation.images.{cam}/chunk-000/file-000.mp4"
        vpath.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"mp4v"), 10, (960, 540))
        assert writer.isOpened()
        try:
            for _ in range(n_frames):
                writer.write(np.full((540, 960, 3), 50, np.uint8))
        finally:
            writer.release()

    world = model_tmpdir / "world_prepared"
    for ep in range(100):
        ep_dir = world / "train" / f"episode_{ep:06d}_000"
        ep_dir.mkdir(parents=True)
        np.savez(
            ep_dir / "episode.npz",
            video=np.zeros((n_frames, 352, 640, 3), dtype=np.uint8),
            actions=np.zeros((n_frames - 1, 16), dtype=np.float32),
            timestamps_ns=np.arange(n_frames, dtype=np.int64) * 100_000_000,
        )

    out = model_tmpdir / "resets_out"
    summary = resets.prepare(source, world, out, episodes=2, offset=2)
    assert summary["episodes"] == 2
    assert (out / "manifest.json").is_file()
    assert (out / "episode_000.npz").is_file() and (out / "episode_001.npz").is_file()
