import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from roboworld100.applications.in_model_rl.config import checkpoint_contract
from roboworld100.applications.in_model_rl.models import WristPi05, build_sac
from roboworld100.applications.in_model_rl.rpl.checkpoint import (
    learner_state_dict,
    restore_learner_state,
)
from roboworld100.applications.in_model_rl.rpl.sac import gaussian_reference_kl_parts


@pytest.fixture
def config(model_tmpdir):
    from roboworld100.applications.in_model_rl.config import load_recipe

    root = Path(__file__).resolve().parents[1]
    data = OmegaConf.to_container(
        OmegaConf.load(root / "configs/applications/in_model_rl_world_model.yaml"), resolve=False
    )
    data["extends"] = str(root / "configs/applications/in_model_rl_sac.yaml")
    data["runtime"].update(
        output_root=str(model_tmpdir / "outputs"), exchange_root=str(model_tmpdir / "exchange")
    )
    data["model"]["dinov2_model"] = str(model_tmpdir / "dino")
    data["dsrl"]["pi05_checkpoint"] = str(model_tmpdir / "pi05")
    data["assets"] = {k: "0" * 64 for k in data["assets"]}
    data["tianji"].update(
        task="Move an object.",
        policy_task="Move an object.",
        train_episodes=[0, 1],
        eval_episodes=[2],
    )
    data["eval"]["eval_num_episodes"] = 1
    data["tianji"]["paths"].update(
        reset_dir=str(model_tmpdir / "resets"), tokenizer=str(model_tmpdir / "tokenizer")
    )
    artifact = model_tmpdir / "motion.json"
    payload = dict(
        schema="command-motion-v1",
        train_episodes=[0, 1],
        fps=10,
        reset_offset=25,
        world_stats_sha256="0" * 64,
        q01=[-1.0] * 16,
        q99=[1.0] * 16,
        max_step=[0.1] * 16,
        velocity_scale=[1.0] * 14,
        acceleration_scale=[10.0] * 14,
    )
    artifact.write_text(json.dumps(payload))
    data["assets"]["control_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    data["tianji"]["control"]["artifact"] = str(artifact)
    path = model_tmpdir / "config.yaml"
    OmegaConf.save(OmegaConf.create(data), path)
    return load_recipe(path)


def test_schedule_boundaries_and_final_budget():
    from roboworld100.applications.in_model_rl.train import (
        crossed,
        expected_updates,
        rank_episodes,
        round_updates,
    )

    assert round_updates(24960, 25000, 25000) == 0
    assert round_updates(24960, 25040, 25000) == 8
    assert round_updates(24960, 25000, 25000) == 0
    # Eight collectors align at exactly 625 rounds; other counts need a crossing rule.
    assert 25000 // 40 == 625
    assert round_updates(24990, 25005, 25000) == 1  # Three collectors, 15 physical steps.
    total = sum(round_updates(raw, raw + 40, 25000) for raw in range(0, 500000, 40))
    assert total == 95000 == expected_updates(500000)
    assert round_updates(24960, 25000, 25000) == 0
    assert crossed(24960, 25000, 25000)
    assert sum([rank_episodes(list(range(80, 100)), r, 8) for r in range(8)], []) != list(
        range(80, 100)
    )
    assert sorted(sum([rank_episodes(list(range(80, 100)), r, 8) for r in range(8)], [])) == list(
        range(80, 100)
    )


def test_detector_strict_and_resume():
    from roboworld100.applications.in_model_rl.environment import ConsecutiveDetector

    d = ConsecutiveDetector()
    for raw in (5, 10, 15, 20):
        assert not d.update(1.0, raw) and d.streak == 0
    assert not d.update(0.92578125, 25)
    assert not d.update(1.0, 30)
    restored = ConsecutiveDetector.from_state(d.state_dict())
    assert restored.update(1.0, 35)
    with pytest.raises(ValueError):
        restored.update(1.0, 35)
    other = ConsecutiveDetector()
    assert other.streak == 0
    d = ConsecutiveDetector()
    for raw in (5, 10, 15, 20):
        d.update(1.0, raw)
    assert not d.update(1.0, 25)
    assert d.update(1.0, 30)
    assert not d.update(0.0, 35)
    assert ConsecutiveDetector.from_state(d.state_dict()).fired


def test_motion_sum_history_projection(config):
    from roboworld100.applications.in_model_rl.control import ActionControl, Smoothness

    s = Smoothness(np.ones(14), np.ones(14), 0.1, 0.2, formula="sum_squared_excess_v2")
    q = np.repeat((np.arange(1, 6) * 0.2)[:, None], 16, axis=1)
    out = s.evaluate(q, np.zeros(16), np.full(14, 2.0), np.zeros(14))
    assert out["velocity_cost"] == pytest.approx(70 * (4 + 1))
    assert out["acceleration_penalty"] == pytest.approx(0, abs=1e-20)
    q[:, [7, 15]] = 1000
    assert (
        s.evaluate(q, np.zeros(16), np.full(14, 2.0), np.zeros(14))["velocity_cost"]
        == out["velocity_cost"]
    )
    s = Smoothness.from_config(config)
    q = np.random.default_rng(2).normal(0, 0.01, (10, 16))
    a = s.evaluate(q[:5], np.zeros(16), np.zeros(14), np.zeros(14))
    b = s.evaluate(q[5:], q[4], a["action_velocity"][-1], a["action_acceleration"][-1])
    arms = [*range(7), *range(8, 15)]
    v = np.diff(np.vstack([np.zeros(16), q])[:, arms], axis=0) / 0.1
    acceleration = np.diff(np.vstack([np.zeros(14), v]), axis=0) / 0.1
    np.testing.assert_allclose(
        np.r_[a["action_acceleration"], b["action_acceleration"]], acceleration
    )
    control = ActionControl.from_config(config)
    applied, audit = control.project(np.full((5, 16), 2, np.float32), np.zeros(16, np.float32))
    np.testing.assert_allclose(applied[:, 0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-6)
    assert audit["action_correction_penalty"] > 0
    with pytest.raises(ValueError):
        control.project(applied, np.full(16, 5.0))


def test_portable_config_and_restore_identity(config, model_tmpdir):
    from roboworld100.applications.in_model_rl.config import (
        algorithm_metadata,
        validate_algorithm_metadata,
    )

    a = algorithm_metadata(config)
    config.runtime.output_root = str(model_tmpdir / "moved")
    config.runtime.exchange_root = str(model_tmpdir / "other-exchange")
    config.dsrl.pi05_checkpoint = "/path/to/relocated-model"
    assert algorithm_metadata(config) == a
    validate_algorithm_metadata(a, config)
    config.tianji.detector.threshold = 0.8
    with pytest.raises(ValueError):
        validate_algorithm_metadata(a, config)


def test_reset_hash_and_alignment(config, model_tmpdir):
    from roboworld100.applications.in_model_rl.resets import ResetProvider

    root = Path(config.tianji.paths.reset_dir)
    root.mkdir()
    p = root / "episode_000.npz"
    np.savez(
        p,
        episode_index=0,
        frame_index=25,
        frame=np.zeros((352, 640, 3), np.uint8),
        state=np.zeros(16, np.float32),
    )
    m = root / "manifest.json"
    m.write_text(json.dumps({"files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()}}))
    config.assets.reset_manifest_sha256 = hashlib.sha256(m.read_bytes()).hexdigest()
    assert ResetProvider(config).load(0).frame_index == 25
    config.tianji.reset_offset = 26
    with pytest.raises(ValueError, match="alignment"):
        ResetProvider(config).load(0)
    config.tianji.reset_offset = 25
    p.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        ResetProvider(config).load(0)


def test_prepare_exact_reset_from_source(config, model_tmpdir, monkeypatch):
    import cv2
    import pyarrow as pa
    import pyarrow.parquet as pq

    from roboworld100.applications.in_model_rl.resets import ResetProvider, prepare, wrist_pair

    source, world = model_tmpdir / "source", model_tmpdir / "world"
    metadata, data = source / "meta/episodes/chunk-000", source / "data/chunk-000"
    for directory in (metadata, data, world / "episodes"):
        directory.mkdir(parents=True)
    (source / "meta/info.json").write_text('{"total_episodes":100,"fps":10}')
    row = {}
    videos = {}
    for i, camera in enumerate(("left_eye", "right_eye", "left_wrist", "right_wrist")):
        prefix = f"videos/observation.images.{camera}"
        row[f"{prefix}/chunk_index"] = row[f"{prefix}/file_index"] = 0
        row[f"{prefix}/from_timestamp"] = 1.5
        video = source / prefix / "chunk-000/file-000.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
        videos[str(video)] = i + 1
    pq.write_table(
        pa.Table.from_pylist([dict(episode_index=i, **row) for i in range(100)]),
        metadata / "file-000.parquet",
    )
    rows = [
        dict(episode_index=i, frame_index=0, timestamp=0.0, **{"observation.state": [1.0] * 30})
        for i in range(100)
    ]
    rows.insert(
        0,
        dict(
            episode_index=0, frame_index=1, timestamp=0.1, **{"observation.state": list(range(30))}
        ),
    )
    pq.write_table(pa.Table.from_pylist(rows), data / "file-000.parquet")

    class Capture:
        def __init__(self, path):
            self.color = videos[path]

        def set(self, prop, time):
            assert prop == cv2.CAP_PROP_POS_MSEC and time == 1600

        def read(self):
            return True, np.full((540, 960, 3), [0, 0, self.color], np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    for ep in range(100):
        (world / f"episodes/episode_{ep:06d}.npz").touch()
    out = Path(config.tianji.paths.reset_dir)
    for delta in (1_000_001, 1_000_000):
        np.savez(
            world / "episodes/episode_000000.npz",
            video=np.zeros((2, 352, 640, 3), np.uint8),
            actions=np.zeros((1, 16)),
            timestamps_ns=[0, 100_000_000 + delta],
        )
        if delta > 1_000_000:
            with pytest.raises(ValueError, match="timestamp mismatch"):
                prepare(source, world, out, episodes=1, offset=1)
            assert not out.exists()
    result = prepare(source, world, out, episodes=1, offset=1)
    config.assets.reset_manifest_sha256 = result["reset_manifest_sha256"]
    config.tianji.reset_offset = 1
    reset = ResetProvider(config).load(0)
    np.testing.assert_array_equal(reset.state, [*range(7), 28, *range(7, 14), 29])
    np.testing.assert_array_equal(reset.frame[2, ::320, 0], [1, 2])
    np.testing.assert_array_equal(wrist_pair(reset.frame)[0, ::320], [[3, 0, 0], [4, 0, 0]])


def test_calibration_reads_only_requested_training_episodes(model_tmpdir):
    from roboworld100.applications.in_model_rl.calibration import calibrate

    source = model_tmpdir / "demos"
    source.mkdir()
    stats = model_tmpdir / "stats.json"
    stats.write_text(json.dumps(dict(q01=[-1.0] * 16, q99=[1.0] * 16)))
    commands = np.repeat(np.linspace(0, 0.1, 31)[:, None], 16, axis=1).astype(np.float32)
    np.savez(
        source / "episode_000.npz", frame_index=np.arange(31), actions=commands, states=commands
    )
    # A malformed validation file must never be opened by this calibration.
    (source / "episode_080.npz").write_bytes(b"not demonstration data")
    first = calibrate(source, stats, [0])
    second = calibrate(source, stats, [0])
    assert first == second
    assert first["train_episodes"] == [0]
    assert first["provenance"]["physical_samples"] == 6
    assert list(first["provenance"]["source_hashes"]) == ["episode_000.npz"]


def test_world_padding_and_state(config):
    from roboworld100.applications.in_model_rl.calibration import load_calibration
    from roboworld100.applications.in_model_rl.world_worker import infer, pad_actions

    data, _ = load_calibration(config)
    action = np.arange(80, dtype=np.float32).reshape(5, 16) / 100
    padded = pad_actions(action, 16, 32)
    np.testing.assert_array_equal(padded[5:, :16], np.repeat(action[-1:], 11, axis=0))
    assert np.count_nonzero(padded[:, 16:]) == 0

    class Backend:
        action_channels = 32

        def generate(self, frame, actions, **kwargs):
            assert kwargs == dict(seed=7, generation_steps=5)
            return np.repeat(frame[None], 17, axis=0)

    frame = np.zeros((352, 640, 3), np.uint8)
    payload = dict(
        protocol_version=np.array(2),
        rank=np.array(0),
        run_id=np.array("test"),
        actions=action,
        frame=frame,
        seed=np.array(7),
    )
    result = infer(Backend(), payload, config, data, 0, "test")
    assert result["frames"].shape == (5, 352, 640, 3)
    np.testing.assert_array_equal(result["state"], action[-1])
    with pytest.raises(ValueError):
        infer(Backend(), payload, config, data, 1, "test")


def test_world_exchange_roundtrip(config, model_tmpdir):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from roboworld100.applications.in_model_rl.calibration import load_calibration
    from roboworld100.applications.in_model_rl.world_worker import (
        AtomicNpzWorldClient,
        serve_request,
    )

    calibration, _ = load_calibration(config)
    client = AtomicNpzWorldClient(model_tmpdir / "ipc", timeout_seconds=3, poll_seconds=0.001)

    class Backend:
        action_channels = 16

        def generate(self, frame, actions, **kwargs):
            return np.repeat(frame[None], 17, axis=0)

    def service():
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            requests = list(client.requests.glob("*.npz"))
            if requests:
                return serve_request(requests[0], Backend(), config, calibration, 0, "test")
            time.sleep(0.001)
        raise TimeoutError("no request received")

    frame = np.zeros((352, 640, 3), np.uint8)
    actions = np.zeros((5, 16), np.float32)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(service)
        result = client.step(
            frame,
            np.zeros(16, np.float32),
            actions,
            episode_index=0,
            policy_chunk_index=0,
            seed=7,
            run_id="test",
            rank=0,
            episode_id="ep0",
            policy_version=0,
        )
        assert future.result()
    np.testing.assert_array_equal(result.state, actions[-1])
    assert not client.pending_files()


def test_environment_once_per_chunk_and_real_terminal_state(config, model_tmpdir):
    from roboworld100.applications.in_model_rl.environment import Environment
    from roboworld100.applications.in_model_rl.resets import InitialObservation
    from roboworld100.applications.in_model_rl.world_worker import WorldStepResult

    class Provider:
        def load(self, ep):
            return InitialObservation(
                ep, 25, np.zeros((352, 640, 3), np.uint8), np.zeros(16, np.float32)
            )

    class Decoder:
        def infer(self, frame, state, noise, instruction):
            return np.repeat(state[None], 5, axis=0) + 0.001

    class Reward:
        calls = 0

        def __call__(self, history, task, episode):
            self.calls += 1
            assert len(history) == 1 + 5 * self.calls
            return 0.8, 1.0

    class World:
        calls = 0

        def step(self, frame, state, actions, **kw):
            self.calls += 1
            return WorldStepResult(np.repeat(frame[None], 5, axis=0), actions[-1].copy(), (0.01,))

    reward = Reward()
    env = Environment(
        config,
        0,
        Provider(),
        Decoder(),
        lambda x: np.zeros(768, np.float32),
        reward,
        model_tmpdir / "ipc",
        "test",
    )
    env.world = World()
    obs = env.reset(0)
    for i in range(6):
        obs, r, done, trunc, info = env.step(np.zeros(32, np.float32), 0)
        assert done == (i == 5)
        np.testing.assert_array_equal(
            obs["state"], np.array(info["action_executed"][-1], np.float32)
        )
        assert r == pytest.approx(
            -1 + 0.8 - info["action_correction_penalty"] - info["smoothness_penalty"]
        )
    assert reward.calls == env.world.calls == 6
    snapshot = env.state_dict()
    env.load_state_dict(snapshot)
    assert env.detector.fired and env.previous_velocity.shape == (14,)


def populate(alg):
    for i in range(140):
        obs = dict(
            state=np.full(16, i / 200, np.float32),
            dino_embedding=np.full(768, 0.1, np.float32),
            previous_velocity=np.zeros(14, np.float32),
        )
        nxt = {k: v + 0.001 for k, v in obs.items()}
        alg.buffer.add(
            info={"relabeled_reward": 0.6, "success_prob": 0.8, "env_reward": -1.0},
            obs=obs,
            action=np.full(32, 0.01, np.float32),
            reward=-0.4,
            next_obs=nxt,
            done=i % 17 == 0,
            truncated=i % 23 == 0,
            episode_id=f"ep{i // 48}",
            step_in_episode=i % 48,
            timestamp=float(i),
        )


def test_sac_frozen_reference_and_exact_next_update(config):
    torch.set_num_threads(1)
    # Small networks reduce test cost; scientific defaults are checked separately.
    config.policy.mlp.hidden_dims = [16, 16]
    config.value_function.mlp.hidden_dims = [24, 16, 8]
    config.buffer.capacity = 132
    a = build_sac(config, torch.device("cpu"))
    populate(a)
    obs = {k: torch.from_numpy(v).unsqueeze(0) for k, v in a.buffer.buffer[0].obs.items()}
    mu, log_std, _ = a.actor.get_action_dist_params(obs)
    torch.testing.assert_close(log_std.exp(), torch.full_like(log_std, 0.1))
    assert a.actor_regularization_loss(obs, mu, log_std).item() == pytest.approx(0, abs=1e-6)
    shift, var = gaussian_reference_kl_parts(mu + 0.1, log_std, mu, log_std)
    assert shift.item() == pytest.approx(16, rel=1e-5) and var.item() == pytest.approx(0, abs=1e-6)
    from roboworld100.applications.in_model_rl.models import ResidualNoisePolicy

    latent, logp, mean, std = ResidualNoisePolicy(a.actor).sample(obs, deterministic=True)
    torch.testing.assert_close(latent, mean.tanh())
    torch.testing.assert_close(std, log_std.exp())
    assert logp.shape == (1,) and torch.isfinite(logp).all()
    reference = a.reference_fingerprint()
    a.train_step()
    path = Path(config.runtime.output_root).parent / "learner.pt"
    torch.save(learner_state_dict(checkpoint_contract(config), a, 25040), path)
    snapshot = torch.load(path, map_location="cpu", weights_only=False)
    expected = a.train_step()
    b = build_sac(config, torch.device("cpu"))
    restore_learner_state(checkpoint_contract(config), b, snapshot)
    actual = b.train_step()
    for k in ("actor_loss", "critic_loss", "target_q_mean", "ent_coef"):
        assert actual[k] == expected[k]
    for name in ("actor", "critic", "critic_target", "reference_actor"):
        for k, v in getattr(a, name).state_dict().items():
            torch.testing.assert_close(v, getattr(b, name).state_dict()[k], atol=0, rtol=0)
    from roboworld100.applications.in_model_rl.rpl.checkpoint import load_algorithm, save_algorithm

    native = path.parent / "algorithm"
    save_algorithm(a, native, 25045, 0, {})
    warm = build_sac(config, torch.device("cpu"))
    load_algorithm(warm, native)
    assert not warm.buffer and warm._n_updates == a._n_updates
    assert next(warm.actor.parameters()) is warm.actor_optimizer.param_groups[0]["params"][0]
    torch.testing.assert_close(warm.actor.state_dict(), a.actor.state_dict(), atol=0, rtol=0)
    assert a.gamma == pytest.approx(0.99**5, rel=1e-15)
    assert a.reference_fingerprint() == b.reference_fingerprint() == reference
    assert not any(p.requires_grad for p in b.reference_actor.parameters())
    assert b.buffer._write_pos == 140 % 132
    ids = b.buffer.sample_indices(128)
    assert len(ids) == len(set(ids)) == 128
    bad = copy.deepcopy(snapshot)
    bad["checkpoint_compatibility_id"] = "other-contract"
    with pytest.raises(ValueError):
        restore_learner_state(checkpoint_contract(config), b, bad)


def test_noise_expansion_and_default_architecture(config):
    noise = torch.arange(64, dtype=torch.float32).reshape(2, 32)
    repeated = WristPi05.repeat_noise(noise)
    assert repeated.shape == (2, 50, 32)
    for i in range(50):
        torch.testing.assert_close(repeated[:, i], noise, atol=0, rtol=0)
    assert list(config.policy.mlp.hidden_dims) == [512, 512]
    assert list(config.value_function.mlp.hidden_dims) == [768, 512, 256]
    assert config.online_algorithm.num_critics == 5
    assert config.online_algorithm.batch_size == 128
    assert config.dsrl.actor_output_init_gain == 0.01
    assert config.tianji.regularization.initial_actor_std == 0.1
    assert config.tianji.control.correction_penalty_weight == 0.01


def test_table20_matches_runtime(config):
    from roboworld100.applications.in_model_rl import reward
    from roboworld100.applications.in_model_rl.control import ActionControl, Smoothness
    from roboworld100.applications.in_model_rl.rpl.sac import gaussian_reference_kl

    control = ActionControl.from_config(config)
    smooth = Smoothness.from_config(config)
    rng = np.random.default_rng(1701)
    previous = rng.uniform(-0.8, 0.8, 16).astype(np.float32)
    velocity = rng.normal(size=14)
    raw = rng.normal(size=(5, 16)).astype(np.float32)
    applied, audit = control.project(raw, previous)
    expected = reward.project_action_chunk(
        raw, previous, control.lower, control.upper, control.max_step, project_grippers=True
    )
    np.testing.assert_allclose(applied, expected, atol=1e-7)
    correction = reward.projection_correction_cost(raw, applied, control.max_step)
    assert correction == pytest.approx(audit["action_correction_cost"])
    motion = smooth.evaluate(applied, previous, velocity, np.zeros(14))
    v, a = reward.command_velocity_and_acceleration(applied, previous, velocity, 0.1)
    vn, an = reward.normalized_motion(v, a, smooth.sv, smooth.sa)
    cv, ca = reward.velocity_cost(vn), reward.acceleration_cost(an)
    assert cv == pytest.approx(motion["velocity_cost"])
    assert ca == pytest.approx(motion["acceleration_cost"])
    assert smooth.formula == "sum_squared_excess_v2"
    assert (smooth.lv, smooth.la) == (0.0019738817179516437, 0.004797940643397393)
    penalty = reward.compute_dynamics_penalty(correction, cv, ca)
    assert reward.compute_step_reward(0.68, penalty) == pytest.approx(
        -0.32 - audit["action_correction_penalty"] - motion["smoothness_penalty"], rel=1e-13
    )
    mu, logs, ref, ref_logs = [
        torch.tensor(rng.normal(0, 0.25, (4, 32)), dtype=torch.float32) for _ in range(4)
    ]
    expected_kl = reward.gaussian_kl_divergence(mu, logs.exp(), ref, ref_logs.exp()).mean()
    assert gaussian_reference_kl(mu, logs, ref, ref_logs).item() == pytest.approx(expected_kl)


@pytest.fixture
def recipe_assets(config, model_tmpdir):
    cfg_path = model_tmpdir / "config.yaml"
    recipe = OmegaConf.load(cfg_path)
    hashes = {}
    root = Path(config.tianji.paths.reset_dir)
    root.mkdir()
    for ep in [0, 1, 2]:
        path = root / f"episode_{ep:03}.npz"
        np.savez(
            path,
            episode_index=ep,
            frame_index=25,
            frame=np.zeros((352, 640, 3), np.uint8),
            state=np.zeros(16, np.float32),
        )
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps({"files": hashes, "schema": "reset-images-state-v1", "offset": 25})
    )
    recipe.assets.reset_manifest_sha256 = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for key, loc in [
        ("pi05_sha256", config.dsrl.pi05_checkpoint),
        ("dino_sha256", config.model.dinov2_model),
    ]:
        path = Path(loc) / "model.safetensors"
        path.parent.mkdir()
        path.write_bytes(b"test weight identity")
        recipe.assets[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    Path(config.tianji.paths.tokenizer).mkdir()
    recipe.experiment = {"task": "pour_balls", "simulator_arm": "play_dsrl"}
    OmegaConf.save(recipe, cfg_path)
    return cfg_path


def test_trainer_execution_and_asset_preflight(config, model_tmpdir, monkeypatch, recipe_assets):
    from roboworld100.applications.in_model_rl import train
    from roboworld100.applications.in_model_rl.cli import main
    from roboworld100.applications.in_model_rl.trainer import InModelRLTrainer

    cfg_path = recipe_assets
    trainer = InModelRLTrainer(cfg_path)
    assert trainer.preflight()["resets_checked"] == 3
    seen = {}

    def record(cfg, out, **options):
        seen.update(task=cfg.tianji.task, out=out, **options)

    monkeypatch.setattr(train, "run", record)
    out = model_tmpdir / "run"
    main(
        [
            "--config",
            str(cfg_path),
            "--output-dir",
            str(out),
            "--task",
            "pour_balls",
            "--simulator-arm",
            "play_dsrl",
            "--resume",
        ]
    )
    assert seen["out"] == out and seen["resume"] and not seen["base"]
    assert seen["task"] == config.tianji.task
    with pytest.raises(ValueError, match="conflicts"):
        trainer.train("roll_a_dice", "play_dsrl", out)


def test_cpu_runtime_imports_without_optional_packages():
    import subprocess
    import sys

    code = """
import importlib, importlib.abc, pkgutil, sys
class ExternalPackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'robometer', 'gymnasium', 'wandb', 'lerobot'}:
            raise AssertionError(f'eager optional dependency: {fullname}')
sys.meta_path.insert(0, ExternalPackages())
import roboworld100.applications.in_model_rl as package
for info in pkgutil.walk_packages(package.__path__, package.__name__ + '.'):
    importlib.import_module(info.name)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_collector_training_and_full_resume(recipe_assets, model_tmpdir, monkeypatch):
    """Drive preflight, the persistent factory, real SAC and both snapshot writers."""
    import functools
    import os
    import subprocess
    import sys
    import time

    from roboworld100.applications.in_model_rl import train
    from roboworld100.applications.in_model_rl.trainer import InModelRLTrainer

    recipe = OmegaConf.load(recipe_assets)
    recipe.training = {"num_envs": 1, "num_rollouts": 10, "save_interval": 5, "seed": 0}
    recipe.env["max_episode_steps"] = 5
    recipe.online_algorithm = {"batch_size": 2, "learning_starts": 0}
    recipe.policy = {"mlp": {"hidden_dims": [8, 8]}}
    recipe.value_function = {"mlp": {"hidden_dims": [8, 8]}}
    OmegaConf.save(recipe, recipe_assets)
    run_dir = model_tmpdir / "run"
    ready = Path(recipe.runtime.exchange_root) / "cosmos_0" / "ready.json"
    backend_module = model_tmpdir / "synthetic_world.py"
    backend_module.write_text(
        "import numpy as np\n"
        "class Backend:\n"
        "    action_channels=16\n"
        "    identity=stats_sha256='0'*64\n"
        "    def generate(self,frame,actions,**options):\n"
        "        return np.broadcast_to(frame,(len(actions)+1,*frame.shape))\n"
        "def load(cfg): return Backend()\n"
    )

    class Decoder:
        policy = torch.nn.Identity()

        def infer(self, frame, state, noise, instruction):
            assert noise.shape == (32,)
            return np.repeat(state[None], 5, axis=0) + noise[:16] * 0.01

    class Encoder:
        model = torch.nn.Identity()

        def __call__(self, frame):
            return np.zeros(768, np.float32)

    monkeypatch.setattr(train, "Dino", lambda cfg, device: Encoder())
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    init = train.dist.init_process_group
    trainer = InModelRLTrainer(
        recipe_assets, frozen_generator=Decoder(), score_prefix=lambda *args: (0.5, 0.25)
    )
    root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable,
        str(root / "scripts/run_in_model_rl.py"),
        "--mode",
        "world-worker",
        "--config",
        str(recipe_assets),
        "--factory",
        "synthetic_world:load",
        "--rank",
        "0",
        "--run-id",
        run_dir.name,
    ]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(model_tmpdir), str(root)))}
    with subprocess.Popen(command, env=env) as worker:
        try:
            deadline = time.monotonic() + 30
            while not ready.is_file():
                assert worker.poll() is None and time.monotonic() < deadline
                time.sleep(0.05)
            uninterrupted = model_tmpdir / "uninterrupted" / run_dir.name
            for directory, step, resume in (
                (run_dir, 5, False),
                (run_dir, 10, True),
                (uninterrupted, 10, False),
            ):
                # Independent FileStores exercise a new process group on resume.
                monkeypatch.setattr(
                    train.dist,
                    "init_process_group",
                    functools.partial(
                        init,
                        init_method=(model_tmpdir / f"store-{step}-{resume}").as_uri(),
                        rank=0,
                        world_size=1,
                    ),
                )
                trainer.train(output_dir=directory, device="cpu", target_raw=step, resume=resume)
                status = json.loads((directory / "training_status.json").read_text())
                assert status["raw_steps"] == step
                assert status["sac_updates"] == status["transitions"] == step // 5
                assert status["actor_updated"] and status["ranks"][0]["exchange_clean"]
                latest = directory / "checkpoints/latest"
                assert json.loads((latest / "COMPLETE").read_text())["raw"] == step
                assert (
                    directory / "checkpoints/algorithm" / str(step) / "checkpoint_manifest.json"
                ).is_file()
        finally:
            worker.terminate()

    def snapshot(directory, name):
        return torch.load(
            directory / f"checkpoints/latest/{name}.pt", map_location="cpu", weights_only=False
        )

    resumed, direct = snapshot(run_dir, "learner"), snapshot(uninterrupted, "learner")
    for key in (
        "actor",
        "reference_actor",
        "critic",
        "critic_target",
        "actor_optimizer",
        "critic_optimizer",
        "ent_coef_optimizer",
        "log_ent_coef",
        "torch_random_state",
        "next_sample_indices",
    ):
        torch.testing.assert_close(resumed[key], direct[key], rtol=0, atol=0)
    for key in ("kl_controller", "episode_tracker", "python_random_state"):
        assert resumed[key] == direct[key]
    np.testing.assert_equal(resumed["numpy_random_state"], direct["numpy_random_state"])
    for key in resumed["replay"].keys() - {"info", "timestamp"}:
        np.testing.assert_equal(resumed["replay"][key], direct["replay"][key])
    np.testing.assert_equal(
        snapshot(run_dir, "rank_0")["environment"], snapshot(uninterrupted, "rank_0")["environment"]
    )


def test_http_prefix_client(monkeypatch, model_tmpdir):
    import sys
    from types import ModuleType

    from roboworld100.applications.in_model_rl.environment import OfficialReward

    root = model_tmpdir / "third_party"
    checkout = root / "robometer"
    (checkout / "robometer").mkdir(parents=True)
    monkeypatch.setenv("ROBOWORLD100_THIRD_PARTY_ROOT", str(root))
    monkeypatch.setattr(sys, "path", list(sys.path))
    api = ModuleType("robometer.evals.eval_utils")
    frames = np.zeros((6, 168, 640, 3), dtype=np.uint8)

    def sample(*, raw_data, max_frames, sample_type):
        assert (max_frames, sample_type, raw_data["task"], raw_data["id"]) == (
            8,
            "progress",
            "pour",
            "trial",
        )
        assert raw_data["metadata"] == {"subsequence_length": 6}
        np.testing.assert_array_equal(raw_data["frames"], frames)
        return "sample"

    def post(url, files, data, timeout_s):
        assert (url, files, data, timeout_s) == ("http://localhost:8000", {}, ["sample"], 120.0)
        return {
            "outputs_progress": {"progress_pred": [[0.1, 0.75]]},
            "outputs_success": {"success_probs": [[0.2, 0.875]]},
        }

    api.raw_dict_to_sample = sample
    api.build_payload = lambda samples: ({}, samples)
    api.post_batch_npy = post
    monkeypatch.setitem(sys.modules, api.__name__, api)
    assert OfficialReward("http://localhost:8000")(frames, "pour", "trial") == (0.75, 0.875)
    assert str(checkout) in sys.path
