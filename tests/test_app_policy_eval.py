import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from roboworld100.applications.policy_eval.adapter import (
    FRAME_SHAPE,
    compose_tianji_mosaic,
    horizons,
    observation_hashes,
    policy_wrist_views,
    prepare_initial,
)
from roboworld100.applications.policy_eval.environment import SimulatorEnvironment
from roboworld100.applications.policy_eval.metrics import (
    binomial_ci,
    success_rate_gap,
    summarize_labels,
)
from roboworld100.applications.policy_eval.runner import rollout
from roboworld100.applications.policy_eval.validation import EVAL_INDICES, load_cohort, load_initial

ROOT = Path(__file__).resolve().parents[1]


def test_tianji_camera_order_and_missing_rows():
    views = []
    for n in [10, 20, 30, 40]:
        view = np.empty((540, 960, 3), dtype=np.uint8)
        view[:] = (np.arange(180, dtype=np.uint8).repeat(3) + n)[:, None, None]
        views.append(view)
    mosaic = compose_tianji_mosaic(*views)
    np.testing.assert_equal(mosaic[0], mosaic[4])
    np.testing.assert_equal(mosaic[-1], mosaic[-5])
    np.testing.assert_equal(mosaic[2, 0], 10)
    np.testing.assert_equal(mosaic[2, 320], 20)
    wrists = policy_wrist_views(mosaic)
    for side, start in (("left_wrist", 30), ("right_wrist", 40)):
        v = wrists[side]
        assert v.shape == (180, 320, 3)
        np.testing.assert_equal(v[:168, 0, 0], np.arange(168) + start)
        np.testing.assert_equal(v[-12:], start + 167)


@pytest.mark.parametrize("first_valid", [0, 1])
def test_initial_image_and_proprioception_use_same_first_valid_frame(first_valid):
    accessed, images = [], []

    def state_at(index):
        accessed.append(index)
        return np.arange(30) + index if index == first_valid else np.zeros(30)

    def views_at(index):
        images.append(index)
        return [np.full((540, 960, 3), index, dtype=np.uint8)] * 4

    index, rgb, state = prepare_initial(state_at, views_at)
    assert index == first_valid and accessed == list(range(index + 1)) and images == [index]
    np.testing.assert_equal(rgb, index)
    np.testing.assert_equal(state, np.array([*range(7), 28, *range(7, 14), 29]) + index)
    with pytest.raises(ValueError, match="Neither"):
        prepare_initial(lambda i: np.zeros(16), lambda i: pytest.fail("Read invalid frame"))


def test_shared_initial_cohort_and_rejection_of_future_fields(model_tmpdir):
    frame = np.zeros(FRAME_SHAPE, np.uint8)
    state = np.ones(16, np.float32)
    file = model_tmpdir / "initial.npz"
    np.savez(file, frame=frame, state=state)
    row = dict(initial_npz=file.name, **observation_hashes(frame, state))
    cohort = dict(
        task="wipe_whiteboard",
        training_source_ids=dict(policy=["train"], play=[], task_centered=[]),
        evaluation=[
            dict(row, source_id=f"eval{i}", source_episode_index=i, frame_index=int(i == 138))
            for i in EVAL_INDICES
        ],
    )
    path = model_tmpdir / "cohort.json"
    path.write_text(json.dumps(cohort))
    rows = load_cohort(path, cohort["task"], strict_paper=True)
    cohort["evaluation"] = cohort["evaluation"][:2]
    path.write_text(json.dumps(cohort))
    assert len(load_cohort(path, cohort["task"])) == 2
    with pytest.raises(ValueError, match="published"):
        load_cohort(path, cohort["task"], strict_paper=True)
    for invalid in ([], [rows[0], rows[0]]):
        path.write_text(json.dumps(dict(cohort, evaluation=invalid)))
        with pytest.raises(ValueError):
            load_cohort(path, cohort["task"])
    with pytest.raises(ValueError, match="differs"):
        load_initial(dict(rows[0], state_sha256="different"))
    cohort["training_source_ids"]["play"] = [rows[0]["source_id"]]
    path.write_text(json.dumps(cohort))
    with pytest.raises(ValueError, match="overlaps"):
        load_cohort(path, cohort["task"])
    np.savez(file, frame=frame, state=state, actions=np.ones((32, 16)))
    with pytest.raises(ValueError, match="only frame and state"):
        load_initial(rows[0])


def test_pair_requires_identical_rgb_and_proprioception():
    from roboworld100.applications.policy_eval.validation import verify_paired_initials

    left = dict(
        source_id="episode",
        frame_index=1,
        initial=dict(rgb_sha256="rgb", state_sha256="state"),
        policy_checkpoint="pi05",
        policy_prompt="wipe",
        world_prompt="wipe the board",
    )
    assert verify_paired_initials([left], [dict(left)]) == ["episode"]
    for field in ("rgb_sha256", "state_sha256"):
        right = dict(left, initial=dict(left["initial"], **{field: "changed"}))
        with pytest.raises(ValueError, match="Different paired"):
            verify_paired_initials([left], [right])


def test_policy_worker_message_boundary():
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import Pipe

    from roboworld100.applications.policy_eval.policy_worker import serve
    from roboworld100.applications.policy_eval.runner import RemotePolicy

    class EchoPolicy:
        def reset(self, seed):
            self.seed = seed

        def act(self, frame, state, prompt, horizon):
            assert self.seed == 42 and prompt == "wipe"
            return np.repeat(state[None], horizon, axis=0)

    client, server = Pipe()
    with client, server, ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(serve, server, EchoPolicy())
        policy = RemotePolicy(client)
        frame, state = np.zeros(FRAME_SHAPE, np.uint8), np.ones(16, np.float32)
        policy.reset(42)
        np.testing.assert_equal(policy.act(frame, state, "wipe", 25), np.ones((25, 16)))
        client.send(dict(frame=frame, state=state, prompt="wipe", horizon=25, future_actions=state))
        with pytest.raises(ValueError, match="only current observation"):
            future.result(timeout=2)


def test_closed_loop_only_consumes_generated_feedback():
    # Generated pixels and commands depend on one another: replaying GT cannot pass.
    initial = np.zeros(FRAME_SHAPE, np.uint8), np.full(16, 4, np.float32)

    class Policy:
        def reset(self, seed):
            assert seed == 42
            self.observed = []

        def act(self, frame, state, prompt, horizon):
            value = frame[0, 0, 0].item() + state[0].item()
            self.observed.append((frame[0, 0, 0].item(), state[0].item()))
            return np.full((horizon, 16), value, np.float32)

    seeds = []

    def generate(clip, commands, seed):
        assert clip.shape == (33, *FRAME_SHAPE)
        assert np.all(clip == clip[:1]) and commands.shape == (32, 16)
        assert np.all(commands == commands[0])
        seeds.append(seed)
        generated = np.empty_like(clip)
        for k in range(33):
            generated[k] = int(commands[0, 0]) + k
        return generated

    policy = Policy()
    frames, states, actions, audit = rollout(
        initial, policy, SimulatorEnvironment(generate), "wipe", total_steps=26
    )
    assert horizons(300) == [25] * 12
    assert seeds == [42, 43] and policy.observed == [(0, 4), (29, 4)]
    np.testing.assert_equal(frames[0], initial[0])
    np.testing.assert_equal(frames[-1], 34)
    np.testing.assert_equal(actions[-1], 33)
    np.testing.assert_equal(states[1:], actions)
    assert audit[0]["output"] == audit[1]["input"] == observation_hashes(frames[25], states[25])


def labels():
    counts = {"tissue": (7, 10, 8), "dice": (5, 9, 7), "pour": (2, 10, 5), "wipe": (8, 9, 8)}
    return [
        dict(task=t, criterion=t, environment=e, trial_id=i, completed=int(i < n))
        for t, nums in counts.items()
        for e, n in zip(("real", "task_centered", "play"), nums)
        for i in range(10)
    ]


def test_table5_gaps_and_binomial_intervals():
    rows = labels()
    summary = summarize_labels(rows)
    result = summary["equal_task_mean"]
    assert result["real"]["rate"] == pytest.approx(0.55)
    for arm, rate, gap in (("task_centered", 0.95, 40), ("play", 0.70, 15)):
        assert result[arm] == pytest.approx(dict(rate=rate, signed_bias=gap, abs_gap=gap))
    assert summary["tasks"]["pour"]["task_centered"]["abs_gap"] == 80
    assert success_rate_gap(0.2, 0.5) == dict(signed_bias=-30, abs_gap=30)
    for row in rows:
        if row["task"] == "wipe" and row["environment"] == "task_centered":
            row["completed"] = int(row["trial_id"] == 0)
    changed = summarize_labels(rows)["equal_task_mean"]["task_centered"]
    assert changed["abs_gap"] > abs(changed["signed_bias"])
    assert binomial_ci(0, 10) == pytest.approx((0, 0.27753280))
    assert binomial_ci(10, 10, method="clopper-pearson") == pytest.approx((0.69150289, 1))
    assert binomial_ci(5, 10, method="clopper-pearson") == pytest.approx((0.187086, 0.812914))
    with pytest.raises(ValueError, match="binary"):
        summarize_labels([dict(rows[0], completed=0.8)])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize_labels(rows + [rows[0]])


def test_policy_cli(model_tmpdir):
    cmd = [sys.executable, str(ROOT / "scripts/run_closed_loop_policy.py")]

    def call(*args):
        return subprocess.check_output(cmd + list(map(str, args)), text=True)

    assert "--world-model-ckpt" in call("--help")
    out = model_tmpdir / "summary"
    plan = json.loads(
        call(
            "--task",
            "wipe_whiteboard",
            "--policy-ckpt",
            "pi05",
            "--world-model-ckpt",
            "edge",
            "--output-dir",
            out,
            "--dry-run",
        )
    )
    assert plan["total_steps"] == 300 and not out.exists()
    path = model_tmpdir / "labels.json"
    path.write_text(json.dumps(labels()))
    call("--labels", path, "--output-dir", out)
    assert json.loads((out / "success_rates.json").read_text())["equal_task_mean"]["play"][
        "abs_gap"
    ] == pytest.approx(15)


@pytest.mark.parametrize("factory_module", ["lerobot.policies.factory", "lerobot.policies"])
@pytest.mark.parametrize(
    "relative_actions", [None, False, True], ids=["absent", "absolute", "relative"]
)
def test_pi05_policy_compatibility(monkeypatch, factory_module, relative_actions):
    import torch

    from roboworld100.applications.in_model_rl.models import WristPi05
    from roboworld100.applications.policy_eval.policy_worker import Pi05Policy

    config = SimpleNamespace(
        chunk_size=50,
        max_action_dim=32,
        input_features=["observation.images.left_wrist", "observation.images.right_wrist"],
    )
    if relative_actions is not None:
        config.use_relative_actions = relative_actions
    config_loader = Mock()
    config_loader.from_pretrained.return_value = config
    policy_loader = Mock()
    policy_loader.from_pretrained.return_value = torch.nn.Identity()
    processors = Mock(return_value=(object(), object()))

    policies = ModuleType("lerobot.policies")
    policies.__path__ = []
    monkeypatch.setitem(sys.modules, policies.__name__, policies)
    factory = ModuleType("lerobot.policies.factory")
    monkeypatch.setitem(sys.modules, factory.__name__, factory)
    setattr(sys.modules[factory_module], "make_pre_post_processors", processors)
    for name, symbol, value in (
        ("configuration_pi05", "PI05Config", config_loader),
        ("modeling_pi05", "PI05Policy", policy_loader),
    ):
        module = ModuleType("lerobot.policies.pi05." + name)
        setattr(module, symbol, value)
        monkeypatch.setitem(sys.modules, module.__name__, module)

    recipe = SimpleNamespace(
        dsrl=SimpleNamespace(pi05_checkpoint="checkpoint"),
        tianji=SimpleNamespace(paths=SimpleNamespace(tokenizer="tokenizer")),
    )
    for constructor, arg in ((WristPi05, recipe), (Pi05Policy, "checkpoint")):
        if relative_actions:
            with pytest.raises(ValueError, match="(?i)incompatible"):
                constructor(arg, "cpu")
            policy_loader.from_pretrained.assert_not_called()
        else:
            wrapper = constructor(arg, "cpu")
            assert (wrapper.pre, wrapper.post) == processors.return_value
            processors.assert_called_once()
            processors.reset_mock()
