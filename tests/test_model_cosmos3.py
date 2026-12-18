import numpy as np
import pytest
import torch

from roboworld100.models._rollout import episode_rollout
from roboworld100.models.cosmos3 import budget, contracts
from roboworld100.models.cosmos3.dataset import read_window
from roboworld100.models.cosmos3.loss_weight import weighted_training_step


def test_table10_and_dense_budget():
    for platform in (
        "finger",
        "gripper",
        "umi_single",
        "ego",
        "aloha",
        "simulation",
        "tianji",
        "astribot",
        "flexiv",
    ):
        epochs = 2 if platform in ("finger", "gripper", "umi_single") else 5
        assert budget.epochs_for_device(platform) == epochs
    tasks = [dict(task_id="a", splits={"training": [{"frames": 41}]})]
    plan = budget.training_plan(tasks, {"platform": "Finger"}, contracts.exposure_plan)
    assert (
        plan["max_iter"],
        plan["checkpoint_iterations"],
        plan["effective_window_exposures"],
    ) == (4, [2, 4], 18)
    for step, base in [(0, 4e-5), (5, 2e-5), (10, 0.0)]:
        assert budget.learning_rates(step, 10) == pytest.approx((base, 5 * base))
    tail = [contracts.epoch_sample(9, 2, rank, 8) for rank in range(8)]
    assert [w for _, w in tail] == [8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_exact_window_padding_and_mask(model_tmpdir):
    v = np.arange(35, dtype=np.uint8)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
    a = np.arange(34 * 16, dtype=np.float32).reshape(34, 16)
    path = model_tmpdir / "episode.npz"
    np.savez(path, video=v, actions=a)
    row = dict(episode_path=str(path), frames=len(v))
    video, actions = read_window(row, 2, 16)
    np.testing.assert_array_equal(video, v[2:])
    np.testing.assert_array_equal(actions, a[2:])
    padded, mask = contracts.pad_actions(actions)
    assert padded.shape == (32, 64) and mask.dtype == bool and mask.sum() == 16
    np.testing.assert_array_equal(padded[:, mask], actions)
    assert not padded[:, ~mask].any()
    with pytest.raises(ValueError):
        read_window(row, 3, 16)


def test_segment_and_standard_autoregression():
    lengths = [35, 1, 33]
    bounds = np.cumsum([0, *lengths])
    segs = [
        dict(
            start=int(a),
            end_exclusive=int(b),
            frames=int(b - a),
            source_indices=list(range(a, b)),
            source_timestamps_ns=list(range(a, b)),
        )
        for a, b in zip(bounds, bounds[1:])
    ]
    row = dict(segments=segs, frames=69, valid_start_indices32=[0, 1, 2, 36], valid_windows32=4)
    assert contracts.valid_starts(row) == [0, 1, 2, 36]
    gt = np.arange(69, dtype=np.uint8)[:, None, None, None] * np.ones((1, 1, 1, 3), np.uint8)
    actions = np.arange(68, dtype=np.float32)[:, None]
    calls = []

    def generate(first, labels, seed):
        calls.append((first.item(0), labels.copy(), seed))
        return np.repeat((first + 1)[None], 33, axis=0)

    pred, chunks = episode_rollout(gt, actions, row, "ego", generate, keep_initial=False)
    assert [x[0] for x in calls] == [0, 1, 35, 36]
    assert [c["seed"] for c in chunks] == [42, 43, 42, 42]
    assert calls[1][1][-1, 0] == 33 and not calls[2][1].any()
    assert pred.shape == gt.shape
    calls.clear()
    episode_rollout(gt, actions, row, "aloha", generate, keep_initial=False)
    assert [x[0] for x in calls] == [0, 1, 2]
    assert [x[2] for x in calls] == [42, 43, 44]
    assert calls[-1][1][-1, 0] == 67


def test_loss_weight_scales_gradient_and_keeps_padding_graph():
    x = torch.tensor(2.0, requires_grad=True)
    wrapped = weighted_training_step(lambda self, batch, iteration: ({}, x.square()))
    for w in (0.0, 2.0):
        x.grad = None
        _, loss = wrapped(None, {"sample_loss_weight": [torch.tensor(w)]}, 0)
        loss.backward()
        assert x.grad.item() == 4 * w
    with pytest.raises(ValueError):
        wrapped(None, {"sample_loss_weight": torch.tensor(-1.0)}, 1)


def test_shared_sampling_matches_native_order_weights_and_resume():
    import random

    from roboworld100.models.dreamdojo.data import ExactEpochSampler
    from roboworld100.models.gigaworld import contracts as giga

    episodes = [{"frames": 35}, {"frames": 39}]
    tasks = [dict(task_id="a", splits={"training": episodes})]
    dense = giga.DenseWindowIndex([35, 39])
    assert contracts.build_index(tasks) == [(0, *dense.lookup(i)[:2]) for i in range(len(dense))]
    assert contracts.exposure_plan(tasks, world=3, epochs=2)["max_iter"] == 8
    for rank in range(3):
        sampler = ExactEpochSampler(10, rank, 3, seed=17, start_step=2)
        for epoch in range(2):
            order = list(range(10))
            random.Random(17 + epoch).shuffle(order)
            expected = []
            for batch in range(2 if epoch == 0 else 0, 4):
                i = batch * 3 + rank
                weight = 1 if batch < 3 else (3 if rank == 0 else 0)
                sample = order[i % 10], weight
                step = 4 * epoch + batch + 1
                assert contracts.epoch_sample(10, step, rank, 3, 17) == sample
                assert giga.epoch_sample(10, step, rank, 3, 17) == sample
                expected.append((*sample, int(weight > 0)))
            assert list(sampler) == expected


def test_custom_cosmos_profile_requires_valid_geometry():
    task = dict(
        platform="tianji",
        action_spec="tianji_bimanual_joint",
        action_dim=16,
        domain_name="tianji",
        fps=10,
        resolution=[128, 256],
    )
    assert contracts.validate_profile(task)["resolution"] == "h128w256"
    for invalid in ([128, 0], [127, 256], "h128w255", "hbadw0"):
        with pytest.raises(ValueError):
            contracts.validate_profile(dict(task, resolution=invalid))
    with pytest.raises(ValueError):
        contracts.exposure_plan(
            [dict(task_id="a", splits={"training": [{"frames": 32}, {"frames": 40}]})]
        )


def test_configure_inference_template_and_custom_epochs(model_tmpdir, monkeypatch):
    import sys
    from types import SimpleNamespace

    from roboworld100.models.cosmos3 import train

    monkeypatch.chdir(model_tmpdir)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("IMAGINAIRE_OUTPUT_ROOT", str(model_tmpdir))
    monkeypatch.setattr(train, "register_config", lambda *args: None)
    args = SimpleNamespace(model="cosmos3_edge", platform="tianji", output_dir=model_tmpdir)
    settings = {"assets": {"repo": str(model_tmpdir)}}
    template = dict(
        task_id="tianji",
        platform="tianji",
        fps=10,
        resolution=[352, 640],
        action_dim=16,
        action_spec="tianji_bimanual_joint",
        domain_name="tianji",
        splits={"training": [{"episode_id": "template", "frames": 33}]},
    )
    payload = {"tasks": [template]}

    def check_plan(epochs):
        _, plan = train.configure(args, settings, model_tmpdir / "conditioning.json", payload)
        assert plan["max_iter"] == plan["epochs"] == epochs

    check_plan(5)
    settings["epochs"] = {"default": 1, "tianji": 3}
    check_plan(3)
    payload["training_epochs"] = 7
    check_plan(7)


def test_prepared_manifest_only_requires_present_splits(model_tmpdir):
    import json

    from roboworld100.models.base import manifest, validate_splits

    rows = []
    for name in ("train", "eval"):
        folder = model_tmpdir / name
        folder.mkdir()
        (folder / "metadata.json").write_text(
            json.dumps(dict(platform="tianji", frames=33, video_shape=[33, 352, 640, 3]))
        )
        rows.append(dict(path=name, split=name, source_episode_id=name))
    (model_tmpdir / "episodes.json").write_text(json.dumps(rows))
    data = manifest(model_tmpdir, "tianji", {"prompts": {model_tmpdir.name: "Move."}})
    validate_splits(data)
    splits = data["tasks"][0]["splits"]
    assert set(splits) == {"training", "evaluation"}
    splits["evaluation"][0]["source_id"] = "train"
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(data)
    splits["evaluation"].clear()
    with pytest.raises(ValueError, match="Empty"):
        validate_splits(data)
