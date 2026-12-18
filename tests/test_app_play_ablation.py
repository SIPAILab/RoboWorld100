import copy
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from roboworld100.applications.play_ablation.budget import (
    dense_windows,
    epoch_batches,
    verify_exposure,
)
from roboworld100.applications.play_ablation.evaluate import paired_bootstrap
from roboworld100.applications.play_ablation.protocol import (
    ARMS,
    Protocol,
    matched_crops,
    materialize,
)

SCRIPT = "run_play_ablation.py"
ROOT = Path(__file__).resolve().parents[1]


def cli(*args, check=True):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        check=check,
    )


def fixture_splits(p):
    return {
        arm: {
            split: [
                dict(source_id=f"{prefix}/{i}", episode_id=str(i), frames=40 + (i * (j + 1) % 13))
                for i in range(count)
            ]
            for split, prefix, count, j in (
                ("training", arm, p.train_episodes, index),
                ("evaluation", "eval", p.eval_episodes, 0),
                ("long_rollout", "long", p.long_rollout_episodes, 0),
            )
        }
        for index, arm in enumerate(ARMS)
    }


def test_length_matching_and_exact_exposure():
    protocol = Protocol()
    arms = fixture_splits(protocol)
    crops = matched_crops("pour_balls", arms)
    lengths = [[r["frames"] for r in crops[a]] for a in ARMS]
    assert lengths[0] == lengths[1]
    ranks = [sorted(r["frames"] for r in arms[a]["training"]) for a in ARMS]
    assert 0 <= sum(map(min, zip(*ranks))) - sum(lengths[0]) < 8
    for a in ARMS:
        for r in crops[a]:
            assert 0 <= r["crop_start"] <= r["source_frames"] - r["frames"]
        windows = dense_windows(crops[a])
        assert len(windows) == sum(lengths[0]) - 100 * 32
        batches = list(epoch_batches(windows))
        assert all(len(b) == 8 for b in batches)
        assert Counter(w for b in batches for w in b) == dict.fromkeys(windows, 5)
        assert verify_exposure(windows, batches)["padded_slots"] == 0
        with pytest.raises(ValueError):
            verify_exposure(windows, batches[:-1])
        corrupted = copy.deepcopy(batches)
        corrupted[0][0] = corrupted[0][1]
        with pytest.raises(ValueError):
            verify_exposure(windows, corrupted)
        arms[a]["training"].reverse()
    assert matched_crops("pour_balls", arms) == crops


def test_split_and_window_guards():
    arms = fixture_splits(Protocol())
    arms["play"]["evaluation"][0]["source_id"] = "wrong"
    with pytest.raises(ValueError, match="shared"):
        matched_crops("pour_balls", arms)
    with pytest.raises(ValueError, match="complete"):
        list(epoch_batches([("a", 0)] * 9))


def test_trainable_crops_and_pooled_training_stats(model_tmpdir):
    p = Protocol(train_episodes=2, eval_episodes=1, long_rollout_episodes=1)
    arms = fixture_splits(p)
    inputs = {}
    for i, a in enumerate(ARMS):
        for j, r in enumerate(arms[a]["training"]):
            n = r["frames"] + 8 * i
            file = model_tmpdir / f"{a}{j}.npz"
            np.savez(
                file,
                video=np.arange(n, dtype=np.uint8)[:, None, None, None],
                actions=np.tile(np.arange(n - 1, dtype=np.float32)[:, None] + 100 * i, (1, 16)),
                timestamps_ns=np.arange(n),
            )
            r.update(episode_path=str(file), frames=n)
        inputs[a] = dict(splits=arms[a])
    output = model_tmpdir / "prepared"
    materialize("pour_balls", inputs, output, p)
    pooled = []
    for a in ARMS:
        folder = output / a
        m = json.loads((folder / "manifest.json").read_text())["tasks"][0]
        assert (folder / m["stats_path"]).resolve() == output / "shared_action_stats.json"
        assert m["splits"]["evaluation"] == arms[ARMS[0]]["evaluation"]
        for r in m["splits"]["training"]:
            with np.load(folder / r["episode_path"]) as crop:
                assert len(crop["actions"]) == r["frames"] - 1
                assert crop["video"][0].item() == r["crop_start"]
                pooled.extend(crop["actions"])
    stats = json.loads((output / "shared_action_stats.json").read_text())
    assert stats["count"] == len(pooled)
    np.testing.assert_allclose(stats["q99"], np.quantile(pooled, 0.99, axis=0))


def test_paired_bootstrap_by_episode_and_fixed_task():
    from roboworld100.applications.play_ablation.evaluate import PAIR_FIELDS

    rows = [
        dict(
            dict.fromkeys(PAIR_FIELDS, "same"),
            task=t,
            arm=a,
            source_id=str(i),
            split="evaluation",
            progress_similarity=i * 20 + (d if a == "play" else 0),
        )
        for t, n, d in (("wipe_whiteboard", 2, -3), ("pour_balls", 5, 7))
        for i in range(n)
        for a in ARMS
    ]
    with pytest.raises(ValueError, match="Empty"):
        paired_bootstrap(iter(()))
    result = paired_bootstrap(rows[::-1])["evaluation"]
    assert result["wipe_whiteboard"]["ci95"] == [-3, -3]
    assert result["equal_task_mean"] == dict(play_minus_task_centered=2, ci95=[2, 2])
    rows[0]["actions_sha256"] = "different"
    with pytest.raises(ValueError, match="differ"):
        paired_bootstrap(rows)
    with pytest.raises(ValueError, match="Incomplete"):
        paired_bootstrap(rows[1:])
    with pytest.raises(ValueError, match="Distributional"):
        paired_bootstrap(rows, metric="fvd")


def test_play_cli(model_tmpdir):
    help_text = cli("--help").stdout
    assert all(x in help_text for x in ("--config", "--output-dir", "--data-root", "--dry-run"))
    out = model_tmpdir / "unused"
    p = json.loads(cli("--dry-run", "--output-dir", out).stdout)["protocol"]
    assert p == vars(Protocol())
    assert not out.exists()


def test_custom_cohorts_keep_matching_and_training_isolation():
    from roboworld100.applications.play_ablation.evaluate import verify_cohort

    arms = fixture_splits(Protocol(train_episodes=3, eval_episodes=2, long_rollout_episodes=1))
    crops = matched_crops("custom", arms)
    assert [len(crops[a]) for a in ARMS] == [3, 3]
    scores = [
        dict(row, task="custom", split=split, arm=arm, seed=42, num_steps=20, guidance=1.0)
        for arm in ARMS
        for split in ("evaluation", "long_rollout")
        for row in arms[arm][split]
    ]
    verify_cohort(scores, ["custom"])
    with pytest.raises(ValueError):
        verify_cohort(scores[:-1], ["custom"])
    with pytest.raises(ValueError):
        verify_cohort(scores + scores[:1], ["custom"])
    for invalid in ([], [arms["play"]["evaluation"][0]] * 2):
        altered = copy.deepcopy(arms)
        altered["play"]["evaluation"] = invalid
        with pytest.raises(ValueError):
            matched_crops("custom", altered)
    arms["play"]["training"][0]["source_id"] = "eval/0"
    with pytest.raises(ValueError, match="overlap"):
        matched_crops("custom", arms)
    arms["play"]["training"].pop(0)
    with pytest.raises(ValueError, match="equal"):
        matched_crops("custom", arms)
