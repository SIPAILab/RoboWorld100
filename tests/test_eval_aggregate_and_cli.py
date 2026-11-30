import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from roboworld100.eval.aggregate import summarize
from roboworld100.eval.paired_io import model_name

ROOT = Path(__file__).resolve().parents[1]


def test_four_model_shared_alignment_weights_and_ego_exclusion():
    models = list(map(model_name, ["Cosmos Nano", "Cosmos Edge", "GigaWorld", "DreamDojo-2B"]))
    rows = []
    for i, m in enumerate(models):
        for task, platform, cat, value in [
            ("a", "aloha", "c", 0),
            ("b", "aloha", "c", 0),
            ("f", "finger", "d", 6),
            ("e", "ego", "c", 30),
        ]:
            if platform == "ego" and i == 2:
                continue
            metric = dict(
                progress_similarity_score=value + i, position_mm=999 if platform == "ego" else value
            )
            if platform == "ego":
                metric["camera_position_mm"] = 8
            rows.append(
                dict(
                    model=m,
                    task_id=task,
                    category=cat,
                    platform=platform,
                    split="evaluation",
                    episode_id=task,
                    source_id=task,
                    frames=3,
                    fps=15,
                    gt_frames_sha256=task,
                    metrics=metric,
                )
            )
    out = summarize(rows, models=models, resamples=32)["evaluation"]
    assert len(out["shared_tasks"]) == 3
    assert out["shared_non_ego"][models[0]]["progress_similarity_score"] == 3
    assert out["overall"][models[0]]["progress_similarity_score"] == 8
    assert out["overall"][models[0]]["position_mm"] == 3
    assert out["ego"][models[0]] == {"camera_position_mm": 8}
    assert out["platform"][models[0]]["aloha"]["progress_similarity_score"] == 0
    for comparison in out["paired_progress"]:
        expected = models.index(comparison["first"]) - models.index(comparison["second"])
        np.testing.assert_allclose(comparison["ci95"], [expected, expected])
    rows[0]["gt_frames_sha256"] = "changed"
    with pytest.raises(ValueError, match="Unpaired"):
        summarize(rows)


@pytest.mark.parametrize(
    "script,flags",
    [
        ("evaluate.py", ["--suite", "video"]),
        ("run_long_horizon.py", ["--models", "nano", "edge"]),
        ("train_idm.py", ["--platform", "finger", "--backend", "groot"]),
    ],
)
def test_cli_help_and_dry_run(script, flags):
    cmd = [sys.executable, str(ROOT / "scripts" / script)]
    assert "--dry-run" in subprocess.check_output([*cmd, "--help"], text=True)
    assert json.loads(subprocess.check_output([*cmd, *flags, "--dry-run"], text=True))


def test_real_pixel_cli_and_long_horizon_reaggregation(model_tmpdir):
    root = model_tmpdir
    gt = np.zeros((7, 8, 8, 3), np.uint8)
    pred = gt + np.arange(1, 8, dtype=np.uint8)[:, None, None, None]
    np.savez(root / "raw.npz", gt=gt, pred=pred, fps=30)
    row = dict(
        model="nano",
        platform="aloha",
        task_id="034",
        source_id="src",
        episode_id="e",
        split="long_rollout",
        prompt="Pour.",
        frames=7,
        fps=30,
        raw_npz="raw.npz",
    )
    (root / "pairs.long_rollout.json").write_text(json.dumps({"pairs": [row]}))
    config = root / "options.yaml"
    config.write_text(
        "video: {frame_fid: false, fvd: false}\nlong_horizon: {bootstrap_resamples: 12}\n"
    )
    output = root / "scores"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/evaluate.py"),
            "--suite",
            "video",
            "--input-dir",
            str(root),
            "--output-dir",
            str(output),
            "--config",
            str(config),
        ],
        check=True,
    )
    saved = json.loads((output / "evaluation.json").read_text())
    assert saved["episodes"][0]["metrics"]["mae"] == pytest.approx(4 / 255)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/run_long_horizon.py"),
            "--input-dir",
            str(output),
            "--output-dir",
            str(output),
            "--bootstrap-resamples",
            "12",
        ],
        check=True,
    )
    result = json.loads((output / "long_horizon.json").read_text())
    assert result["tables"]["table16"] == saved["tables"]["long_rollout"]["table16"]


def test_importing_runtime_entrypoints_keeps_pure_cpu_dependencies_light():
    code = """import sys
from roboworld100.eval import runner
from roboworld100.eval.idm.groot import train as sequence
from roboworld100.eval.idm.siglip2 import train as regression
assert not set(('torch','torchvision','torchmetrics','transformers','skimage','scipy','cv2')) & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_legacy_prepared_binding_rejects_wrong_capture(model_tmpdir):
    from roboworld100.eval.paired_io import load_manifest

    row = dict(episode_id="a", source_id="src", frames=20, stored_shape=[256, 630, 3])
    task = dict(
        task_id="x",
        fps=15,
        resolution=[256, 640],
        prompt="Lift.",
        platform="Gripper",
        splits={"evaluation": [row]},
    )
    (model_tmpdir / "adapter_manifest.json").write_text(json.dumps({"tasks": [task]}))
    pair = dict(
        task_id="x",
        episode_id="a",
        source_id="src",
        frames=20,
        fps=15,
        split="evaluation",
        category="Tool use",
        raw_npz="pair.npz",
    )
    path = model_tmpdir / "pairs.evaluation.worker0.json"
    path.write_text(json.dumps(dict(worker=0, pairs=[pair])))
    r = load_manifest(model_tmpdir)[0]
    assert r["model"] == "gigaworld_1" and r["stored_shape"] == [256, 630, 3]
    path.write_text(json.dumps(dict(worker=0, pairs=[dict(pair, source_id="changed")])))
    with pytest.raises(ValueError, match="source_id mismatch"):
        load_manifest(model_tmpdir)


def test_independent_gripper_filters_only_idm_and_dispatches_all_suites(model_tmpdir, monkeypatch):
    from roboworld100.eval import runner
    from roboworld100.eval.idm.contracts import selection_sources
    from roboworld100.eval.paired_io import frame_hash

    rows = []
    for i, source in enumerate([next(iter(selection_sources())), "heldout"]):
        gt = np.zeros((3, 8, 8, 3), np.uint8)
        path = model_tmpdir / f"pair{i}.npz"
        np.savez(path, gt=gt, pred=gt + i, fps=15)
        rows.append(
            dict(
                source_id=source,
                episode_id=str(i),
                model="nano",
                platform="gripper",
                split="evaluation",
                frames=3,
                fps=15,
                task_id="t",
                category="Tool use",
                prompt="Lift.",
                raw_npz=path.name,
            )
        )
    (model_tmpdir / "pairs.json").write_text(json.dumps({"pairs": rows}))
    settings = runner.configuration()
    settings["video"].update(frame_fid=False, fvd=False)
    settings["idm"].update(independent_gripper=True, platforms={"gripper": {}})
    settings["robometer"]["checkpoint"] = "frozen"
    monkeypatch.setattr(runner, "configuration", lambda path: settings)
    monkeypatch.setattr(runner, "load_idm", lambda *args: object())
    monkeypatch.setattr(
        runner,
        "Robometer",
        lambda path: lambda rgb, prompt, identity: (float(rgb[-1, 0, 0, 0] / 255), 0.5),
    )
    monkeypatch.setattr(runner, "evaluate_idm", lambda *args: ({"position_mm": 12.0}, {}))
    result = runner.evaluate(model_tmpdir, model_tmpdir / "output")
    first, last = result["episodes"]
    assert "idm_exclusion" in first and "position_mm" not in first["metrics"]
    assert "idm_exclusion" not in last and "progress_similarity_score" in first["metrics"]
    assert first["gt_frames_sha256"] == frame_hash(gt)
    scores = result["tables"]["evaluation"]["overall"]["cosmos3_nano"]
    assert scores["position_mm"] == 12 and scores["mae"] == pytest.approx(0.5 / 255)


def test_split_ego_exports_count_once_per_source_and_pair_before_bootstrap():
    rows = []
    for model in ("a", "b"):
        for eid, src, frames, pos, windows, progress, mse in [
            ("first", "one", 11, 10, 1, 0, 0.5),
            ("second", "one", 31, 30, 3, 100, 0.25),
            ("whole", "two", 101, 5, 10, 25, 0.125),
        ]:
            rows.append(
                dict(
                    model=model,
                    platform="ego",
                    task_id="test",
                    split="evaluation",
                    source_id=src,
                    episode_id=eid,
                    frames=frames,
                    fps=10,
                    category="Tool use",
                    gt_frames_sha256=eid,
                    duration_seconds=(frames - 1) / 10,
                    idm_windows={"starts": list(range(windows))},
                    metrics=dict(
                        camera_position_mm=pos,
                        progress_similarity_score=progress,
                        mse=mse,
                        psnr=-10 * np.log10(mse),
                    ),
                )
            )
    result = summarize(rows, models=["a", "b"], resamples=20)["evaluation"]
    assert result["overall"]["a"]["progress_similarity_score"] == 50
    assert result["ego"]["a"]["camera_position_mm"] == 15
    assert result["overall"]["a"]["psnr"] == pytest.approx(
        (-10 * np.log10((11 * 0.5 + 31 * 0.25) / 42) - 10 * np.log10(0.125)) / 2
    )
    assert result["paired_progress"][0]["trajectories"] == 2
