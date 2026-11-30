import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from roboworld100.models._rollout import episode_rollout
from roboworld100.models.dreamdojo.config import platform_spec
from roboworld100.models.dreamdojo.data import normalize_pack
from roboworld100.models.dreamdojo.rollout import generate_chunk


@pytest.mark.parametrize(
    "platform,dim,start,fps,size,epochs,updates",
    [
        ("aloha", 14, 169, 30, (544, 640), 5, 57055),
        ("tianji", 16, 169, 10, (352, 640), 5, 20630),
        ("finger", 20, 169, 15, (528, 640), 2, 19860),
        ("gripper", 20, 169, 15, (256, 640), 2, 51846),
        ("astribot", 25, 169, 30, (544, 640), 5, 73980),
        ("flexiv", 16, 169, 30, (256, 640), 5, 67405),
        ("umi_single", 10, 169, 15, (224, 224), 2, 8232),
        ("simulation", 14, 169, 25, (544, 640), 5, 30420),
        ("ego", 57, 220, 15, (528, 640), 5, 30930),
    ],
)
def test_reconciled_specs(platform, dim, start, fps, size, epochs, updates):
    c = platform_spec(platform)
    assert [
        c["action_dim"],
        c["native_action_slice"],
        c["fps"],
        c["resolution"],
        c["epochs"],
        c["updates"],
    ] == [dim, [start, start + dim], fps, list(size), epochs, updates]
    packed = normalize_pack(
        np.ones((32, dim)), dict(q01=[0] * dim, q99=[1] * dim), c["native_action_slice"]
    )
    assert packed.shape == (32, 384) and packed.count_nonzero() == 32 * dim
    assert packed[:, start : start + dim].eq(1).all() and not packed[:, -32:].any()
    assert c["steps_per_epoch"] == ((c["unique_windows_per_epoch"] + 7) // 8)
    assert updates == c["steps_per_epoch"] * epochs


def test_disabled_lam_and_rollout_tail():
    action = torch.zeros(32, 384)
    action[-1, -1] = 1
    with pytest.raises(ValueError, match="zero latent-action"):
        generate_chunk(None, np.zeros((1, 1, 3), np.uint8), action, {}, 42, 15)
    gt = np.full((34, 1, 1, 3), 12, np.uint8)
    gt[1:] = 234
    seen = []

    def generate(first, act, seed):
        seen.append((first[0, 0, 0], act[-1, 0], seed))
        return np.repeat(first[None] + 1, 33, axis=0)

    out, _ = episode_rollout(
        gt, np.arange(33)[:, None], {"frames": 34}, "finger", generate, keep_initial=True
    )
    assert seen == [(12, 31, 42), (13, 32, 43)]
    assert list(out[[0, 1, -1], 0, 0, 0]) == [12, 13, 14]


def test_patch_changes_exactly_two_native_files(model_tmpdir):
    path = Path(__file__).resolve().parents[1] / "third_party/patches/dreamdojo/apply_patch.py"
    loader = importlib.util.spec_from_file_location("patch_dreamdojo", path)
    patch = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(patch)
    model, processor = model_tmpdir / patch.MODEL, model_tmpdir / patch.PROCESSOR
    for file in (model, processor):
        file.parent.mkdir(parents=True)
    model.write_text(
        "from external.lam.model import LAM\nclass Config:\n    use_lora: bool = False\n"
        "class Native:\n    def setup(self, config):\n        self.lam = LAM()\n\n        # 7. training states\n"
        "    def step(self, data_batch):\n        lam_video = rearrange(None)\n\n        # Get the input data\n"
    )
    processor.write_text(
        "def load(cache_dir,s3_uri):\n        cache_dir = get_checkpoint_path(s3_uri)\n        return cache_dir\n"
    )
    patch.apply(model_tmpdir)
    ns = {"torch": torch}
    exec(model.read_text(), ns)
    assert ns["Config"].enable_lam is True
    cfg = ns["Config"]()
    cfg.enable_lam = False
    native = ns["Native"]()
    native.setup(cfg)
    native.step({"action": torch.zeros(1, 32, 384)})
    with pytest.raises(ValueError):
        native.step({"action": torch.ones(1, 32, 384)})
    ns = {"get_checkpoint_path": lambda _: "fallback"}
    exec(processor.read_text(), ns)
    assert ns["load"]("explicit", "uri") == "explicit" and ns["load"](None, "uri") == "fallback"


def test_phase_one_ego_dataset_roundtrip(model_tmpdir):
    import json
    from types import SimpleNamespace

    from roboworld100.data.adapters import get_adapter
    from roboworld100.data.adapters.base import Episode
    from roboworld100.models._rollout import export_split
    from roboworld100.models.base import manifest
    from roboworld100.models.dreamdojo.data import DreamDojoWindows

    root = model_tmpdir / "038"
    adapter = get_adapter("ego")
    ids = []
    for split, length in (("train", 34), ("eval", 4)):
        ep = Episode(
            np.full((length, 1, 1, 3), 20, np.uint8),
            np.ones((length - 1, 57), np.float32),
            np.arange(length) * 1000,
            split,
            np.arange(length),
        )
        adapter.export(ep, root / split, split)
        ids.append(dict(path=split, split=split, source_episode_id=split, segment_id=0))
    (root / "episodes.json").write_text(json.dumps(ids))
    (root / "normalization_stats.json").write_text(json.dumps(dict(q01=[0] * 57, q99=[1] * 57)))
    payload = manifest(root, "ego", {})
    file = model_tmpdir / "manifest.json"
    file.write_text(json.dumps(payload))
    task = payload["tasks"][0]
    emb = {"038": dict(prompt=task["prompt"], embedding=torch.ones(1), mask=torch.ones(1))}
    ds = DreamDojoWindows(file, emb, "ego")
    assert len(ds) == 2
    sample = ds[(1, 0.5, 1)]
    assert sample["video"].shape == (3, 33, 528, 640)
    assert sample["sample_weight"].item() == 0.5 and sample["action"][:, 220:277].eq(1).all()
    args = SimpleNamespace(
        platform="ego",
        model="dreamdojo_2b",
        split="evaluation",
        output_dir=model_tmpdir / "pairs",
        checkpoint="example",
    )
    export_split(
        args,
        payload,
        lambda i, t: lambda f, a, s: np.repeat(f[None] + 1, 33, axis=0),
        keep_initial=True,
    )
    pair = json.loads((args.output_dir / "pairs.evaluation.json").read_text())["pairs"][0]
    with np.load(pair["raw_npz"], allow_pickle=False) as raw:
        assert raw["gt"].dtype == raw["pred"].dtype == np.uint8
        np.testing.assert_array_equal(raw["gt"][0], raw["pred"][0])
        np.testing.assert_array_equal(raw["segment_bounds"], [[0, 4]])
        np.testing.assert_array_equal(raw["source_frame_indices"], np.arange(4))
