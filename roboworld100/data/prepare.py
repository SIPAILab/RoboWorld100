"""Prepare one task at a time, assigning source identities before decoding frames."""

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from .adapters import get_adapter
from .adapters.lerobot import normalize_release_split
from .calibration import fit_normalization
from .splits import DEFAULT_COUNTS, assert_disjoint_splits, assign_splits


def cli_paths(args, config):
    def resolve(arg, key):
        value = arg or config.get(key)
        if not value:
            raise ValueError(f"supply --{key.replace('_', '-')} or set it in the YAML config")
        expanded = os.path.expandvars(str(value))
        if "${" in expanded:
            raise ValueError(f"unset environment variable in {key}")
        return Path(expanded).expanduser()

    return resolve(args.input_dir, "input_dir"), resolve(args.output_dir, "output_dir")


def load_config(path, platform):
    config = yaml.safe_load(path.read_text()) if path else {}
    if not isinstance(config, dict):
        raise ValueError("config must be a YAML mapping")
    key = platform or config.get("platform")
    if not key:
        raise ValueError("supply --platform or a platform config")
    adapter = get_adapter(key)
    if "platform" in config and get_adapter(config["platform"]) != adapter:
        raise ValueError("CLI and YAML platforms disagree")
    if (
        config.get("action_dim", adapter.action_dim) != adapter.action_dim
        or config.get("rate_hz", adapter.fps) != adapter.fps
    ):
        raise ValueError("config disagrees with the platform contract")
    return adapter, config


def plan_sources(adapter, root, counts, seed):
    if not root.is_dir():
        raise FileNotFoundError(root)
    sources = []
    pools = {}
    for split, aliases in (
        ("train", ("train", "training")),
        ("eval", ("eval", "evaluation")),
        ("long_rollout", ("long_rollout",)),
    ):
        folders = [root / name for name in aliases if (root / name).is_dir()]
        if len(folders) > 1:
            raise ValueError(f"ambiguous native {split} directories")
        if folders:
            batch = adapter.discover(folders[0])
            pools[split] = [src.episode_id for src in batch]
            sources.extend(batch)
    release_splits = []
    if pools:
        pools = {key: pools.get(key, []) for key in DEFAULT_COUNTS}
        assert_disjoint_splits(pools)
    else:
        sources = adapter.discover(root)
        release_splits = [
            normalize_release_split(src.record["split"])
            for src in sources
            if "split" in src.record
        ]
        if release_splits:
            if len(release_splits) != len(sources):
                raise ValueError("inconsistent split metadata across LeRobot episodes")
            pools = {key: [] for key in DEFAULT_COUNTS}
            for src, split in zip(sources, release_splits, strict=True):
                pools[split].append(src.episode_id)
            assert_disjoint_splits(pools)
        elif (
            adapter.platform == "simulation"
            and counts == DEFAULT_COUNTS
            and sources
            and all(src.path.suffix == ".hdf5" for src in sources)
        ):
            ids = [src.episode_id for src in sources if src.record["length"] >= 33]
            boundary = max(100, len(ids) - 50)
            pools = dict(train=ids[:boundary], eval=ids[boundary:-10], long_rollout=ids[-10:])
        # The benchmark's 170-episode LeRobot task has fixed eligibility pools.
        elif (
            len(sources) == 170
            and adapter.platform in {"aloha", "tianji", "astribot", "flexiv"}
            and [src.record.get("episode_index") for src in sources] == list(range(170))
        ):
            ids = [src.episode_id for src in sources]
            pools = dict(train=ids[:120], eval=ids[120:160], long_rollout=ids[160:])
            if adapter.platform == "flexiv":
                pools = adapter.eligible_pools(sources, pools)
            exclusions = root / "meta" / "training_exclusions.json"
            if exclusions.is_file():
                banned = json.loads(exclusions.read_text())["excluded_training_episode_indices"]
                pools["train"] = [k for k in pools["train"] if k not in {ids[i] for i in banned}]
    by_id = defaultdict(list)
    for source in sources:
        by_id[source.episode_id].append(source)
    for group in by_id.values():
        if len(group) <= 1 or adapter.platform == "umi_single":
            continue
        seg_ids = [src.record.get("segment_id") for src in group]
        if any(seg is None for seg in seg_ids) or len(set(seg_ids)) != len(seg_ids):
            raise ValueError("ambiguous duplicate source episode identity")
    if release_splits:
        if set(counts) != set(DEFAULT_COUNTS) or any(
            type(n) is not int or n < 0 for n in counts.values()
        ):
            raise ValueError("expected nonnegative counts for train, eval, long_rollout")
        if all(len(set(pools[split])) == counts[split] for split in DEFAULT_COUNTS):
            ordered = {split: list(dict.fromkeys(pools[split])) for split in DEFAULT_COUNTS}
            return [
                (src, split)
                for split in DEFAULT_COUNTS
                for k in ordered[split]
                for src in by_id[k]
            ]
    assignment = assign_splits(by_id, counts=counts, seed=seed, pools=pools or None)
    return [(src, split) for k, split in assignment.items() for src in by_id[k]]


def prepare(adapter, planned, output, config):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"output must be new or empty: {output}")
    config = dict(config)
    if adapter.platform == "umi_single" and "gripper_range" not in config:
        config["gripper_range"] = adapter.gripper_range(planned)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        training = []
        manifest = []
        for i, (src, split) in enumerate(planned):
            for ep in adapter.convert(src, config):
                ep.metadata["native_source_id"] = src.episode_id
                if config.get("dataset_id"):
                    ep.source_episode_id = f"{config['dataset_id']}/{src.episode_id}"
                directory = stage / split / f"episode_{i:06d}_{ep.segment_id:03d}"
                if adapter.platform == "umi_single":
                    ep.metadata["gripper_range"] = config["gripper_range"]
                adapter.export(ep, directory, split)
                manifest.append(
                    dict(
                        path=directory.relative_to(stage).as_posix(),
                        split=split,
                        source_episode_id=ep.source_episode_id,
                        segment_id=ep.segment_id,
                    )
                )
                if split == "train":
                    training.append((split, ep.actions))
        if training:
            fit_normalization(training).save(stage / "normalization_stats.json")
        (stage / "episodes.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.replace(output)
    return len(manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the contract and, with --input-dir, validate source split assignments without writing",
    )
    args = parser.parse_args(argv)
    adapter, config = load_config(args.config, args.platform)
    counts = config.get("split_counts", DEFAULT_COUNTS)
    seed = config.get("seed", 20260920)
    if args.dry_run:
        report = dict(
            platform=adapter.platform,
            views=adapter.views,
            action_dim=adapter.action_dim,
            fps=adapter.fps,
            split_counts=counts,
        )
        if args.input_dir:
            planned = plan_sources(adapter, args.input_dir, counts, seed)
            report["sources"] = {
                split: sorted({s.episode_id for s, key in planned if key == split})
                for split in DEFAULT_COUNTS
            }
        print(json.dumps(report))
        return
    root, output = cli_paths(args, config)
    config.setdefault("dataset_id", f"{adapter.platform}/{root.resolve().name}")
    planned = plan_sources(adapter, root, counts, seed)
    print(f"Exported {prepare(adapter, planned, output, config)} episodes to {output}")
