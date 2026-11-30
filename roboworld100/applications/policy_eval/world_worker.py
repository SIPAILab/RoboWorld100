"""Load the released Cosmos Edge inference recipe in a single distributed rank."""

import os
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from roboworld100.models.base import ROOT, write_json

from .environment import SimulatorEnvironment


def load_world(checkpoint, stats, prompt, assets, work):
    from roboworld100.models.cosmos3.rollout import generate_clip, load_inference

    checkout_root = Path(
        os.environ.get("ROBOWORLD100_THIRD_PARTY_ROOT", ROOT.parent / "roboworld100-upstreams")
    )
    repo = Path(
        assets.get("repo", os.environ.get("COSMOS_REPO", checkout_root / "cosmos-framework"))
    ).resolve()
    sys.path.insert(0, str(repo))
    assets = dict(assets, repo=str(repo))
    args = SimpleNamespace(
        model="cosmos3_edge", platform="tianji", checkpoint=checkpoint, output_dir=work
    )
    # The native inference dataset requires an index to construct its transform.
    # This metadata-only template has no episode path and cannot load a trajectory.
    task = dict(
        task_id="tianji",
        platform="tianji",
        prompt=prompt,
        fps=10,
        resolution=[352, 640],
        domain_name="tianji",
        action_dim=16,
        action_spec="tianji_bimanual_joint",
        stats_path=stats,
        splits={"training": [dict(episode_id="template", frames=33)]},
    )
    manifest = work / "conditioning.json"
    payload = dict(tasks=[task])
    write_json(manifest, payload)
    model, dataset = load_inference(args, {"assets": assets}, manifest, payload)
    return SimulatorEnvironment(partial(generate_clip, model, dataset, 0))
