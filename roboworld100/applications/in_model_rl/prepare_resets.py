"""Convert aligned LeRobot/processed-world episodes into portable reset assets."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from roboworld100.applications.in_model_rl.config import TIANJI_ACTION16_SOURCE_COLUMNS
from roboworld100.applications.in_model_rl.exchange import atomic_savez
from roboworld100.applications.in_model_rl.initial_observation import (
    CosmosEpisodeInitialObservationProvider,
)


def prepare(source_dataset, world_data, output, episodes=100, offset=25):
    if episodes < 1 or offset < 0:
        raise ValueError("episodes must be positive and offset nonnegative")
    if output.exists():
        raise FileExistsError("use a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        out = root / "resets"
        out.mkdir()
        provider = CosmosEpisodeInitialObservationProvider(
            world_data,
            root / "cache",
            minimum_frame_index=offset,
            exact_frame_index=offset,
            compatibility_id="portable-resets-v1",
            state_dataset_root=source_dataset,
            image_dataset_root=source_dataset,
            state_column_indices=TIANJI_ACTION16_SOURCE_COLUMNS,
        )
        hashes = {}
        for ep in range(episodes):
            initial = provider.load(ep)
            name = f"episode_{ep:03d}.npz"
            atomic_savez(
                out / name,
                episode_index=np.int64(ep),
                frame_index=np.int64(initial.frame_index),
                frame=initial.frame,
                state=initial.state,
            )
            hashes[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
        manifest = out / "manifest.json"
        manifest.write_text(
            json.dumps(
                dict(schema="reset-images-state-v1", offset=offset, files=hashes),
                sort_keys=True,
                indent=2,
            )
            + "\n"
        )
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        out.rename(output)
    return {"reset_manifest_sha256": digest, "episodes": episodes}
