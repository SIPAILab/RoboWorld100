"""Train the native DreamDojo rectified-flow model with exact tail weights."""

import math
import os
from pathlib import Path

from .config import make_config, platform_spec


def asset_paths(args, settings):
    assets = settings.get("assets", {})
    root = Path(assets.get("root", os.environ.get("DREAMDOJO_ASSETS", "assets"))).resolve()
    embedding = Path(assets.get("embeddings", root / "text_embeddings.pt")).resolve()
    os.environ["IMAGINAIRE_OUTPUT_ROOT"] = str(args.output_dir)
    return root, embedding


def check_coverage(wrapper, reader):
    import torch

    state = wrapper.state_dict()
    metadata = reader.read_metadata().state_dict_metadata
    for key, value in state.items():
        if torch.is_tensor(value) and not key.endswith("._extra_state"):
            if key not in metadata or tuple(value.shape) != tuple(metadata[key].size):
                raise ValueError(f"Missing or incompatible checkpoint tensor {key}")
    return state


def run(args, settings, manifest, data):
    import torch
    from cosmos_oss.init import cleanup_environment, init_environment
    from cosmos_predict2._src.imaginaire.lazy_config import instantiate
    from cosmos_predict2._src.imaginaire.trainer import ImaginaireTrainer
    from cosmos_predict2._src.predict2.checkpointer.dcp import ModelWrapper
    from torch.utils.data import DataLoader

    from .data import DreamDojoWindows, ExactEpochSampler

    root, embeddings = asset_paths(args, settings)
    init_environment()
    try:
        dataset = DreamDojoWindows(manifest, embeddings, args.platform)
        sampler = ExactEpochSampler(
            len(dataset), torch.distributed.get_rank(), torch.distributed.get_world_size()
        )
        steps = math.ceil(len(dataset) / 8)
        cfg = make_config(
            root,
            args.output_dir,
            args.platform,
            steps * platform_spec(args.platform)["epochs"],
            steps,
        )
        cfg.validate()
        cfg.freeze()
        trainer = ImaginaireTrainer(cfg)
        model = instantiate(cfg.model)
        check_coverage(
            ModelWrapper(model),
            torch.distributed.checkpoint.FileSystemReader(
                str(Path(cfg.checkpoint.load_path) / "model")
            ),
        )
        trainer.train(model, DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=2), [])
    finally:
        cleanup_environment()
