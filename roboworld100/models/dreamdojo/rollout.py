"""Generate from the final EMA weights with one observed frame per segment."""

import json
from pathlib import Path

import numpy as np
import torch

from .._rollout import export_split
from .config import make_config, platform_spec
from .data import canvas, normalize_pack
from .train import asset_paths, check_coverage


@torch.no_grad()
def generate_chunk(model, first_frame, action, embedding, seed, fps):
    height, width = first_frame.shape[:2]
    if action.shape != (32, 384):
        raise ValueError("Invalid chunk input")
    if torch.count_nonzero(action[..., 352:]):
        raise ValueError("Disabled LAM requires zero latent-action slots")
    canvas = np.zeros((33, height, width, 3), np.uint8)
    canvas[0] = first_frame
    data = dict(
        video=torch.from_numpy(canvas).permute(3, 0, 1, 2).unsqueeze(0).cuda(),
        action=action.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16),
        fps=torch.tensor([float(fps)], device="cuda"),
        padding_mask=torch.zeros(1, 1, height, width, device="cuda", dtype=torch.bfloat16),
        t5_text_embeddings=embedding["embedding"].unsqueeze(0).cuda(),
        t5_text_mask=embedding["mask"].unsqueeze(0).cuda(),
        num_conditional_frames=1,
    )
    latent = model.generate_samples_from_batch(
        data, n_sample=1, guidance=0.0, seed=seed, is_negative_prompt=False, num_steps=20
    )
    decoded = model.decode(latent)
    if not torch.isfinite(decoded).all():
        raise FloatingPointError("Nonfinite native generation")
    video = (
        ((decoded[0].clamp(-1, 1) + 1) * 127.5).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    )
    if video.shape != (33, height, width, 3):
        raise ValueError(f"Incorrect native output {video.shape}")
    return video


def run(args, settings, manifest, data):
    from cosmos_oss.init import cleanup_environment, init_environment
    from cosmos_predict2._src.imaginaire.lazy_config import instantiate
    from cosmos_predict2._src.predict2.checkpointer.dcp import (
        DefaultLoadPlanner,
        ModelWrapper,
        dcp_load_state_dict,
    )

    assets, cache = asset_paths(args, settings)
    init_environment()
    try:
        cfg = make_config(assets, args.output_dir, args.platform, 1, 1)
        cfg.model.config.fsdp_shard_size = 1
        cfg.model.config.ema.enabled = False
        model = instantiate(cfg.model)
        model.on_train_start()
        model.eval()
        wrapper = ModelWrapper(model, load_ema_to_reg=True)
        reader = torch.distributed.checkpoint.FileSystemReader(str(args.checkpoint / "model"))
        state = check_coverage(wrapper, reader)
        dcp_load_state_dict(state, reader, DefaultLoadPlanner(allow_partial_load=True))
        wrapper.load_state_dict(state)
        del state
        embeddings = torch.load(cache, map_location="cpu", weights_only=True)
        spec = platform_spec(args.platform)

        def sampler(_, task):
            stats = json.loads(Path(task["stats_path"]).read_text())
            emb = embeddings[task["task_id"]]
            if emb["prompt"] != task["prompt"]:
                raise ValueError("Held-out prompt differs from cached embedding")

            def generate(first, actions, seed):
                packed = normalize_pack(actions, stats, spec["native_action_slice"])
                return generate_chunk(model, first, packed, emb, seed, spec["fps"])

            return generate

        export_split(args, data, sampler, keep_initial=True, canvas=canvas)
    finally:
        cleanup_environment()
