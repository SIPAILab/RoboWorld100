"""Sample the native Cosmos model with a generated-frame history."""

from __future__ import annotations

from typing import Any

import torch

from .._rollout import export_split
from .dataset import PreparedDeviceDataset
from .train import configure


def make_batch(sample: dict[str, Any], model: Any) -> dict[str, Any]:
    # Model normalization expects list-of-samples. Keep uint8 video on CPU;
    # _normalize_video_databatch_inplace moves it to CUDA and scales to [-1, 1].
    return {
        model.input_video_key: [sample["video"]],
        "action": [sample["action"]],
        "raw_action_dim": [sample["raw_action_dim"]],
        "action_processing_record": [sample["action_processing_record"]],
        "mode": [sample["mode"]],
        model.input_caption_key: [sample["ai_caption"]],
        "conditioning_fps": [sample["conditioning_fps"]],
        "image_size": sample["image_size"].unsqueeze(0).cuda(),
        "domain_id": [sample["domain_id"]],
        "sequence_plan": [sample["sequence_plan"]],
    }


def configure_flash_inference():
    """Use the reference inference dispatch for flash-attn 2.8.3."""
    try:
        import flash_attn
    except ImportError:
        return
    if flash_attn.__version__ != "2.8.3":
        return
    # The upstream backend gates imports on the advertised version. Limit
    # compatibility to this inference process and restore the package metadata.
    from unittest.mock import patch

    with patch.object(flash_attn, "__version__", "2.7.4.post1"):
        from cosmos_framework.model.attention import backends
        from cosmos_framework.model.attention.flash2 import checks, functions
    original = checks.flash2_attention_check

    def inference_check(*args, **kwargs):
        if kwargs.get("is_varlen") and not kwargs.get("requires_grad"):
            kwargs = dict(kwargs, is_varlen=False)
        return original(*args, **kwargs)

    checks.flash2_attention_check = functions.flash2_attention_check = inference_check
    backends.BACKEND_CHECK_MAP["flash2"] = inference_check


def run(args, settings, manifest, data):
    import numpy as np
    import torch.distributed.checkpoint as dcp

    configure_flash_inference()
    toml, _ = configure(args, settings, manifest, data)
    from cosmos_framework.checkpoint.dcp import CustomLoadPlanner, ModelWrapper
    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml
    from cosmos_framework.utils import distributed
    from cosmos_framework.utils.context_managers import distributed_init, model_init
    from cosmos_framework.utils.lazy_config import instantiate

    with distributed_init():
        distributed.init()
    cfg = load_experiment_from_toml(
        str(toml),
        extra_overrides=[
            "model.config.parallelism.data_parallel_shard_degree=1",
            "model.config.parallelism.fsdp_master_dtype=bfloat16",
            "model.config.ema.enabled=False",
            "model.config.activation_checkpointing.mode=none",
        ],
    )
    cfg.validate()
    cfg.freeze()
    with model_init():
        model = instantiate(cfg.model)
    model.eval()
    wrapper = ModelWrapper(model)
    state = wrapper.state_dict()
    dcp.load(
        state,
        storage_reader=dcp.FileSystemReader(str(args.checkpoint)),
        planner=CustomLoadPlanner(allow_partial_load=False),
    )
    wrapper.load_state_dict(state)
    del state
    ds = PreparedDeviceDataset(manifest, cfg.model.config.vlm_config.tokenizer, cfg_dropout_rate=0)

    def sampler(index, task):
        @torch.inference_mode()
        def generate(first, actions, seed):
            sample = ds.condition(index, np.repeat(first[None], 33, axis=0), actions)
            outputs = model.generate_samples_from_batch(
                make_batch(sample, model), seed=[seed], num_steps=20, guidance=1.0
            )
            pixels = model.decode(outputs["vision"][0])
            frames = pixels.reshape(3, 33, *first.shape[:2]).permute(1, 2, 3, 0).float()
            if not torch.isfinite(frames).all():
                raise ValueError("nonfinite decoded Cosmos frames")
            return ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()

        return generate

    export_split(args, data, sampler, keep_initial=False)
