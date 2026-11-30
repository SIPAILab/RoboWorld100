"""Exact official scene initialization; optional overlay is this run's verified resume."""

import os
from pathlib import Path

from .cache import sha

REPO = Path(
    os.environ.get(
        "GIGA_REPO", Path(__file__).resolve().parents[4] / "roboworld100-upstreams/giga-world-1"
    )
).resolve()
MODEL = Path(
    os.environ.get("GIGA_MODEL", "assets/Giga-World-1-nano-stage1_final-diffusers")
).resolve()
SCENE = Path(
    os.environ.get("GIGA_SCENE", MODEL.parent / "Giga-World-1-nano-stage1_scene_lora")
).resolve()


def configuration():
    from infer import infer_giga_world as ref

    args = ref.OmegaConf.merge(
        ref.OmegaConf.structured(ref.Args),
        ref.OmegaConf.load(REPO / "scripts/training/configs/stage_1_post_functrl_wan21.yaml"),
    )
    args.model_config.pretrained_model_name_or_path = str(MODEL)
    args.model_config.load_checkpoints_custom = True
    args.model_config.load_model_path = str(SCENE)
    return args


def make_model(dtype, overlay=None):
    import torch
    from infer import infer_giga_world as ref
    from safetensors.torch import load_file

    args = configuration()
    keys = [
        "has_multi_term_memory_patch",
        "zero_history_timestep",
        "restrict_self_attn",
        "guidance_cross_attn",
        "is_train_restrict_lora",
        "restrict_lora",
        "restrict_lora_rank",
        "is_amplify_history",
        "history_scale_mode",
    ]
    extra = {key: args.training_config[key] for key in keys}
    extra["model_type"] = args.model_config.model_type
    model = ref.GigaworldTransformer3DModelFunCtrl.from_pretrained(
        str(MODEL), subfolder="transformer", transformer_additional_kwargs=extra
    )
    model = ref.replace_rmsnorm_with_fp32(model)
    model = ref.replace_all_norms_with_flash_norms(model)
    ref.replace_rope_with_flash_rope()
    model.requires_grad_(False)
    model.add_adapter(ref.build_lora_config(args, model))
    # Avoid loader/version heuristics: load the exact released tensors by name.
    sd = load_file(str(SCENE / "pytorch_lora_weights.safetensors"))
    sd = ref.convert_unet_state_dict_to_peft(
        {k.removeprefix("transformer."): v for k, v in sd.items() if k.startswith("transformer.")}
    )
    sd = {
        k.replace(".lora_A.", ".lora_A.default.").replace(".lora_B.", ".lora_B.default."): v
        for k, v in sd.items()
    }
    partial = torch.load(SCENE / "transformer_partial.pth", map_location="cpu", weights_only=True)
    assert len(sd) == 734 and len(partial) == 6
    initial = dict(sd, **partial)
    result = model.load_state_dict(initial, strict=False)
    assert not result.unexpected_keys
    actual = model.state_dict()
    for key, value in initial.items():
        assert torch.equal(actual[key].cpu(), value.to(actual[key].dtype)), key
    audit = {
        "lora_tensors_verified": len(sd),
        "partial_tensors_verified": len(partial),
        "scene_lora_sha256": sha(SCENE / "pytorch_lora_weights.safetensors"),
        "scene_partial_sha256": sha(SCENE / "transformer_partial.pth"),
    }
    if overlay is not None:
        ck = torch.load(overlay, map_location="cpu", weights_only=True)
        assert set(ck["state"]) == set(ck["trainable_names"])
        result = model.load_state_dict(ck["state"], strict=False)
        assert not result.unexpected_keys
        for key, value in ck["state"].items():
            assert torch.equal(model.state_dict()[key].cpu(), value), key
        audit.update(overlay_sha256=sha(overlay), overlay_tensors=len(ck["state"]), step=ck["step"])
    for name, param in model.named_parameters():
        param.data = param.data.to(
            torch.float32 if any(k in name for k in model._keep_in_fp32_modules) else dtype
        )
    model.requires_grad_(False)
    model.cuda().eval()
    model.disable_kv_cache()
    return model, audit


def make_pipe(model):
    import torch
    from infer import infer_giga_world as ref

    tokenizer = ref.AutoTokenizer.from_pretrained(
        str(MODEL), subfolder="tokenizer", local_files_only=True
    )
    text = (
        ref.UMT5EncoderModel.from_pretrained(
            str(MODEL), subfolder="text_encoder", dtype=torch.bfloat16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    vae = (
        ref.AutoencoderKLWan.from_pretrained(
            str(MODEL), subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    vae.enable_tiling()
    pipe = ref.GigaworldFunCtrlPipeline(
        tokenizer=tokenizer,
        text_encoder=text,
        vae=vae,
        transformer=model,
        scheduler=ref.UniPCMultistepScheduler.from_pretrained(
            str(REPO / "scripts/accelerate_configs/scheduler_config.json")
        ),
        pipeline_type="wan2.1",
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe
