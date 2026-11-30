"""Native rectified-flow recipe and platform-specific physical action slots."""

import copy
from functools import lru_cache

from ..base import ModelAdapter, canonical


@lru_cache(maxsize=16)
def platform_spec(platform):
    platform = canonical(platform)
    return ModelAdapter("dreamdojo_2b", "dreamdojo").settings(platform)["platforms"][platform]


def make_config(assets, run_root, platform, max_steps, save_every):
    from cosmos_predict2._src.imaginaire.config import Config
    from cosmos_predict2._src.imaginaire.configs.lr_scheduler import LambdaLinearSchedulerConfig
    from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
    from cosmos_predict2._src.imaginaire.lazy_config import LazyDict
    from cosmos_predict2._src.predict2.action.configs.action_conditioned.conditioner import (
        ActionConditionedConditionerConfig,
    )
    from cosmos_predict2._src.predict2.action.configs.action_conditioned.net import (
        COSMOS_V1_2B_NET_MININET_ACTION_CHUNK,
    )
    from cosmos_predict2._src.predict2.action.models.action_conditioned_video2world_rectified_flow_model import (
        Video2WorldModelRectifiedFlowConfig,
    )
    from cosmos_predict2._src.predict2.checkpointer.dcp import DistributedCheckpointer
    from cosmos_predict2._src.predict2.configs.common.defaults.ema import PowerEMAConfig
    from cosmos_predict2._src.predict2.configs.common.defaults.optimizer import AdamWConfig
    from cosmos_predict2._src.predict2.text_encoders.text_encoder import TextEncoderConfig
    from cosmos_predict2._src.predict2.tokenizers.cosmos import Wan2pt1VAEConfig

    from .model import DreamDojoModel, TrainingCallback

    net = copy.deepcopy(COSMOS_V1_2B_NET_MININET_ACTION_CHUNK)
    net.update(
        dict(
            action_dim=384,
            temporal_compression_ratio=4,
            num_action_per_chunk=32,
            zero_init_action_embedder=False,
            rope_enable_fps_modulation=False,
            rope_h_extrapolation_ratio=3.0,
            rope_w_extrapolation_ratio=3.0,
            rope_t_extrapolation_ratio=1.0,
            timestep_scale=0.001,
            use_crossattn_projection=True,
            crossattn_proj_in_channels=100352,
            crossattn_emb_channels=1024,
            use_wan_fp32_strategy=True,
        )
    )
    net.sac_config.mode = "predict2_2b_720_aggressive"
    cond = copy.deepcopy(ActionConditionedConditionerConfig)
    cond.use_video_condition.dropout_rate = 0.0
    cond.text.dropout_rate = 0.2
    tok = copy.deepcopy(Wan2pt1VAEConfig)
    tok.vae_pth = str(assets / "Wan2.1/Wan2.1_VAE.pth")
    tok.temporal_window = 16
    model_config = Video2WorldModelRectifiedFlowConfig(
        net=net,
        conditioner=cond,
        tokenizer=tok,
        ema=copy.deepcopy(PowerEMAConfig),
        fsdp_shard_size=8,
        state_t=9,
        resolution="720",
        min_num_conditional_frames=1,
        max_num_conditional_frames=1,
        conditional_frames_probs=None,
        shift=5,
        use_dynamic_shift=False,
        train_time_weight="reweighting",
        train_time_distribution="logitnormal",
        text_encoder_class="reason1p1_7B",
        text_encoder_config=TextEncoderConfig(
            compute_online=False, embedding_concat_strategy="full_concat"
        ),
        enable_lam=False,
    )
    opt = copy.deepcopy(AdamWConfig)
    opt.lr = 1.6e-4
    opt.weight_decay = 0.1
    opt.betas = [0.9, 0.999]
    sched = copy.deepcopy(LambdaLinearSchedulerConfig)
    sched.warm_up_steps = [100]
    sched.cycle_lengths = [400000]
    sched.f_max = [0.99]
    sched.f_min = [0.4]
    c = Config(
        model=L(DreamDojoModel)(config=model_config, _recursive_=False),
        optimizer=opt,
        scheduler=sched,
        dataloader_train=LazyDict({}),
        dataloader_val=LazyDict({}),
    )
    c.job.project = "dreamdojo"
    c.job.group = platform
    c.job.name = run_root.name
    c.job.wandb_mode = "disabled"
    c.trainer.distributed_parallelism = "fsdp"
    c.trainer.seed = 20260920
    c.trainer.max_iter = max_steps
    c.trainer.grad_accum_iter = 1
    c.trainer.run_validation = False
    c.trainer.logging_iter = 10
    c.trainer.timeout_period = 1800
    c.trainer.straggler_detection.enabled = False
    c.trainer.callbacks = LazyDict(dict(training=L(TrainingCallback)(steps_per_epoch=save_every)))
    c.model_parallel.context_parallel_size = 1
    c.checkpoint.type = L(DistributedCheckpointer)(disable_async=True)
    c.checkpoint.save_iter = save_every
    c.checkpoint.load_path = str(assets / "DreamDojo/2B_pretrain/iter_000140000")
    c.checkpoint.load_training_state = False
    c.checkpoint.strict_resume = True
    c.checkpoint.load_from_object_store.enabled = False
    c.checkpoint.save_to_object_store.enabled = False
    return c
