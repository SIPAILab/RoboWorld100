# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Generator post-training defaults shared by Nano and Edge."""

import copy

from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.data.vfm.joint_dataloader import PackingDataLoader, RankPartitionedDataLoader
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config import LazyDict


def recipe(edge):
    model_config = NANO_MODEL_CONFIG
    if edge:
        from cosmos_framework.configs.base.experiment.sft.models.edge_model_config import (
            EDGE_MODEL_CONFIG,
        )

        model_config = EDGE_MODEL_CONFIG
    return LazyDict(
        dict(
            defaults=[
                {"override /model": "mot_fsdp"},
                {"override /data_train": None},
                {"override /data_val": None},
                {"override /optimizer": "fusedadamw"},
                {"override /scheduler": "lambdalinear"},
                {"override /checkpoint": "s3"},
                {"override /callbacks": ["basic", "optimization", "job_monitor"]},
                {"override /ema": "power"},
                {"override /tokenizer": "wan2pt2_tokenizer"},
                {"override /sound_tokenizer": None},
                {"override /vlm_config": None},
                {"override /ckpt_type": "dcp"},
                "_self_",
            ],
            job=dict(
                project="roboworld100",
                group="forward_dynamics",
                name="forward_dynamics",
                wandb_mode="disabled",
            ),
            model=dict(config=copy.deepcopy(model_config)),
            optimizer=dict(
                betas=[0.9, 0.99],
                eps=1.0e-08,
                fused=True,
                keys_to_select=[
                    "moe_gen",
                    "time_embedder",
                    "vae2llm",
                    "llm2vae",
                    "action2llm",
                    "llm2action",
                    "action_modality_embed",
                ],
                lr=1.0e-04,
                lr_multipliers={"action2llm": 5.0, "llm2action": 5.0, "action_modality_embed": 5.0},
                optimizer_type="FusedAdam",
                weight_decay=0.05,
            ),
            scheduler=dict(
                lr_scheduler_type="LambdaLinear",
                cycle_lengths=[10],
                f_max=[0.4],
                f_min=[0.0],
                f_start=[0.0],
                verbosity_interval=0,
                warm_up_steps=[0],
            ),
            trainer=dict(
                distributed_parallelism="fsdp",
                grad_accum_iter=1,
                logging_iter=1,
                max_iter=10,
                max_val_iter=2,
                run_validation=True,
                run_validation_on_start=True,
                save_zero_checkpoint=False,
                seed=42,
                timeout_period=999999999,
                validation_iter=10,
                compile_config=dict(recompile_limit=8, use_duck_shape=False),
                cudnn=dict(benchmark=True, deterministic=False),
                ddp=dict(broadcast_buffers=True, find_unused_parameters=False, static_graph=True),
                grad_scaler_args=dict(enabled=False),
                callbacks=dict(
                    dataloader_speed=dict(every_n=20, save_s3=False, step_size=1),
                    device_monitor=dict(
                        every_n=20,
                        log_memory_detail=True,
                        save_s3=False,
                        step_size=1,
                        upload_every_n_mul=5,
                    ),
                    grad_clip=dict(clip_norm=1.0, force_finite=True),
                    heart_beat=dict(
                        every_n=20, save_s3=False, step_size=1, update_interval_in_minute=20
                    ),
                    iter_speed=dict(
                        every_n=1, hit_thres=50, save_s3=False, save_s3_every_log_n=500
                    ),
                    low_precision=dict(update_iter=1),
                    manual_gc=dict(every_n=5, gc_level=1, warm_up=1),
                    param_count=dict(save_s3=False),
                    skip_nan_step=dict(max_consecutive_nan=100),
                    training_stats=dict(log_freq=20),
                ),
            ),
            checkpoint=dict(
                broadcast_via_filesystem=False,
                dcp_async_mode_enabled=False,
                enable_gcs_patch_in_boto3=True,
                keys_not_to_resume=[],
                keys_to_skip_loading=["net_ema."],
                load_ema_to_reg=False,
                load_path="???",
                load_training_state=False,
                only_load_scheduler_state=False,
                save_iter=10,
                strict_resume=False,
                verbose=True,
                hf_export=dict(
                    enabled=False,
                    export_every_n=1,
                    hf_repo_id=None,
                    upload_to_object_store=dict(bucket="", credentials="", enabled=False),
                ),
                jit=dict(
                    device="cuda", dtype="bfloat16", enabled=False, input_shape=None, strict=True
                ),
                load_from_object_store=dict(bucket="", credentials="", enabled=False),
                save_to_object_store=dict(bucket="", credentials="", enabled=False),
            ),
            dataloader_train=L(PackingDataLoader)(
                audio_sample_rate=48000,
                dataset_name="prepared",
                max_samples_per_batch=1,
                max_sequence_length=None,
                patch_spatial=2,
                sound_latent_fps=0,
                tokenizer_spatial_compression_factor=16,
                tokenizer_temporal_compression_factor=4,
                dataloader=L(RankPartitionedDataLoader)(
                    batch_size=1,
                    in_order=False,
                    num_workers=0,
                    persistent_workers=False,
                    pin_memory=True,
                    prefetch_factor=None,
                    sampler=None,
                    datasets={},
                ),
            ),
            dataloader_val=None,
            upload_reproducible_setup=False,
        ),
        flags={"allow_objects": True},
    )
