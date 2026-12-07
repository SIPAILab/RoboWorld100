"""Train the endpoint-conditioned sequence IDM on original-capture train/val manifests."""

from pathlib import Path
from types import SimpleNamespace

from roboworld100.third_party import ensure_third_party_import


def train(platform, data_root, output_dir, *, steps=10000, seed=42):
    ensure_third_party_import("groot-dreams", "gr00t")

    from gr00t.experiment.trainer import DualBrainTrainer
    from gr00t.model.transforms_idm import DefaultDataCollatorGR00TIDM
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from transformers import EarlyStoppingCallback, TrainingArguments, set_seed

    from roboworld100.catalog import get_repo_root

    from .dataset import DASAdjacentIDMDataset

    args = SimpleNamespace(
        data_root=Path(data_root),
        output_dir=Path(output_dir),
        model_config=get_repo_root() / "configs/eval" / f"groot_{platform}.yaml",
        view_rows=2 if platform == "finger" else 1,
        view_cols=2,
        horizon=12,
        observation_mode="endpoints",
        max_steps=steps,
        per_device_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        weight_decay=1e-5,
        warmup_ratio=0.05,
        eval_steps=1000,
        early_stopping_patience=3,
        early_stopping_threshold=1e-3,
        workers=0,
        seed=seed,
        run_name=f"{platform}-idm",
    )
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stats_path = args.data_root / "action_stats.json"
    train_dataset = DASAdjacentIDMDataset(
        args.data_root / "train_manifest.jsonl",
        stats_path,
        view_rows=args.view_rows,
        view_cols=args.view_cols,
        horizon=args.horizon,
        observation_mode=args.observation_mode,
        sample_stride=1,
    )
    eval_dataset = DASAdjacentIDMDataset(
        args.data_root / "val_manifest.jsonl",
        stats_path,
        view_rows=args.view_rows,
        view_cols=args.view_cols,
        horizon=args.horizon,
        observation_mode=args.observation_mode,
        sample_stride=4,
        max_windows_per_episode=8,
    )

    model = instantiate(OmegaConf.load(args.model_config))
    if model.config.action_horizon != args.horizon:
        raise ValueError(
            f"model action horizon {model.config.action_horizon} does not match "
            f"dataset horizon {args.horizon}"
        )
    model.compute_dtype = "bfloat16"
    model.config.compute_dtype = "bfloat16"

    if {ep.source_mcap for ep in train_dataset.episodes} & {
        ep.source_mcap for ep in eval_dataset.episodes
    }:
        raise ValueError("Original capture in both training and validation")
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        run_name=args.run_name,
        remove_unused_columns=False,
        bf16=True,
        tf32=True,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=args.workers > 0,
        optim="adamw_torch",
        adam_beta1=0.95,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_strategy="steps",
        logging_steps=10,
        max_steps=args.max_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        ddp_find_unused_parameters=False,
        ddp_bucket_cap_mb=100,
    )
    trainer = DualBrainTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DefaultDataCollatorGR00TIDM(),
        compute_dtype="bfloat16",
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
            )
        ],
    )

    trainer.train()
    trainer.save_model(str(args.output_dir / "final_model"))
