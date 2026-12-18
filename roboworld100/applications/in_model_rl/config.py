# Copyright (c) 2026 Robometer
# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Portable configuration for the bimanual execute-five interface."""

import hashlib
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace

from roboworld100.models.base import RESOURCE_ROOT

DEFAULT_RECIPE = RESOURCE_ROOT / "configs/applications/in_model_rl_world_model.yaml"

TIANJI_ACTION16_SOURCE_COLUMNS = (0, 1, 2, 3, 4, 5, 6, 28, 7, 8, 9, 10, 11, 12, 13, 29)


LAMBDA_V = 0.0019738817179516437
LAMBDA_A = 0.004797940643397393

TASKS = ("pour_balls", "clean_tea_residue", "roll_a_dice")
ARMS = ("base", "task_centered_dsrl", "play_dsrl")


@dataclass(frozen=True)
class DSRLConfig:
    noise_dim: int = 32
    noise_bound: float = 1.0
    action_horizon: int = 50
    executed_action_length: int = 5
    actor_hidden_dims: tuple[int, ...] = (512, 512)
    critic_hidden_dims: tuple[int, ...] = (768, 512, 256)
    init_mean_gain: float = 0.010
    init_pre_tanh_std: float = 0.100
    kl_coeff: float = 0.010
    num_critics: int = 5
    target_critic_subset_size: int = 2
    target_entropy: float = -16.0
    actor_lr: float = 1e-5
    critic_lr: float = 1e-5
    temperature_lr: float = 3e-4
    actor_weight_decay: float = 1e-6
    critic_weight_decay: float = 1e-6
    batch_size: int = 128
    discount: float = 0.990
    critic_updates_per_actor_update: int = 1
    utd: int = 1
    tau: float = 0.005
    warmup_steps: int = 25000
    max_training_steps: int = 500000
    max_episode_steps: int = 240
    progress_reward_weight: float = 1.0
    lambda_c: float = 0.010
    lambda_v: float = 1.974e-3
    lambda_a: float = 4.798e-3

    @classmethod
    def from_mapping(cls, values):
        if set(values) != {f.name for f in fields(cls)}:
            raise ValueError("Expected the complete Table 21 hyperparameter schema")
        values = dict(values)
        for key in ("actor_hidden_dims", "critic_hidden_dims"):
            values[key] = tuple(values[key])
        config = cls(**values)
        if config != cls():
            raise ValueError("Hyperparameters differ from the matched Table 21 protocol")
        return config


def load_experiment_config(path: Path, _parents=()):
    """Load one explicit YAML recipe with an optional relative ``extends``."""
    from omegaconf import OmegaConf

    path = path.expanduser().resolve()
    if path in _parents:
        raise ValueError(f"Configuration inheritance cycle at {path}")
    child = OmegaConf.load(path)
    parent_ref = OmegaConf.select(child, "extends", default=None)
    if parent_ref is None:
        return child
    del child["extends"]
    parent = load_experiment_config(path.parent / str(parent_ref), (*_parents, path))
    return OmegaConf.merge(parent, child)


def load_recipe(path=None):
    from omegaconf import OmegaConf

    path = Path(path or DEFAULT_RECIPE).resolve()
    cfg = load_experiment_config(path)
    OmegaConf.resolve(cfg)
    missing = sorted(OmegaConf.missing_keys(cfg))
    if missing:
        raise ValueError("Fill the live recipe fields: " + ", ".join(missing))
    if cfg.dsrl.noise_dim != 32 or cfg.dsrl.action_chunk != 50 or cfg.dsrl.action_exec_len != 5:
        raise ValueError("adapter requires single 32D noise, horizon 50, execute 5")
    if cfg.training.chunk_size is not None or cfg.online_algorithm.train_actor_with_kl_divergence:
        raise ValueError("chunk actor and entropy-replacing KL are unsupported")
    n = int(cfg.training.num_envs)
    if cfg.tianji.world.fps != 10 or n < 1:
        raise ValueError("expected 10 Hz and at least one collector")
    for field, value, interval in (
        ("training.num_rollouts", int(cfg.training.num_rollouts), 5 * n),
        ("training.save_interval", int(cfg.training.save_interval), 5 * n),
        ("env.max_episode_steps", cfg.env.max_episode_steps, 5),
        ("eval.eval_freq", cfg.eval.eval_freq, 5),
    ):
        if value <= 0 or value % interval:
            raise ValueError(f"{field} must be a positive multiple of {interval}")
    warmup = cfg.online_algorithm.learning_starts
    if warmup < 0 or warmup % 5:
        raise ValueError("warmup is a nonnegative physical-step count divisible by five")
    train, val = list(cfg.tianji.train_episodes), list(cfg.tianji.eval_episodes)
    episodes = train + val
    if any(type(i) is not int or i < 0 for i in episodes):
        raise ValueError("invalid episode ID")
    if not train or not val or len(set(episodes)) != len(episodes):
        raise ValueError("train/validation IDs must be nonempty, unique and disjoint")
    if cfg.eval.eval_num_episodes != len(val):
        raise ValueError("eval count must match IDs")
    if len(cfg.runtime.reward_urls) not in (1, n):
        raise ValueError("provide one shared reward URL or one per rank")
    if cfg.logging.mode not in ("local", "offline", "online"):
        raise ValueError("invalid logging mode")
    if not str(cfg.tianji.task).strip() or not str(cfg.tianji.policy_task).strip():
        raise ValueError("task text must be explicit")
    for value in (
        cfg.tianji.regularization.reference_kl_beta,
        cfg.tianji.control.correction_penalty_weight,
    ):
        if not math.isfinite(float(value)) or value < 0:
            raise ValueError("invalid coefficient")
    for section, key in [
        (cfg.dsrl, "pi05_checkpoint"),
        (cfg.model, "dinov2_model"),
        (cfg.runtime, "output_root"),
        (cfg.runtime, "exchange_root"),
        (cfg.tianji.control, "artifact"),
        *((cfg.tianji.paths, key) for key in cfg.tianji.paths),
    ]:
        v = Path(section[key]).expanduser()
        section[key] = str(v if v.is_absolute() else (path.parent / v).resolve())
    return cfg


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def algorithm_metadata(cfg):
    from omegaconf import OmegaConf

    artifact = Path(cfg.tianji.control.artifact)

    def convert(value):
        return OmegaConf.to_container(value, resolve=True)

    return dict(
        contract_id=cfg.tianji.contract_id,
        control_sha256=file_hash(artifact),
        assets=convert(cfg.assets),
        policy=convert(cfg.policy),
        value_function=convert(cfg.value_function),
        algorithm=convert(cfg.online_algorithm),
        regularization=convert(cfg.tianji.regularization),
        correction_penalty=cfg.tianji.control.correction_penalty_weight,
        smoothness=convert(cfg.tianji.smoothness),
        detector=convert(cfg.tianji.detector),
        world=convert(cfg.tianji.world),
        **({"experiment": dict(cfg.experiment)} if cfg.get("experiment") else {}),
        task=cfg.tianji.task,
        policy_task=cfg.tianji.policy_task,
        reset_offset=cfg.tianji.reset_offset,
        horizon=cfg.env.max_episode_steps,
        train_episodes=list(cfg.tianji.train_episodes),
        eval_episodes=list(cfg.tianji.eval_episodes),
        collection_ranks=cfg.training.num_envs,
        seed=cfg.training.seed,
        actor_seed=cfg.dsrl.actor_seed,
        buffer_capacity=cfg.buffer.capacity,
        save_interval=cfg.training.save_interval,
        eval_freq=cfg.eval.eval_freq,
    )


def checkpoint_contract(cfg):
    digest = hashlib.sha256(
        json.dumps(algorithm_metadata(cfg), sort_keys=True).encode()
    ).hexdigest()
    return SimpleNamespace(
        official_contract=SimpleNamespace(checkpoint_compatibility_id=cfg.tianji.contract_id),
        contract_sha256=digest,
    )


def validate_algorithm_metadata(metadata, cfg):
    if metadata != algorithm_metadata(cfg):
        raise ValueError("incompatible model, data or algorithm contract")
