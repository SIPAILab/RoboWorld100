"""Shared Table 21 settings for Tianji real-robot transfer."""

from dataclasses import dataclass, fields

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
