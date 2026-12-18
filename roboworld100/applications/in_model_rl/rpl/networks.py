# Copyright (c) 2026 Robometer
# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Seed-compatible Tianji MLPs. Keep module names and registration order for saved Adam state."""

import copy
import math

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


def mlp(width, sizes, cfg):
    activations = {"relu": nn.ReLU, "elu": nn.ELU, "leaky_relu": nn.LeakyReLU, "tanh": nn.Tanh}
    activation = activations[cfg.activation.lower()]
    layers = []
    for size in sizes:
        layers.append(nn.Linear(width, size))
        if cfg.use_layer_norm:
            layers.append(nn.LayerNorm(size))
        layers.append(activation())
        if cfg.dropout_rate > 0:
            layers.append(nn.Dropout(cfg.dropout_rate))
        width = size
    return nn.Sequential(*layers)


class ObservationEncoder(nn.Module):
    """Two 384D branches, in the original lexicographic order, then 14D velocity."""

    def __init__(self, cfg):
        super().__init__()
        # These names are part of the frozen reference fingerprint.
        self.original = nn.Module()
        branches = self.original.featurizers = nn.ModuleDict()
        for name, width in (("dino_embedding", 768), ("state", 16)):
            branches[name] = nn.Module()
            branches[name].module = mlp(width, [384], cfg)
        if cfg.dropout_rate:
            # Reproduce the upstream dimension probe's dropout draws.
            with torch.no_grad():
                for branch in branches.values():
                    branch.module(torch.zeros(1, branch.module[0].in_features))

    def forward(self, obs):
        features = [
            branch.module(obs[key].float()) for key, branch in self.original.featurizers.items()
        ]
        encoded = torch.cat(features, dim=-1)
        return torch.cat([encoded, obs["previous_velocity"].to(encoded.dtype)], dim=-1)


class VelocityLinear(nn.Module):
    """Preserve the original state/action affine map and add a zero-initialized velocity term."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.velocity_weight = nn.Parameter(original.weight.new_zeros(original.out_features, 14))

    def forward(self, x):
        start, end = 768, 768 + 14
        original = torch.cat([x[..., :start], x[..., end:]], dim=-1)
        return self.original(original) + F.linear(x[..., start:end], self.velocity_weight)


def tanh_gaussian(mean, log_std, *, deterministic=False, collector=False):
    std = (torch.ones_like(mean) * log_std.exp()).clamp_min(1e-6)
    dist = Normal(mean, std)
    raw = mean if deterministic else dist.rsample()
    action = raw.tanh()
    if collector:
        # Retain the original [-1,1] unnormalization, including float32 rounding.
        action = (action + 1) / 2 * 2 - 1
    log_prob = dist.log_prob(raw).sum(-1)
    log_prob -= torch.log(1 - action**2 + 1e-6).sum(-1)
    return action, log_prob, mean, std


class MLPActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        cfg = policy.mlp
        self.obs_featurizer = ObservationEncoder(cfg)
        self.mlp = mlp(768, cfg.hidden_dims, cfg)
        self.mlp[0] = VelocityLinear(self.mlp[0])
        self.mean_layer = nn.Linear(cfg.hidden_dims[-1], 32)
        self.log_std_layer = nn.Linear(cfg.hidden_dims[-1], 32)
        self.log_std_range = policy.log_std_min, policy.log_std_max

    def get_action_dist_params(self, obs):
        hidden = self.mlp(self.obs_featurizer(obs))
        return self.mean_layer(hidden), self.log_std_layer(hidden).clamp(*self.log_std_range), {}

    def forward(self, obs, *, deterministic=False, collector=False):
        mean, log_std, _ = self.get_action_dist_params(obs)
        return tanh_gaussian(mean, log_std, deterministic=deterministic, collector=collector)


class MLPCritic(nn.Module):
    def __init__(self, cfg, action_dim=32):
        super().__init__()
        self.obs_featurizer = ObservationEncoder(cfg)
        self.critic_trunk = mlp(768 + action_dim, cfg.hidden_dims, cfg)
        self.critic_trunk[0] = VelocityLinear(self.critic_trunk[0])
        self.value_head = nn.Linear(cfg.hidden_dims[-1], 1)

    def features(self, obs, action):
        return self.critic_trunk(torch.cat([self.obs_featurizer(obs), action], dim=1))


def _reset(layer):
    if hasattr(layer, "reset_parameters"):
        layer.reset_parameters()


class CriticEnsemble(nn.Module):
    def __init__(self, base, count, pooled):
        super().__init__()
        self.pooled = pooled
        self.critics = nn.ModuleList()
        for _ in range(count):
            critic = copy.deepcopy(base).apply(_reset)
            if pooled:
                critic.obs_featurizer = base.obs_featurizer
            self.critics.append(critic)

    def forward(self, obs, action, indices=None):
        # Pooled SAC uses trunk zero for every head, even when zero isn't sampled.
        shared = self.critics[0].features(obs, action) if self.pooled else None
        critics = self.critics if indices is None else [self.critics[int(i)] for i in indices]
        values = [c.value_head(shared if self.pooled else c.features(obs, action)) for c in critics]
        return torch.stack(values, dim=1).squeeze(-1)


def build_networks(cfg, device):
    actor = MLPActor(cfg.policy).to(device)
    critic = MLPCritic(cfg.value_function.mlp).to(device)
    # The original builder also initialized a V network before the residual heads.
    # Consume exactly those CPU draws, including both observation projections.
    value_cfg = copy.deepcopy(cfg.value_function.mlp)
    value_cfg.use_layer_norm = False
    MLPCritic(value_cfg, action_dim=0)
    gain = float(cfg.dsrl.actor_output_init_gain)
    if not math.isfinite(gain) or gain < 0:
        raise ValueError("invalid actor output gain")
    for layer in (actor.mean_layer, actor.log_std_layer):
        nn.init.xavier_uniform_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)
    reg = cfg.tianji.regularization
    if reg.reference == "startup_nearzero_gaussian":
        std = float(reg.initial_actor_std)
        if not math.isfinite(std) or std <= 0:
            raise ValueError("invalid initial actor std")
        nn.init.zeros_(actor.log_std_layer.weight)
        nn.init.constant_(actor.log_std_layer.bias, math.log(std))
    return actor, critic
