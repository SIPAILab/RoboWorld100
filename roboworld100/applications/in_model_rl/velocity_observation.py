"""Zero-initialized extra input, preserving upstream initialization/RNG."""

import torch
import torch.nn.functional as F
from torch import nn

from roboworld100.applications.in_model_rl.rpl.spaces import VectorSpec


class VelocityLinear(nn.Module):
    def __init__(self, original, observation_dim):
        super().__init__()
        self.original = original
        self.observation_dim = observation_dim
        self.velocity_weight = nn.Parameter(original.weight.new_zeros(original.out_features, 14))

    def forward(self, x):
        n = self.observation_dim
        if x.shape[-1] != self.original.in_features + 14:
            raise ValueError("missing velocity observation")
        old = torch.cat([x[..., :n], x[..., n + 14 :]], dim=-1)
        return self.original(old) + F.linear(x[..., n : n + 14], self.velocity_weight)


class VelocityFeaturizer(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.output_dim = original.output_dim + 14

    def flatten_obs(self, obs, device):
        old = self.original.flatten_obs(obs, device=device)
        v = torch.as_tensor(obs["previous_velocity"], device=device, dtype=old.dtype)
        if v.ndim == 1:
            v = v.unsqueeze(0)
        if v.shape != (old.shape[0], 14):
            raise ValueError("invalid velocity observation")
        return torch.cat([old, v], dim=-1)


def add_velocity_observation(actor, critic):
    # Builder returns one base critic; SAC copies/resets it into five heads.
    # Zero parameters do not consume RNG, including during those resets.
    for model, layer in [(actor, actor.mlp), (critic, critic.critic_trunk)]:
        if model.obs_featurizer is None or not isinstance(layer[0], nn.Linear):
            raise ValueError("velocity adaptation requires the pinned featurized MLP")
        n = model.obs_featurizer.output_dim
        model.obs_featurizer = VelocityFeaturizer(model.obs_featurizer)
        layer[0] = VelocityLinear(layer[0], n)
        model.config.observation_space.spaces["previous_velocity"] = VectorSpec(
            -float("inf"), float("inf"), (14,)
        )
