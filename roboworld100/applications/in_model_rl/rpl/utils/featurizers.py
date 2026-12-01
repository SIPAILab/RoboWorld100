import copy
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from roboworld100.applications.in_model_rl.rpl.spaces import ObservationSpec


class FlattenFeaturizerWrapper(nn.Module):
    """Wrap a module so it always receives a flattened tensor (B, D)."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            if x.dim() > 2:
                x = x.view(x.size(0), -1)
            elif x.dim() == 1:
                x = x.unsqueeze(0)
        return self.module(x)


def _build_mlp_layers(input_size, hidden_dims, activation, use_layer_norm=False, dropout_rate=0.0):
    """Build MLP layers for featurizers."""
    layers = []
    prev_size = int(input_size)
    for hidden_size in hidden_dims:
        hidden_size = int(hidden_size)
        layers.append(nn.Linear(prev_size, hidden_size))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden_size))
        if activation.lower() == "relu":
            layers.append(nn.ReLU())
        elif activation.lower() == "tanh":
            layers.append(nn.Tanh())
        elif activation.lower() == "elu":
            layers.append(nn.ELU())
        elif activation.lower() == "leaky_relu":
            layers.append(nn.LeakyReLU())
        else:
            raise ValueError(f"Unknown activation: {activation}")
        if dropout_rate > 0.0:
            layers.append(nn.Dropout(dropout_rate))
        prev_size = hidden_size
    return layers


class ObservationFeaturizer(nn.Module):
    """
    Common featurizer for MLP-based models that handles observation flattening and featurization.
    Supports dict obs with per-key featurizers and automatic flattening.

    """

    def __init__(
        self,
        observation_space: ObservationSpec,
        featurizer_cfg: Optional[Dict[str, Union[List, nn.Module]]] = None,
        activation: str = "relu",
        use_layer_norm: bool = False,
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.observation_space = observation_space
        self.featurizer_cfg = copy.deepcopy(featurizer_cfg)

        self.featurizers = nn.ModuleDict() if self.featurizer_cfg else None

        # Build featurizers if config provided
        if self.featurizer_cfg:
            for key, value in self.featurizer_cfg.items():
                if key not in self.featurizers:
                    if isinstance(value, (list, tuple)):
                        # Build an MLP featurizer for this key
                        obs_dim = int(np.prod(observation_space.spaces[key].shape))
                        mlp_seq = _build_mlp_layers(
                            obs_dim,
                            value,
                            activation,
                            use_layer_norm,
                            dropout_rate,
                        )
                        # Wrap in Sequential and FlattenFeaturizerWrapper
                        self.featurizers[key] = FlattenFeaturizerWrapper(nn.Sequential(*mlp_seq))
                    elif isinstance(value, nn.Module):
                        self.featurizers[key] = value
                    else:
                        raise ValueError(
                            f"Featurizer for key {key} must be list/tuple or nn.Module"
                        )

        # Determine flatten keys for non-featurizer case
        if self.featurizer_cfg:
            # When using featurizers, only use keys in featurizer_cfg
            self._flatten_keys = list(self.featurizer_cfg.keys())
        elif isinstance(observation_space, ObservationSpec):
            self._flatten_keys = [
                k
                for k, space in observation_space.spaces.items()
                if getattr(space, "shape", None) is not None
            ]
        else:
            self._flatten_keys = None

        self._output_dim = self._compute_output_dim()

    def _create_example_obs(self) -> Union[dict, torch.Tensor, None]:
        """Create a dummy observation matching the observation space."""
        if isinstance(self.observation_space, ObservationSpec):
            example_obs = {}
            # If using featurizers, only create examples for keys in featurizer_cfg
            keys_to_process = (
                self._flatten_keys
                if self.featurizer_cfg
                else list(self.observation_space.spaces.keys())
            )
            for key in keys_to_process:
                space = self.observation_space.spaces.get(key)
                if space is None:
                    continue
                shape = getattr(space, "shape", None)
                if shape is None:
                    continue
                example_obs[key] = torch.zeros((1,) + shape, dtype=torch.float32)
            return example_obs if example_obs else None
        else:
            shape = getattr(self.observation_space, "shape", None)
            if shape is None:
                return None
            return torch.zeros((1,) + shape, dtype=torch.float32)

    def _compute_output_dim(self) -> int:
        """Infer the flattened observation dimensionality."""
        if self.featurizer_cfg:
            # If using featurizers, compute by passing example through featurizer
            example_obs = self._create_example_obs()
            if example_obs is None:
                return 0
            with torch.no_grad():
                flattened = self.flatten_obs(example_obs)
            return int(flattened.shape[-1]) if flattened.numel() > 0 else 0
        else:
            # If no featurizers, use direct computation (old logic)
            if isinstance(self.observation_space, ObservationSpec):
                if self._flatten_keys is not None:
                    return sum(
                        int(np.prod(self.observation_space.spaces[k].shape))
                        for k in self._flatten_keys
                    )
                else:
                    return 0
            else:
                return int(np.prod(self.observation_space.shape))

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def flatten_obs(
        self, obs: Union[dict, torch.Tensor], device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """
        Flatten and optionally featurize observations.

        Args:
            obs: Observation dict or tensor
            device: Device to move tensors to (if None, uses device from first parameter)

        Returns:
            Flattened observation tensor of shape [batch, features]
        """
        if isinstance(obs, dict):
            if self.featurizer_cfg:
                feats = []
                # Only process keys that are in featurizer_cfg
                for k in self._flatten_keys:
                    if k not in obs:
                        # Skip missing keys - they should be in the observation
                        continue
                    v = obs[k]
                    if k in self.featurizers:
                        # Move to device if provided
                        if device is not None:
                            v = v.to(device).float()
                        feats.append(self.featurizers[k](v))
                    else:
                        # This shouldn't happen if featurizer_cfg is set up correctly
                        # But fallback to flattening if needed
                        v_flat = v.reshape(v.size(0), -1) if v.dim() > 1 else v.unsqueeze(0)
                        if device is not None:
                            v_flat = v_flat.to(device)
                        feats.append(v_flat)
                if feats:
                    return torch.cat(feats, dim=-1)
                else:
                    raise ValueError(
                        f"No valid features found in observation dict. "
                        f"Keys present: {list(obs.keys())}, expected featurizers: {list(self.featurizers.keys()) if self.featurizers else None}"
                    )
            elif self._flatten_keys is not None and len(self._flatten_keys) > 0:
                feats = []
                batch_size = None
                for k in self._flatten_keys:
                    v = obs.get(k, None)
                    shape = self.observation_space.spaces[k].shape
                    flat_dim = int(np.prod(shape))
                    if v is None:
                        # Fill with zeros if missing
                        if batch_size is None:
                            # Try to infer batch size from any present value
                            for vv in obs.values():
                                if vv is not None:
                                    batch_size = vv.size(0) if vv.dim() > 1 else 1
                                    break
                            if batch_size is None:
                                batch_size = 1
                        zero_tensor = torch.zeros(batch_size, flat_dim)
                        if device is not None:
                            zero_tensor = zero_tensor.to(device)
                        feats.append(zero_tensor)
                    else:
                        v_flat = v.reshape(v.size(0), -1) if v.dim() > 1 else v.unsqueeze(0)
                        if device is not None:
                            v_flat = v_flat.to(device)
                        feats.append(v_flat)
                return torch.cat(feats, dim=-1) if feats else torch.empty(0)
            else:
                # Just flatten and concatenate all values (skip None shapes)
                feats = []
                for v in obs.values():
                    if v is not None:
                        v_flat = v.reshape(v.size(0), -1) if v.dim() > 1 else v.unsqueeze(0)
                        if device is not None:
                            v_flat = v_flat.to(device)
                        feats.append(v_flat)
                return torch.cat(feats, dim=-1) if feats else torch.empty(0)
        else:
            # Tensor observation
            if obs.dim() > 2:
                result = obs.reshape(obs.size(0), -1)
            elif obs.dim() == 1:
                result = obs.unsqueeze(0)
            elif obs.dim() == 2:
                # Ensure shape is (batch, features); if it's (features, 1), transpose
                if obs.size(1) == 1 and obs.size(0) != 1:
                    result = obs.t()
                else:
                    result = obs
            else:
                result = obs
            if device is not None:
                result = result.to(device)
            return result
