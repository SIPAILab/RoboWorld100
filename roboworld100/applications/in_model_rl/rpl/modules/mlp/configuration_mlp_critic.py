from dataclasses import dataclass
from typing import Callable

from roboworld100.applications.in_model_rl.rpl.modules.base import BaseCriticConfig
from roboworld100.applications.in_model_rl.rpl.spaces import ObservationSpec, VectorSpec


@dataclass
class MLPCriticConfig(BaseCriticConfig):
    """
    Configuration for MLP-based critic networks.

    featurizer: Optional[dict]
        A dictionary mapping observation keys to either:
        - a list/tuple of hidden dims (e.g., [512, 256]) for a simple MLP featurizer
        - an nn.Module for custom feature extraction
        If provided, each key in the observation dict will be processed by its corresponding featurizer,
        and the resulting features will be concatenated before passing to the main MLP.
    """

    observation_space: ObservationSpec = None
    action_space: VectorSpec = None

    # MLP architecture parameters
    hidden_dims: tuple = (256, 256)  # Hidden layer dimensions
    activation: str = "relu"  # Activation function
    use_layer_norm: bool = False  # Whether to use layer normalization
    dropout_rate: float = 0.0  # Dropout rate (0.0 means no dropout)

    # Optional per-key featurizer for dict observations
    featurizer: dict = None

    # Optional preprocess_obs_transform for dict observations
    preprocess_obs_transform: Callable = None

    @property
    def critic_class(self):
        from roboworld100.applications.in_model_rl.rpl.modules.mlp import MLPCritic

        return MLPCritic
