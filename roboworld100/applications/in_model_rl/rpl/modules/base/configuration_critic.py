import abc
from dataclasses import dataclass
from typing import Callable, List

from torch import nn

from roboworld100.applications.in_model_rl.rpl.spaces import ObservationSpec, VectorSpec


@dataclass
class BaseCriticConfig(abc.ABC):
    """
    A base class for all critic configurations.
    """

    observation_space: ObservationSpec = None
    action_space: VectorSpec = None
    feature_extractor: nn.Module = None
    preprocess_obs_transform: Callable = None
    remove_obs_keys: List[str] = None

    #  Whether this critic uses actions (Q-function vs V-function)
    use_action: bool = True  # Whether to concatenate obs and action as input

    @property
    def critic_class(self):
        # Import BaseActor here to avoid circular import
        from roboworld100.applications.in_model_rl.rpl.modules.base import BaseCritic

        return BaseCritic

    def create(self):
        # Import BaseActor here to avoid circular import

        critic_class = self.critic_class
        if critic_class is None:
            raise ValueError(f"critic_class not defined for {self.__class__.__name__}")
        return critic_class(self)
