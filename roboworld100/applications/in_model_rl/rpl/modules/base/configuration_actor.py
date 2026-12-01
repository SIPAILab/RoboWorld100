import abc
from dataclasses import dataclass
from typing import Callable, List, Union

import torch
from torch import nn

from roboworld100.applications.in_model_rl.rpl.spaces import ObservationSpec, VectorSpec


@dataclass
class BaseActorConfig(abc.ABC):
    """
    A base class for all actor configurations.
    """

    observation_space: ObservationSpec = None
    action_space: VectorSpec = None
    feature_extractor: nn.Module = None
    preprocess_obs_transform: Callable = None
    min_action: Union[float, torch.Tensor] = None
    max_action: Union[float, torch.Tensor] = None
    remove_obs_keys: List[str] = None

    @property
    def actor_class(self):
        # Import BaseActor here to avoid circular import
        from roboworld100.applications.in_model_rl.rpl.modules.base import BaseActor

        return BaseActor

    def create(self):
        # Import BaseActor here to avoid circular import

        actor_class = self.actor_class
        if actor_class is None:
            raise ValueError(f"actor_class not defined for {self.__class__.__name__}")
        return actor_class(self)
