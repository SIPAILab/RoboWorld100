import abc
import random
from typing import TYPE_CHECKING, List

import numpy as np

if TYPE_CHECKING:
    from roboworld100.applications.in_model_rl.rpl.buffers.base_replay_buffer import (
        BaseReplayBuffer,
        Transition,
    )


class BaseSampler(abc.ABC):
    """Base class for sampling strategies."""

    @abc.abstractmethod
    def sample(self, buffer: "BaseReplayBuffer", batch_size: int, **kwargs) -> List["Transition"]:
        """Sample transitions from buffer according to strategy."""
        pass

    def can_sample(self, buffer: "BaseReplayBuffer", batch_size: int) -> bool:
        """Check if sampling is possible with current buffer state."""
        return not buffer.is_empty() and len(buffer) > 0


class RandomSampler(BaseSampler):
    """Random sampling - default behavior."""

    def sample(self, buffer: "BaseReplayBuffer", batch_size: int, **kwargs) -> List["Transition"]:
        if buffer.is_empty():
            return []
        if hasattr(buffer, "sample_indices") and hasattr(buffer, "transitions_from_indices"):
            idxs = buffer.sample_indices(batch_size, sampler=self)
            return buffer.transitions_from_indices(np.array(idxs, dtype=np.int64))
        all_transitions = buffer.get_all_transitions()
        if not all_transitions:
            return []

        if len(all_transitions) < batch_size:
            return random.choices(all_transitions, k=batch_size)

        return random.sample(all_transitions, batch_size)
