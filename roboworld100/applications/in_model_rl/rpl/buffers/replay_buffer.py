import random
from typing import List

from roboworld100.applications.in_model_rl.rpl.buffers.base_replay_buffer import (
    BaseReplayBuffer,
    Transition,
)


class ReplayBuffer(BaseReplayBuffer):
    """
    A basic replay buffer for storing and sampling experience transitions.
    Supports both simple and dictionary observations.
    """

    def __init__(
        self,
        capacity: int = 100000,
        sampler=None,
    ):
        from .samplers import RandomSampler

        super().__init__(sampler or RandomSampler())
        if capacity < 1:
            raise ValueError("FIFO capacity must be positive")
        self.capacity = capacity
        self.buffer = [None] * capacity
        self._size = 0
        self._write_pos = 0

    def _add(
        self,
        obs,
        action,
        reward,
        next_obs,
        done,
        truncated,
        episode_id=None,
        step_in_episode=None,
        timestamp=None,
        **kwargs,
    ):
        obs = {k: v for k, v in obs.items() if k not in self.remove_obs_keys}
        next_obs = {k: v for k, v in next_obs.items() if k not in self.remove_obs_keys}
        """Add a single transition to the buffer."""
        transition = Transition(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            done=done,
            truncated=truncated,
            episode_id=episode_id,
            step_in_episode=step_in_episode,
            timestamp=timestamp,
        )

        self.buffer[self._write_pos] = transition
        self._write_pos = (self._write_pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample_indices(self, batch_size: int, sampler=None) -> List[int]:
        """Return random buffer-position indices for O(batch_size) sampling."""
        if self._size < batch_size:
            return random.choices(range(self._size), k=batch_size)
        return random.sample(range(self._size), batch_size)

    def transitions_from_indices(self, indices) -> List[Transition]:
        """Fetch transitions by their buffer-position indices."""
        return [self.buffer[i] for i in indices]

    def get_all_transitions(self) -> List[Transition]:
        """Get all transitions in the buffer in insertion order."""
        if self._size < self.capacity:
            return self.buffer[: self._size]
        return self.buffer[self._write_pos :] + self.buffer[: self._write_pos]

    def __len__(self):
        """Return the current size of the buffer."""
        return self._size

    def size(self):
        """Return the current size of the buffer."""
        return self._size

    def is_empty(self):
        """Check if the buffer is empty."""
        return self._size == 0

    def clear(self):
        """Clear all transitions from the buffer."""
        self.buffer = [None] * self.capacity
        self._size = 0
        self._write_pos = 0
