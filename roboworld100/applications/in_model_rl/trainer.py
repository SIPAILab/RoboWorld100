"""Interfaces implemented by the external SAC+DSRL trainer."""

from abc import ABC, abstractmethod

from .config import DSRLConfig

PENDING = (
    "The full SAC+DSRL training loop will be plugged in upon release update. "
    "Table 20 reward and penalty math and Table 21 settings are available."
)


class LatentNoisePolicy(ABC):
    @abstractmethod
    def sample(self, observation, *, deterministic=False):
        """Return bounded z, its log probability, and the pre-tanh mean and std."""
        raise NotImplementedError(PENDING)


class InModelRLTrainer(ABC):
    def __init__(self, config: DSRLConfig, environment, frozen_generator, score_prefix):
        self.config = config
        self.environment = environment
        self.frozen_generator = frozen_generator
        self.score_prefix = score_prefix

    @abstractmethod
    def train(self, task, simulator_arm, output_dir):
        """Train a latent policy or evaluate the base arm with the same task criterion."""
        raise NotImplementedError(PENDING)
