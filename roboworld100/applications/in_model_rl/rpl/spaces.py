"""Continuous array specifications for the Tianji MLP inputs and latent action."""

from dataclasses import dataclass

import numpy as np


class VectorSpec:
    def __init__(self, low, high, shape, dtype=np.float32):
        self.shape = tuple(shape)
        self.low = np.full(self.shape, low, dtype=dtype)
        self.high = np.full(self.shape, high, dtype=dtype)


@dataclass
class ObservationSpec:
    spaces: dict[str, VectorSpec]

    def __post_init__(self):
        # Preserve the lexicographic key order of the original Gym Dict space.
        self.spaces = dict(sorted(self.spaces.items()))
