from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InitialObservation:
    episode_index: int
    frame_index: int
    frame: np.ndarray
    state: np.ndarray
