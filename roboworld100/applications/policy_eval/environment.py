"""A generated RGB environment with ideal tracking of absolute commands."""

import numpy as np

from .adapter import FRAME_SHAPE, initialized, validate_actions, validate_frame
from .condition import condition_only_inputs


class SimulatorEnvironment:
    def __init__(self, generate):
        """generate receives only a condition-only RGB clip, padded commands, and seed."""
        self.generate = generate
        self.frame = self.state = None

    def reset(self, frame, state):
        self.frame = validate_frame(frame).copy()
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (16,) or not np.isfinite(state).all() or not initialized(state):
            raise ValueError("Expected initialized 16D proprioception")
        self.state = state.copy()
        return self.frame.copy(), self.state.copy()

    def step(self, actions, seed):
        if self.frame is None:
            raise RuntimeError("Reset the simulator before stepping")
        commands = validate_actions(actions, len(actions))
        clip, padded = condition_only_inputs(self.frame, commands)
        predicted = self.generate(clip, padded, seed)
        if predicted.shape != (33, *FRAME_SHAPE) or predicted.dtype != np.uint8:
            raise ValueError("Cosmos must return 33 uint8 RGB frames")
        generated = predicted[1 : len(commands) + 1].copy()
        self.frame, self.state = generated[-1].copy(), commands[-1].copy()
        return generated, self.state.copy()
