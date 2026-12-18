"""A generated RGB environment with ideal tracking of absolute commands."""

import numpy as np

from .adapter import FRAME_SHAPE, initial_state, validate_actions, validate_frame


def condition_only_inputs(frame, actions):
    validate_frame(frame)
    if not 1 <= len(actions) <= 32:
        raise ValueError("Cosmos accepts 1..32 executed commands")
    commands = validate_actions(actions, len(actions))
    video = np.repeat(frame[None], 33, axis=0)
    padded = np.pad(commands, ((0, 32 - len(commands)), (0, 0)), mode="edge")
    return video, padded


class SimulatorEnvironment:
    def __init__(self, generate):
        """generate receives only a condition-only RGB clip, padded commands, and seed."""
        self.generate = generate
        self.frame = self.state = None

    def reset(self, frame, state):
        self.frame = validate_frame(frame).copy()
        self.state = initial_state(state)
        return self.frame.copy(), self.state.copy()

    def step(self, actions, seed):
        if self.frame is None:
            raise RuntimeError("Reset the simulator before stepping")
        clip, padded = condition_only_inputs(self.frame, actions)
        final_command = padded[len(actions) - 1].copy()
        predicted = self.generate(clip, padded, seed)
        if predicted.shape != (33, *FRAME_SHAPE) or predicted.dtype != np.uint8:
            raise ValueError("Cosmos must return 33 uint8 RGB frames")
        generated = predicted[1 : len(actions) + 1].copy()
        self.frame, self.state = generated[-1].copy(), final_command
        return generated, self.state.copy()
