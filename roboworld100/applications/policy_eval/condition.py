"""Create the complete input clip from one feedback observation and live commands."""

import numpy as np

from .adapter import validate_actions, validate_frame


def condition_only_inputs(frame, actions):
    validate_frame(frame)
    if not 1 <= len(actions) <= 32:
        raise ValueError("Cosmos accepts 1..32 executed commands")
    commands = validate_actions(actions, len(actions))
    video = np.repeat(frame[None], 33, axis=0)
    padded = np.pad(commands, ((0, 32 - len(commands)), (0, 0)), mode="edge")
    return video, padded
