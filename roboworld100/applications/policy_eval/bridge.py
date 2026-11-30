"""Closed-loop feedback messages and immutable observation fingerprints."""

import hashlib

import numpy as np


def frame_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def observation_hashes(frame, state):
    return dict(rgb_sha256=frame_hash(frame), state_sha256=frame_hash(state))


def horizons(total_steps, chunk=25):
    if total_steps < 1 or not 1 <= chunk <= 32:
        raise ValueError("Expected positive rollout length and a 1..32 step chunk")
    return [min(chunk, total_steps - i) for i in range(0, total_steps, chunk)]
