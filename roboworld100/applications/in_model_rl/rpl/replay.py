# Copyright (c) 2026 Robometer
# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Global FIFO replay with uniform sampling of physical slots."""

import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Transition:
    obs: dict
    action: np.ndarray
    reward: float
    next_obs: dict
    done: bool
    truncated: bool
    episode_id: str
    step_in_episode: int
    timestamp: float
    info: dict | None = None


def sample_indices(size, count, rng=random):
    slots = range(size)
    if size < count:
        return rng.choices(slots, k=count)
    return rng.sample(slots, count)


class ReplayBuffer:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("FIFO capacity must be positive")
        self.capacity = capacity
        self.buffer = []
        self._write_pos = 0

    def __len__(self):
        return len(self.buffer)

    def add(self, **fields):
        item = Transition(**fields)
        if len(self) < self.capacity:
            self.buffer.append(item)
        else:
            self.buffer[self._write_pos] = item
        self._write_pos = (self._write_pos + 1) % self.capacity

    def sample_indices(self, batch_size):
        return sample_indices(len(self), batch_size)

    def sample(self, batch_size, device):
        rows = [self.buffer[i] for i in self.sample_indices(batch_size)]

        def tensor(values):
            return torch.from_numpy(np.asarray(values)).float().to(device)

        def observations(field):
            return {k: tensor([getattr(r, field)[k] for r in rows]) for k in rows[0].obs}

        # Time-limit truncations bootstrap, including success on the final frame.
        return dict(
            obs=observations("obs"),
            next_obs=observations("next_obs"),
            action=tensor([r.action for r in rows]),
            reward=tensor([r.reward for r in rows]),
            done=tensor([r.done and not r.truncated for r in rows]),
            info=[r.info or {} for r in rows],
        )

    def state_dict(self):
        # Do not rotate around the cursor. The same sampled indices must point
        # to the same physical transitions after a wrap and restore.
        rows = self.buffer
        if not rows:
            return {"size": 0, "transitions": None}
        state = dict(
            size=len(rows),
            write_pos=self._write_pos,
            action=np.asarray([r.action for r in rows], np.float32),
            reward=np.asarray([r.reward for r in rows], np.float64),
            done=np.asarray([r.done for r in rows], bool),
            truncated=np.asarray([r.truncated for r in rows], bool),
            step_in_episode=np.asarray([r.step_in_episode for r in rows], np.int32),
            episode_id=[r.episode_id for r in rows],
            timestamp=[r.timestamp for r in rows],
            info=[r.info for r in rows],
        )
        for prefix, field in (("", "obs"), ("next_", "next_obs")):
            for key in ("state", "dino_embedding", "previous_velocity"):
                state[prefix + key.removesuffix("_embedding")] = np.asarray(
                    [getattr(r, field)[key] for r in rows], np.float32
                )
        return state

    def load_state_dict(self, state):
        count = int(state["size"])
        pos = int(state.get("write_pos", 0))
        if not (0 <= count <= self.capacity and 0 <= pos < self.capacity) or (
            count < self.capacity and pos != count
        ):
            raise ValueError("inconsistent replay size or cursor")
        if count:
            for name, width in (("state", 16), ("dino", 768), ("previous_velocity", 14)):
                for key in (name, "next_" + name):
                    if (
                        np.shape(state.get(key)) != (count, width)
                        or not np.isfinite(state[key]).all()
                    ):
                        raise ValueError(f"invalid replay column {key}")

        def obs(i, prefix=""):
            return dict(
                state=state[prefix + "state"][i],
                dino_embedding=state[prefix + "dino"][i],
                previous_velocity=state[prefix + "previous_velocity"][i],
            )

        self.buffer = [
            Transition(
                obs=obs(i),
                next_obs=obs(i, "next_"),
                action=state["action"][i],
                reward=float(state["reward"][i]),
                done=bool(state["done"][i]),
                truncated=bool(state["truncated"][i]),
                episode_id=state["episode_id"][i],
                step_in_episode=int(state["step_in_episode"][i]),
                timestamp=state["timestamp"][i],
                info=state["info"][i],
            )
            for i in range(count)
        ]
        self._write_pos = pos
