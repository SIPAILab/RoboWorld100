import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np

from roboworld100.applications.in_model_rl.rpl.utils.gpu_utils import (
    move_to_device,  # NOTE: Use of this function in BaseReplayBuffer might be problematic
)

if TYPE_CHECKING:
    pass
    # from reward_models import BaseRewardModel


@dataclass
class Transition:
    """Represents a single transition in a replay buffer."""

    obs: Dict[str, Any]
    action: Any
    reward: float
    next_obs: Dict[str, Any]
    done: bool
    truncated: bool = False
    episode_id: Any = None
    step_in_episode: int = 0
    max_steps_in_episode: int = 0
    timestamp: Optional[float] = None
    language_instruction: Optional[str] = None  # Raw language instruction
    info: Optional[Dict[str, Any]] = (
        None  # Info dict for retroactive updates (e.g., relabeled rewards)
    )

    def replace(self, **kwargs):
        """Create a copy of this transition with some fields replaced."""
        # Get all current field values
        current_values = {
            "obs": self.obs,
            "action": self.action,
            "reward": self.reward,
            "next_obs": self.next_obs,
            "done": self.done,
            "truncated": self.truncated,
            "episode_id": self.episode_id,
            "step_in_episode": self.step_in_episode,
            "max_steps_in_episode": self.max_steps_in_episode,
            "timestamp": self.timestamp,
            "language_instruction": self.language_instruction,
            "info": self.info,
        }
        # Update with provided kwargs
        current_values.update(kwargs)
        return Transition(**current_values)


class BaseReplayBuffer(abc.ABC):
    """Batch and transfer the scored Tianji transitions for SAC."""

    def __init__(self, sampler, remove_obs_keys=()):
        self.sampler = sampler
        self.remove_obs_keys = tuple(remove_obs_keys)

    @abc.abstractmethod
    def _add(self, obs, action, reward, next_obs, done, truncated, **kwargs):
        raise NotImplementedError

    def _sample(self, batch_size: int, **kwargs) -> List[Transition]:
        """Delegate to the sampling strategy"""
        return self.sampler.sample(self, batch_size, **kwargs)

    @abc.abstractmethod
    def get_all_transitions(self) -> List[Transition]:
        """
        Return all transitions in the buffer.

        Note: Implementations should return direct references (not copies)
        for efficiency, since samplers only need read access.
        """
        pass

    def _batch_transitions(self, sampled: List[Transition]) -> Dict[str, Any]:
        # Check if obs is dict or array
        if not sampled:
            return {}

        first_obs = sampled[0].obs
        is_dict_obs = isinstance(first_obs, dict)

        if is_dict_obs:
            batched = {
                "obs": {k: [] for k in first_obs.keys()},
                "action": [],
                "reward": [],
                "next_obs": {k: [] for k in sampled[0].next_obs.keys()},
                "done": [],
                "truncated": [],
                "info": [],
            }
            for tr in sampled:
                for k, v in tr.obs.items():
                    batched["obs"][k].append(v)
                for k, v in tr.next_obs.items():
                    batched["next_obs"][k].append(v)
                batched["action"].append(tr.action)
                batched["reward"].append(tr.reward)
                batched["done"].append(tr.done)
                batched["truncated"].append(tr.truncated)
                batched["info"].append(tr.info if tr.info is not None else {})

            # Handle observations - avoid VisibleDeprecationWarning for ragged sequences
            for k in batched["obs"]:
                batched["obs"][k] = self._convert_obs_to_array(batched["obs"][k], f"obs.{k}")

            for k in batched["next_obs"]:
                batched["next_obs"][k] = self._convert_obs_to_array(
                    batched["next_obs"][k], f"next_obs.{k}"
                )
        else:
            batched = {
                "obs": np.array([tr.obs for tr in sampled]),
                "action": np.array([tr.action for tr in sampled]),
                "reward": np.array([tr.reward for tr in sampled]),
                "next_obs": np.array([tr.next_obs for tr in sampled]),
                "done": np.array([tr.done for tr in sampled]),
                "truncated": np.array([tr.truncated for tr in sampled]),
                "info": [tr.info if tr.info is not None else {} for tr in sampled],
            }

        # Post-process to match ReplayBuffer API - handle actions specially
        try:
            batched["action"] = np.array(batched["action"])
        except (ValueError, TypeError):
            # Actions might be tensors from ChunkedSequentialSampler
            action_list = []
            for a in batched["action"]:
                if hasattr(a, "detach"):  # It's a tensor
                    action_list.append(a.detach().cpu().numpy())
                else:
                    action_list.append(a)
            try:
                batched["action"] = np.array(action_list)
            except (ValueError, TypeError):
                # Keep as object array if we can't create regular array
                batched["action"] = np.array(action_list, dtype=object)

        batched["reward"] = np.array(batched["reward"])
        batched["done"] = np.array(batched["done"])
        batched["truncated"] = np.array(batched["truncated"])
        batched["done"] = batched["done"] * (1 - batched["truncated"])

        return batched

    def _is_ragged_sequence(self, seq):
        """Check if a sequence contains arrays/tensors of different shapes."""
        if not seq or len(seq) <= 1:
            return False

        # Get shape of first element
        first_item = seq[0]
        if hasattr(first_item, "shape"):
            first_shape = first_item.shape
        elif isinstance(first_item, (list, tuple)):
            first_shape = np.array(first_item).shape
        else:
            return False

        # Check if all other elements have the same shape
        for item in seq[1:]:
            if hasattr(item, "shape"):
                item_shape = item.shape
            elif isinstance(item, (list, tuple)):
                item_shape = np.array(item).shape
            else:
                return True  # Mixed types = ragged

            if item_shape != first_shape:
                return True

        return False

    def _convert_obs_to_array(self, obs_list, key_name):
        """Convert observation list to numpy array, handling ragged sequences."""
        # Handle tensor conversion first
        converted_list = []
        for v in obs_list:
            if hasattr(v, "detach"):  # It's a tensor
                converted_list.append(v.detach().cpu().numpy())
            else:
                converted_list.append(v)

        # Check if sequence is ragged before attempting numpy array creation
        if self._is_ragged_sequence(converted_list):
            return np.array(converted_list, dtype=object)
        else:
            try:
                return np.array(converted_list)
            except (ValueError, TypeError):
                # Fallback to object array
                return np.array(converted_list, dtype=object)

    def sample(
        self,
        batch_size: int,
        device: str = None,
        dtype=None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Sample with optional strategy override. Respects sampler semantics
        (e.g., chunked sequence sampling) and returns a batched tensor dict.

        Args:
            batch_size: Number of transitions to sample
            convert_to_tensors: Whether to convert numpy arrays to PyTorch tensors
            device: Device to move tensors to (e.g., 'cuda', 'cpu')
            dtype: Data type for tensors (default: torch.float32)
            **kwargs: Additional sampling parameters
        """
        active_sampler = self.sampler
        sampled = active_sampler.sample(self, batch_size, **kwargs)

        transition = self._batch_transitions(sampled)

        # Convert to tensors if requested
        if transition:
            transition = self._convert_batch_to_tensors(transition, device, dtype)

        return transition

    def _convert_batch_to_tensors(
        self, batch: Dict[str, Any], device: str = None, dtype=None
    ) -> Dict[str, Any]:
        """Convert batch from buffer to tensors on the specified device."""
        import torch

        # Set default dtype
        if dtype is None:
            dtype = torch.float32

        # Use pinned memory on CPU for faster HtoD copies
        pin = device is not None and isinstance(device, str) and device.startswith("cuda")

        # Handle different observation formats
        if isinstance(batch["obs"], dict):
            # Dictionary observations (CNN)
            obs = {}
            next_obs = {}
            for key in batch["obs"].keys():
                # Handle object arrays from ChunkedSequentialSampler
                if batch["obs"][key].dtype == object:
                    # Convert object array to tensor
                    obs_list = []
                    for item in batch["obs"][key]:
                        if isinstance(item, np.ndarray):
                            obs_list.append(torch.from_numpy(item))
                        elif hasattr(item, "detach"):  # Already a tensor
                            obs_list.append(item)
                        else:
                            obs_list.append(torch.tensor(item))

                    # Check if all tensors have the same shape
                    if len(obs_list) > 0:
                        shapes = [t.shape for t in obs_list]
                        if all(s == shapes[0] for s in shapes):
                            # All same shape, can stack normally
                            obs[key] = torch.stack(obs_list).to(dtype=dtype)
                        else:
                            # Different shapes means the batch is corrupted for learning.
                            # Silently repeating the first element poisons training and can look like "instability".
                            raise ValueError(
                                f"Variable shapes detected for obs key '{key}': {shapes[:10]} "
                                f"(showing up to 10). Fix upstream observation generation or add explicit padding."
                            )
                    else:
                        obs[key] = torch.empty(0).to(dtype=dtype)
                else:
                    t = torch.from_numpy(batch["obs"][key]).to(dtype=dtype)
                    if pin:
                        t = t.pin_memory()
                    obs[key] = t

                # Same for next_obs
                if batch["next_obs"][key].dtype == object:
                    next_obs_list = []
                    for item in batch["next_obs"][key]:
                        if isinstance(item, np.ndarray):
                            next_obs_list.append(torch.from_numpy(item))
                        elif hasattr(item, "detach"):  # Already a tensor
                            next_obs_list.append(item)
                        else:
                            next_obs_list.append(torch.tensor(item))

                    # Check if all tensors have the same shape
                    if len(next_obs_list) > 0:
                        shapes = [t.shape for t in next_obs_list]
                        if all(s == shapes[0] for s in shapes):
                            # All same shape, can stack normally
                            next_obs[key] = torch.stack(next_obs_list).to(dtype=dtype)
                        else:
                            raise ValueError(
                                f"Variable shapes detected for next_obs key '{key}': {shapes[:10]} "
                                f"(showing up to 10). Fix upstream observation generation or add explicit padding."
                            )
                    else:
                        next_obs[key] = torch.empty(0).to(dtype=dtype)
                else:
                    t = torch.from_numpy(batch["next_obs"][key]).to(dtype=dtype)
                    if pin:
                        t = t.pin_memory()
                    next_obs[key] = t

                if device is not None:
                    obs[key] = obs[key].to(device)
                    next_obs[key] = next_obs[key].to(device)
        else:
            # Simple observations (MLP)
            obs = torch.from_numpy(batch["obs"]).to(dtype=dtype)
            next_obs = torch.from_numpy(batch["next_obs"]).to(dtype=dtype)
            if pin:
                obs = obs.pin_memory()
                next_obs = next_obs.pin_memory()
            if device is not None:
                obs = obs.to(device)
                next_obs = next_obs.to(device)

        # Handle actions - might be object array from ChunkedSequentialSampler
        if batch["action"].dtype == object:
            action_list = []
            for item in batch["action"]:
                if isinstance(item, np.ndarray):
                    action_list.append(torch.from_numpy(item))
                elif hasattr(item, "detach"):  # Already a tensor
                    action_list.append(item)
                else:
                    action_list.append(torch.tensor(item))

            # Check if all tensors have the same shape
            if len(action_list) > 0:
                shapes = [t.shape for t in action_list]
                if all(s == shapes[0] for s in shapes):
                    # All same shape, can stack normally
                    actions = torch.stack(action_list).to(dtype=dtype)
                else:
                    # Different shapes - this shouldn't happen for actions but handle it
                    print(f"Warning: Variable action shapes detected: {shapes[:5]}...")
                    actions = torch.stack(action_list).to(
                        dtype=dtype
                    )  # This will fail, but that's expected
            else:
                actions = torch.empty(0).to(dtype=dtype)
        else:
            actions = torch.from_numpy(batch["action"]).to(dtype=dtype)
            if pin:
                actions = actions.pin_memory()

        rewards = torch.from_numpy(batch["reward"]).to(dtype=dtype)
        dones = torch.from_numpy(batch["done"]).to(dtype=dtype)
        truncateds = torch.from_numpy(batch["truncated"]).to(dtype=dtype)
        if pin:
            rewards = rewards.pin_memory()
            dones = dones.pin_memory()
            truncateds = truncateds.pin_memory()

        if device is not None:
            non_block = True
            actions = actions.to(device, non_blocking=non_block)
            rewards = rewards.to(device, non_blocking=non_block)
            dones = dones.to(device, non_blocking=non_block)
            truncateds = truncateds.to(device, non_blocking=non_block)

        return {
            "obs": obs,
            "action": actions,
            "reward": rewards,
            "next_obs": next_obs,
            "done": dones,
            "truncated": truncateds,
            "info": batch.get("info", [{}] * len(batch["reward"])),
        }

    def add(self, obs, action, reward, next_obs, done, truncated, **kwargs):
        # Put everything on the cpu
        obs = move_to_device(obs, "cpu")
        action = move_to_device(action, "cpu")
        reward = move_to_device(reward, "cpu")
        next_obs = move_to_device(next_obs, "cpu")
        done = move_to_device(done, "cpu")
        truncated = move_to_device(truncated, "cpu")

        self._add(
            obs=obs,
            action=action,
            reward=reward,
            next_obs=next_obs,
            done=done,
            truncated=truncated,
            **kwargs,
        )

    @abc.abstractmethod
    def __len__(self):
        pass

    @abc.abstractmethod
    def size(self):
        pass

    @abc.abstractmethod
    def is_empty(self):
        pass

    @abc.abstractmethod
    def clear(self):
        pass
