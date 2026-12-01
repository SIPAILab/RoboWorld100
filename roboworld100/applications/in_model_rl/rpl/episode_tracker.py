from typing import Dict

import numpy as np


class EpisodeTracker:
    """Episode tracking and metrics calculation."""

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.reset()
        self.total_steps = 0
        self.episodes_collected = [0] * self.num_envs

    def reset(self):
        """Reset all tracking state."""
        self.current_rewards = [0.0] * self.num_envs
        self.current_successes = [False] * self.num_envs
        self.completed_rewards = []
        self.completed_successes = []

        # Track env_reward, progress_reward, and success_prob
        self.env_rewards = []
        self.progress_rewards = []
        self.success_probs = []
        self.current_training_rewards = [0.0] * self.num_envs
        self.completed_training_rewards = []

    def add_step(
        self,
        env_idx: int,
        reward: float,
        info: Dict,
        done: bool,
        truncated: bool,
        actual_env_steps: int = None,
    ):
        """Add a step for the given environment. If actual_env_steps is provided, increment total_steps by that amount."""
        self.total_steps += actual_env_steps if actual_env_steps is not None else 1
        self.current_rewards[env_idx] += reward

        # Check for success indicators (check both done and truncated for real robot compatibility)
        if (done or truncated) and self.is_success(info):
            self.current_successes[env_idx] = True

        # Track env_reward, relabeled_reward, and success_prob if available
        if info is not None and "env_reward" in info:
            if isinstance(info["env_reward"], list) or isinstance(info["env_reward"], np.ndarray):
                env_reward = info["env_reward"][env_idx]
                relabeled_reward = info["relabeled_reward"][env_idx]
                success_prob = info["success_prob"][env_idx]
            else:
                env_reward = info["env_reward"]
                relabeled_reward = info["relabeled_reward"]
                success_prob = info["success_prob"]

            if env_reward is not None:
                self.env_rewards.append(float(env_reward))
            if relabeled_reward is not None:
                self.progress_rewards.append(float(relabeled_reward))
            if success_prob is not None:
                self.success_probs.append(float(success_prob))
        if info is not None and info.get("training_reward") is not None:
            self.current_training_rewards[env_idx] += float(info["training_reward"])

    def end_episode(self, env_idx: int):
        """End an episode for the given environment."""
        self.completed_rewards.append(self.current_rewards[env_idx])
        self.completed_successes.append(self.current_successes[env_idx])
        self.completed_training_rewards.append(self.current_training_rewards[env_idx])

        # Reset for next episode
        self.current_rewards[env_idx] = 0.0
        self.current_successes[env_idx] = False
        self.current_training_rewards[env_idx] = 0.0
        self.episodes_collected[env_idx] += 1

    def min_episodes_collected(self) -> int:
        """Get the minimum number of episodes collected across all environments."""
        return min(self.episodes_collected) if self.episodes_collected else 0

    def get_metrics(self) -> Dict[str, float]:
        """Get episode metrics."""
        if not self.completed_rewards:
            return {
                "avg_reward": 0.0,
                "min_reward": 0.0,
                "max_reward": 0.0,
                "success_rate": 0.0,
                "num_episodes": 0,
                "total_steps": self.total_steps,
            }

        metrics = {
            "ep_avg_reward": np.mean(self.completed_rewards[-self.num_envs :]),
            "ep_min_reward": np.min(self.completed_rewards[-self.num_envs :]),
            "ep_max_reward": np.max(self.completed_rewards[-self.num_envs :]),
            "success_rate": np.mean(self.completed_successes[-self.num_envs :]),
            "ep_overall_success_rate": np.mean(self.completed_successes),
            "ep_overall_reward": np.mean(self.completed_rewards),
            "num_episodes": len(self.completed_rewards),
            "total_steps": self.total_steps,
        }

        # Add env_reward statistics if available
        if self.env_rewards:
            metrics["ep_avg_env_reward"] = np.mean(self.env_rewards)
            metrics["ep_min_env_reward"] = np.min(self.env_rewards)
            metrics["ep_max_env_reward"] = np.max(self.env_rewards)

        # Add progress_reward statistics if available
        if self.progress_rewards:
            metrics["ep_avg_progress_reward"] = np.mean(self.progress_rewards)
            metrics["ep_min_progress_reward"] = np.min(self.progress_rewards)
            metrics["ep_max_progress_reward"] = np.max(self.progress_rewards)

        # Add success_prob statistics if available
        if self.success_probs:
            metrics["ep_avg_success_prob"] = np.mean(self.success_probs)
            metrics["ep_min_success_prob"] = np.min(self.success_probs)
            metrics["ep_max_success_prob"] = np.max(self.success_probs)
        if self.completed_training_rewards:
            metrics["ep_avg_training_reward"] = np.mean(
                self.completed_training_rewards[-self.num_envs :]
            )
            metrics["ep_overall_training_reward"] = np.mean(self.completed_training_rewards)

        return metrics

    def is_success(self, info: Dict) -> bool:
        """Check if the episode was successful based on info."""
        return info.get("is_success", False) or info.get("success", False)
