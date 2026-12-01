import json
import os
from pathlib import Path

import numpy as np
from loguru import logger as loguru_logger


class SerialRunner:
    """Algorithm checkpoint I/O and FIFO replay statistics."""

    @staticmethod
    def validate_checkpoint_load(load_dir, load_mode, *, num_rollouts=None) -> None:
        """Require an explicit intent; saved algorithm state is not a run snapshot."""
        if load_mode == "resume":
            raise ValueError(
                "resume is unsupported: replay, runner scheduling, simulator/episode "
                "state and RNG are not restored. Use training.load_mode=warm_start "
                "for a new collection run, or evaluate for evaluation only."
            )
        if load_dir is None and load_mode is None:
            return
        if load_mode not in {"warm_start", "evaluate"}:
            raise ValueError(
                "Checkpoint loading requires explicit training.load_mode=warm_start "
                "or evaluate; it cannot resume training."
            )
        if load_dir is None:
            raise ValueError("training.load_mode requires training.load_dir")
        if load_mode == "evaluate" and num_rollouts is not None and num_rollouts != 0:
            raise ValueError(
                "training.load_mode=evaluate requires training.num_rollouts=0; "
                "use warm_start for training."
            )

    @staticmethod
    def load_checkpoint(algorithm, load_dir, *, load_mode=None) -> None:
        """Load a trusted algorithm checkpoint, never replay or collection counters.

        Both modes restore saved actor/critics, optimizers, entropy and algorithm
        update counters using the existing loader. Warm starts repeat warmup and
        start a new zero-based collection/eval/save budget. The legacy .pt files
        use pickle: explicit mode selection does not make untrusted files safe.
        """
        SerialRunner.validate_checkpoint_load(load_dir, load_mode)
        if load_dir is None:
            raise ValueError("Checkpoint loading requires training.load_dir")
        checkpoint_dir = Path(load_dir)
        required = ["training_state.json"] + [
            f"{name}.pt" for name in algorithm.component_names if hasattr(algorithm, name)
        ]
        missing = [name for name in required if not (checkpoint_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete algorithm checkpoint {checkpoint_dir}: {missing}")
        loguru_logger.warning(
            f"Loading trusted checkpoint in {load_mode} mode: algorithm state only; "
            "replay, collection counters, scheduling, episode state and RNG are NOT restored."
        )
        algorithm.load(str(checkpoint_dir))

    @staticmethod
    def checkpoint_evaluation_step(load_dir, evaluation_step=None) -> int:
        """Resolve low-level env steps, never the algorithm's training_state.step."""
        checkpoint_dir = Path(load_dir)
        manifest_path = checkpoint_dir / "checkpoint_manifest.json"
        saved_step = None
        if manifest_path.is_file():
            saved_step = json.loads(manifest_path.read_text(encoding="utf-8"))["env_steps"]
            if type(saved_step) is not int or saved_step < 0:
                raise ValueError(f"Invalid env_steps in {manifest_path}")
        if evaluation_step is not None:
            if type(evaluation_step) is not int or evaluation_step < 0:
                raise ValueError("eval.evaluation_step must be a nonnegative integer")
            if saved_step is not None and evaluation_step != saved_step:
                raise ValueError(
                    "eval.evaluation_step conflicts with checkpoint manifest env_steps"
                )
            return evaluation_step
        if saved_step is not None:
            return saved_step
        # Legacy periodic checkpoints use their low-level env step as the folder tag.
        if checkpoint_dir.name.isdecimal():
            return int(checkpoint_dir.name)
        raise ValueError(
            "Checkpoint has no environment-step evidence. Set eval.evaluation_step "
            "(--evaluation-step in scripts/evaluate.py) explicitly for legacy final "
            "or renamed checkpoints; training_state.step is an algorithm counter."
        )

    def _get_buffer_stats(self) -> dict:
        """Get buffer statistics including average predicted progress reward from buffer transitions."""
        stats = {
            "buffer/total_size": len(self.buffer),
        }

        # Add buffer-specific stats if available
        if hasattr(self.buffer, "get_statistics"):
            try:
                buffer_stats = self.buffer.get_statistics()
                for key, value in buffer_stats.items():
                    if isinstance(value, (int, float)):
                        stats[f"buffer/{key}"] = value
            except Exception:
                pass

        # Compute average predicted progress reward and total reward stats from buffer transitions
        # The relabeled_reward is stored in transition.info["relabeled_reward"]
        # The total reward (env_reward + progress) is in transition.reward
        all_transitions = self.buffer.get_all_transitions()
        progress_rewards = []
        total_rewards = []
        env_rewards = []

        for transition in all_transitions:
            # Collect total reward (combined env + progress)
            if transition.reward is not None:
                total_rewards.append(float(transition.reward))

            # Collect progress and env rewards from info if available
            if transition.info is not None:
                relabeled_reward = transition.info.get("relabeled_reward")
                if relabeled_reward is not None:
                    progress_rewards.append(float(relabeled_reward))

                env_reward = transition.info.get("env_reward")
                if env_reward is not None:
                    env_rewards.append(float(env_reward))

        # Log progress reward stats
        if progress_rewards:
            stats["buffer/avg_predicted_progress_reward"] = float(np.mean(progress_rewards))
            stats["buffer/min_predicted_progress_reward"] = float(np.min(progress_rewards))
            stats["buffer/max_predicted_progress_reward"] = float(np.max(progress_rewards))
            stats["buffer/num_progress_rewards"] = len(progress_rewards)

        # Log total reward stats (env + progress combined)
        if total_rewards:
            stats["buffer/avg_total_reward"] = float(np.mean(total_rewards))
            stats["buffer/min_total_reward"] = float(np.min(total_rewards))
            stats["buffer/max_total_reward"] = float(np.max(total_rewards))
            stats["buffer/std_total_reward"] = float(np.std(total_rewards))

        # Log env reward stats
        if env_rewards:
            stats["buffer/avg_env_reward"] = float(np.mean(env_rewards))
            stats["buffer/min_env_reward"] = float(np.min(env_rewards))
            stats["buffer/max_env_reward"] = float(np.max(env_rewards))

        # Log relabeling ratio (% of transitions that have been relabeled)
        if len(all_transitions) > 0:
            relabeled_count = len(progress_rewards)
            total_count = len(all_transitions)
            stats["buffer/relabeling_ratio"] = float(relabeled_count / total_count)
            stats["buffer/num_relabeled"] = relabeled_count
            stats["buffer/num_total"] = total_count

        return stats

    def _save_checkpoint(self, tag, metadata: dict | None = None) -> None:
        """Save algorithm state and log as an artifact if a logger is available."""
        if self.save_dir is None:
            return
        checkpoint_dir = os.path.join(self.save_dir, str(tag))
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.algorithm.save(checkpoint_dir)
        checkpoint_manifest = {
            "schema_version": 1,
            "checkpoint_type": "algorithm_warm_start",
            "resume_supported": False,
            "supported_load_modes": ["warm_start", "evaluate"],
            "env_steps": int(self.total_env_steps),
            "episodes": int(self.total_episodes_completed),
            "algo_step": getattr(self.algorithm, "step_counter", None),
            "n_updates": getattr(self.algorithm, "_n_updates", None),
            "not_restored": ["replay", "runner_counters", "scheduling", "episode_state", "rng"],
            "metadata": metadata or {},
        }
        manifest_path = Path(checkpoint_dir) / "checkpoint_manifest.json"
        manifest_path.write_text(json.dumps(checkpoint_manifest, indent=2) + "\n", encoding="utf-8")

        if self.logger is not None:
            try:
                aliases = ["latest"]
                try:
                    aliases.append(f"rollout-{int(tag)}")
                except Exception:
                    aliases.append(str(tag))
                self.logger.log_artifact(
                    path=checkpoint_dir,
                    name=f"{self.logger.exp_name}-{tag}",
                    type="checkpoint",
                    metadata=metadata or {},
                    aliases=aliases,
                )
            except Exception:
                # Never break training due to artifact failures
                pass
