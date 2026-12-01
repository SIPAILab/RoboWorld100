"""Upstream scalar formulas; deterministic episode events for eight collectors."""

import copy
import os
from types import SimpleNamespace


class EpisodeMetrics:
    def __init__(self, ranks=8):
        from roboworld100.applications.in_model_rl.rpl.episode_tracker import EpisodeTracker

        self.tracker = EpisodeTracker(ranks)

    def ingest(self, items, raw):
        for rank, item in enumerate(items):
            info = item["info"]
            env_reward = info.get("env_reward", -1.0)
            self.tracker.add_step(
                rank,
                env_reward,
                dict(
                    env_reward=env_reward,
                    relabeled_reward=info["progress"],
                    success_prob=info["success_probability"],
                    training_reward=item["reward"],
                    success=bool(info["success_once"]),
                ),
                item["done"],
                item["truncated"],
                actual_env_steps=5,
            )
        if self.tracker.total_steps != raw:
            raise ValueError("episode tracker and global physical clock diverged")
        events = []
        for rank, item in enumerate(items):
            if not (item["done"] or item["truncated"]):
                continue
            self.tracker.end_episode(rank)
            metrics = self.tracker.get_metrics()
            # Approved serial completion-event meaning, not the last-eight mean.
            metrics["ep_avg_reward"] = self.tracker.completed_rewards[-1]
            metrics.update(
                robometer_detected=float(item["info"]["success_once"]),
                robometer_success_head_detected=float(item["info"]["success_once"]),
                robometer_terminal_detected=0.0,
            )
            # There is no independent simulator label; do not manufacture one.
            events.append(metrics)
        return events

    def state_dict(self):
        return copy.deepcopy(self.tracker.__dict__)

    def load_state_dict(self, state):
        if set(state) != set(self.tracker.__dict__):
            raise ValueError("incompatible episode tracker state")
        self.tracker.__dict__.update(copy.deepcopy(state))


def buffer_metrics(buffer):
    from roboworld100.applications.in_model_rl.rpl.runners.serial_runner import SerialRunner

    return SerialRunner._get_buffer_stats(SimpleNamespace(buffer=buffer))


def log_reference_kl(logger, algorithm):
    logger.log(algorithm.last_regularization, step=algorithm._n_updates, prefix="online/policy")


def log_continuity_penalty(logger, items, raw):
    value = sum(i["info"]["action_correction_penalty"] for i in items) / len(items)
    metrics = {"action_continuity_penalty": value}
    if "success_bonus" in items[0]["info"]:
        metrics["success_bonus"] = sum(i["info"]["success_bonus"] for i in items) / len(items)
    for key in ("velocity_penalty", "acceleration_penalty", "smoothness_penalty"):
        metrics[key] = sum(i["info"][key] for i in items) / len(items)
    if "velocity_excess_penalty" in items[0]["info"]:
        import numpy as np

        for key in ("velocity_excess_penalty", "acceleration_excess_penalty"):
            metrics[key] = sum(i["info"][key] for i in items) / len(items)
        z = np.asarray([i["info"]["noise"] for i in items])
        metrics.update(
            noise_rms=float(np.sqrt(np.mean(z * z))),
            noise_saturation_fraction=float(np.mean(np.abs(z) > 0.95)),
        )
    logger.log(metrics, step=raw, prefix="train")


class LocalLogger:
    def __init__(self, root):
        from pathlib import Path

        self.root = Path(root)

    def log(self, values, step=None, prefix=None, **kwargs):
        import json

        row = {
            f"{prefix}/{k}" if prefix and not k.startswith(prefix + "/") else k: v
            for k, v in values.items()
        }
        if prefix:
            row[prefix + "/step"] = step
        with (self.root / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def log_hparams(self, values):
        import json

        with (self.root / "metadata.jsonl").open("a") as f:
            f.write(json.dumps(values, default=str) + "\n")

    def finish(self):
        pass


def create_logger(cfg, root, resume):
    if cfg.logging.mode == "local":
        return LocalLogger(root)
    from roboworld100.applications.in_model_rl.rpl.loggers.wandb_logger import WandbLogger

    from .config import algorithm_metadata

    os.environ["WANDB_DISABLE_VIDEOS"] = "1"
    os.environ["WANDB_DISABLE_CODE"] = "true"
    os.environ["WANDB_DISABLE_GIT"] = "true"
    os.environ.pop("WANDB_METRIC_ALLOWLIST", None)
    # Explicit opt-in. Authentication comes only from the logger's standard
    # environment/login mechanism, never from a hard-coded file or account.
    return WandbLogger(
        exp_name=root.name,
        project=cfg.logging.wandb_project,
        entity=cfg.logging.wandb_entity,
        id=root.name,
        log_dir=str(root),
        offline=cfg.logging.mode == "offline",
        resume="must" if resume else "never",
        config=algorithm_metadata(cfg),
    )
