# Copyright (c) 2026 Robometer
# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
# Copyright (c) Meta Platforms, Inc. and affiliates.
# The W&B logger is licensed under the MIT license in LICENSES/RoboMeter-Policy-Learning-MIT.txt.
"""Per-rank episode accounting, replay statistics and optional experiment logging."""

import atexit
import copy
import json
import math
import os
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np

from ..config import algorithm_metadata


class EpisodeMetrics:
    """Retain the original episode tracker fields in full snapshots."""

    def __init__(self, ranks=8):
        self.num_envs = ranks
        self.total_steps = 0
        self.episodes_collected = [0] * ranks
        self.current_rewards = [0.0] * ranks
        self.current_successes = [False] * ranks
        self.current_training_rewards = [0.0] * ranks
        self.completed_rewards = []
        self.completed_successes = []
        self.completed_training_rewards = []
        self.env_rewards = []
        self.progress_rewards = []
        self.success_probs = []

    def state_dict(self):
        return copy.deepcopy(vars(self))

    def load_state_dict(self, state):
        if state.keys() != vars(self).keys():
            raise ValueError("incompatible episode tracker state")
        vars(self).update(copy.deepcopy(state))

    def ingest(self, items, raw):
        # Account for every rank's step before emitting completion events in rank order.
        for rank, item in enumerate(items):
            info = item["info"]
            env_reward = info.get("env_reward", -1.0)
            self.current_rewards[rank] += env_reward
            self.current_training_rewards[rank] += float(item["reward"])
            self.env_rewards.append(float(env_reward))
            self.progress_rewards.append(float(info["progress"]))
            self.success_probs.append(float(info["success_probability"]))
            self.total_steps += 5
        if self.total_steps != raw:
            raise ValueError("episode tracker and global physical clock diverged")
        events = []
        for rank, item in enumerate(items):
            if item["done"] or item["truncated"]:
                success = bool(item["info"]["success_once"])
                self.completed_rewards.append(self.current_rewards[rank])
                self.completed_training_rewards.append(self.current_training_rewards[rank])
                self.completed_successes.append(success)
                self.current_rewards[rank] = self.current_training_rewards[rank] = 0.0
                self.current_successes[rank] = False
                self.episodes_collected[rank] += 1
                events.append(self._metrics(success))
        return events

    def _metrics(self, success):
        recent = slice(-self.num_envs, None)
        metrics = dict(
            ep_avg_reward=self.completed_rewards[-1],
            ep_min_reward=np.min(self.completed_rewards[recent]),
            ep_max_reward=np.max(self.completed_rewards[recent]),
            success_rate=np.mean(self.completed_successes[recent]),
            ep_overall_success_rate=np.mean(self.completed_successes),
            ep_overall_reward=np.mean(self.completed_rewards),
            ep_avg_training_reward=np.mean(self.completed_training_rewards[recent]),
            ep_overall_training_reward=np.mean(self.completed_training_rewards),
            num_episodes=len(self.completed_rewards),
            total_steps=self.total_steps,
            robometer_detected=float(success),
            robometer_success_head_detected=float(success),
            robometer_terminal_detected=0.0,
        )
        for key, values in (
            ("env_reward", self.env_rewards),
            ("progress_reward", self.progress_rewards),
            ("success_prob", self.success_probs),
        ):
            metrics[f"ep_avg_{key}"] = np.mean(values)
            metrics[f"ep_min_{key}"] = np.min(values)
            metrics[f"ep_max_{key}"] = np.max(values)
        return metrics


def buffer_metrics(buffer):
    pos = buffer._write_pos
    rows = buffer.buffer[pos:] + buffer.buffer[:pos]
    stats = {"buffer/total_size": len(rows)}
    if not rows:
        return stats
    total = [float(row.reward) for row in rows]
    progress = [
        float(row.info["relabeled_reward"])
        for row in rows
        if row.info and row.info.get("relabeled_reward") is not None
    ]
    env = [
        float(row.info["env_reward"])
        for row in rows
        if row.info and row.info.get("env_reward") is not None
    ]
    for name, values in (
        ("predicted_progress_reward", progress),
        ("total_reward", total),
        ("env_reward", env),
    ):
        if values:
            stats[f"buffer/avg_{name}"] = float(np.mean(values))
            stats[f"buffer/min_{name}"] = float(np.min(values))
            stats[f"buffer/max_{name}"] = float(np.max(values))
    if progress:
        stats["buffer/num_progress_rewards"] = len(progress)
    stats["buffer/std_total_reward"] = float(np.std(total))
    stats["buffer/relabeling_ratio"] = len(progress) / len(rows)
    stats["buffer/num_relabeled"] = len(progress)
    stats["buffer/num_total"] = len(rows)
    return stats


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
        for key in ("velocity_excess_penalty", "acceleration_excess_penalty"):
            metrics[key] = sum(i["info"][key] for i in items) / len(items)
        z = np.asarray([i["info"]["noise"] for i in items])
        metrics.update(
            noise_rms=float(np.sqrt(np.mean(z * z))),
            noise_saturation_fraction=float(np.mean(np.abs(z) > 0.95)),
        )
    logger.log(metrics, step=raw, prefix="train")


def _metrics(values, step, prefix):
    row = {
        f"{prefix}/{k}" if prefix and not k.startswith(prefix + "/") else k: v
        for k, v in values.items()
    }
    if step is not None:
        row[f"{prefix}/step" if prefix else "step"] = step
    return row


class LocalLogger:
    def __init__(self, root):
        self.root = Path(root)

    def log(self, values, step=None, prefix=None):
        with (self.root / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(_metrics(values, step, prefix), default=str) + "\n")

    def log_hparams(self, values):
        with (self.root / "metadata.jsonl").open("a") as f:
            f.write(json.dumps(values, default=str) + "\n")

    def finish(self):
        pass


class WandbLogger:
    def __init__(self, cfg, root, resume):
        os.environ.update(
            WANDB_DISABLE_VIDEOS="1", WANDB_DISABLE_CODE="true", WANDB_DISABLE_GIT="true"
        )
        os.environ.pop("WANDB_METRIC_ALLOWLIST", None)
        import wandb

        self.wandb = wandb
        if cfg.logging.mode == "offline":
            os.environ["WANDB_MODE"] = "dryrun"
        entity = cfg.logging.wandb_entity
        self.run = wandb.init(
            dir=str(root),
            id=root.name,
            project=cfg.logging.wandb_project,
            resume="must" if resume else "never",
            config=algorithm_metadata(cfg),
            **({"entity": entity} if entity is not None else {}),
        )

    def log(self, values, step=None, prefix=None):
        self.run.log(_metrics(values, step, prefix))

    def log_hparams(self, values):
        self.run.config.update(values, allow_val_change=True)

    def finish(self):
        try:
            self.run.finish()
        except Exception:
            with suppress(Exception):
                self.wandb.finish()


def create_logger(cfg, root, resume):
    return LocalLogger(root) if cfg.logging.mode == "local" else WandbLogger(cfg, root, resume)


_BUFFER_LOCK = threading.Lock()
_BUFFERS: dict[str, list[str]] = {}
_LAST_FLUSH: dict[str, float] = {}
_FLUSH_RECORDS = 256
_FLUSH_SECONDS = 1.0


def _flush_destination(destination: str) -> None:
    rows = _BUFFERS.get(destination, [])
    if not rows:
        return
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.writelines(rows)
    rows.clear()
    _LAST_FLUSH[destination] = time.monotonic()


def flush_telemetry() -> None:
    with _BUFFER_LOCK:
        for destination in list(_BUFFERS):
            _flush_destination(destination)


atexit.register(flush_telemetry)


def record_measurement(component: str, value: float, *, unit: str, **fields: Any) -> None:
    """Append one process-local measurement when telemetry is configured."""
    destination = os.environ.get("WORLD_RL_TELEMETRY_FILE", "").strip()
    if not destination:
        directory = os.environ.get("WORLD_RL_TELEMETRY_DIR", "").strip()
        if directory:
            destination = str(Path(directory) / f"process_{os.getpid()}.jsonl")
    value = float(value)
    if not destination or not math.isfinite(value) or value < 0:
        return
    payload = {
        "time_ns": time.time_ns(),
        "component": str(component),
        "value": value,
        "unit": str(unit),
        **fields,
    }
    row = json.dumps(payload, separators=(",", ":"), default=str) + "\n"
    now = time.monotonic()
    with _BUFFER_LOCK:
        rows = _BUFFERS.setdefault(destination, [])
        rows.append(row)
        last_flush = _LAST_FLUSH.setdefault(destination, now)
        if len(rows) >= _FLUSH_RECORDS or now - last_flush >= _FLUSH_SECONDS:
            _flush_destination(destination)


def record_timing(component: str, seconds: float, **fields: Any) -> None:
    record_measurement(component, seconds, unit="seconds", **fields)


def log_round(root, raw, algorithm, items, metrics, regularization_rows, seconds, learn_seconds):
    """Keep detailed timings and collector diagnostics local to the run."""
    infos = [item["info"] for item in items]
    clocks = ("pi05_seconds", "cosmos_seconds", "world_seconds", "reward_seconds")
    control_keys = [
        "action_correction_cost",
        "action_correction_penalty",
        "action_corrected_fraction",
        "action_max_step_rad",
        "task_reward",
        "training_reward",
        "velocity_cost",
        "acceleration_cost",
        "velocity_penalty",
        "acceleration_penalty",
        "smoothness_penalty",
    ]
    if "velocity_excess_penalty" in infos[0]:
        control_keys.extend(
            (
                "velocity_excess_cost",
                "acceleration_excess_cost",
                "velocity_excess_penalty",
                "acceleration_excess_penalty",
                "noise",
            )
        )
    if "success_bonus" in infos[0]:
        control_keys.extend(("env_reward", "success_bonus"))

    def per_rank(keys):
        return [dict(rank=r, **{k: info[k] for k in keys}) for r, info in enumerate(infos)]

    row = dict(
        raw=raw,
        transitions=len(algorithm.buffer),
        updates=algorithm._n_updates,
        round_seconds=seconds,
        update_8_seconds=learn_seconds,
        **{key: float(max(info[key] for info in infos)) for key in clocks},
        regularization=regularization_rows,
        kl_controller=algorithm.controller_state_dict(),
        action_control=per_rank(control_keys),
        collectors=per_rank(
            ("episode_index", "chunk_index", "raw_steps", *clocks, "total_seconds")
        ),
        sac_update_timings=[
            dict(
                update=algorithm._n_updates - len(metrics) + j + 1,
                **{
                    k: float(v)
                    for k, v in m.items()
                    if k.startswith("time_") or k == "train_step_total_time_s"
                },
            )
            for j, m in enumerate(metrics)
        ],
    )
    with (root / "rounds.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps({"event": "round", **row}), flush=True)
