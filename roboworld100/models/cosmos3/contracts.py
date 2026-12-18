"""Shared, deterministic dense-window and embodiment contracts (stdlib only)."""

from __future__ import annotations

import math

from ..sampling import (
    CHUNK_LENGTH,
    SEED,
    dense_starts,
    epoch_sample,
    permutation,
    resolution_pair,
    segments_for,
    steps_per_epoch,
    valid_starts,
)

__all__ = [
    "CHUNK_LENGTH",
    "SEED",
    "epoch_sample",
    "permutation",
    "segments_for",
    "valid_starts",
    "canonical_platform",
    "validate_profile",
    "register_flexiv_domain",
    "build_index",
    "build_ego_index",
    "exposure_plan",
    "ego_exposure_plan",
    "segment_window",
    "pad_actions",
    "WORLD_SIZE",
    "PROFILES",
]


WORLD_SIZE = 8
PROFILES = {
    "astribot": ("astribot_full_body_joint", 25, "astribot"),
    "umi": ("umi", 10, "umi"),
    "simulator": ("aloha_bimanual_joint", 14, "aloha"),
    "aloha": ("aloha_bimanual_joint", 14, "aloha"),
    "tianji": ("tianji_bimanual_joint", 16, "tianji"),
    "flexiv": ("flexiv_relative_pose16", 16, "flexiv"),
    "das_finger": ("das_gripper_bimanual", 20, "robomind-franka-dual"),
    "das_gripper": ("das_gripper_bimanual", 20, "robomind-franka-dual"),
    "das_ego": ("das_ego_57d", 57, "das_ego"),
}


def canonical_platform(value):
    value = str(value).strip().lower().replace("-", "_")
    return {
        "simulation": "simulator",
        "umi_single": "umi",
        "finger": "das_finger",
        "gripper": "das_gripper",
        "ego": "das_ego",
        "das_gripper_dual": "das_gripper",
        "genrobot_das_gripper_dual": "das_gripper",
    }.get(value, value)


def validate_profile(task):
    platform = canonical_platform(task["platform"])
    if platform not in PROFILES:
        raise ValueError(f"unsupported platform {platform}")
    spec, width, domain = PROFILES[platform]
    if task["action_spec"] != spec or int(task["action_dim"]) != width:
        raise ValueError(
            f"{platform} requires {spec}/{width}D, got {task['action_spec']}/{task['action_dim']}"
        )
    if task["domain_name"] != domain:
        raise ValueError(f"{platform} requires domain {domain}, got {task['domain_name']}")
    fps = float(task["fps"])
    if not math.isfinite(fps) or fps <= 0 or fps != int(fps):
        raise ValueError("Cosmos conditioning FPS must be a positive integer")
    h, w = resolution_pair(task["resolution"])
    resolution = f"h{h}w{w}"
    return {
        "platform": platform,
        "action_spec": spec,
        "action_dim": width,
        "domain_name": domain,
        "fps": fps,
        "resolution": resolution,
    }


def register_flexiv_domain(ids, widths):
    if any(name != "flexiv" and value == 24 for name, value in ids.items()):
        raise ValueError("domain 24 is already occupied; refusing Flexiv alias")
    if ids.get("flexiv", 24) != 24 or widths.get("flexiv", 16) != 16:
        raise ValueError("existing Flexiv domain mapping is incompatible")
    ids["flexiv"] = 24
    widths["flexiv"] = 16


def _starts(episode):
    return dense_starts(episode["frames"])


def _index(tasks, starts):
    index = [
        (task_i, episode_i, start)
        for task_i, task in enumerate(tasks)
        for episode_i, episode in enumerate(task["splits"]["training"])
        for start in starts(episode)
    ]
    if not index:
        raise ValueError("empty training window index")
    return index


def build_index(tasks):
    return _index(tasks, _starts)


def build_ego_index(tasks):
    return _index(tasks, valid_starts)


def _plan(tasks, world, epochs, starts):
    counts = {
        task["task_id"]: sum(len(starts(ep)) for ep in task["splits"]["training"]) for task in tasks
    }
    if (
        len(counts) != len(tasks)
        or not counts
        or not all(counts.values())
        or type(epochs) is not int
        or epochs < 1
    ):
        raise ValueError("expected unique tasks, valid training windows and positive epochs")
    total = sum(counts.values())
    steps = steps_per_epoch(total, world)
    return {
        "seed": SEED,
        "chunk_length": CHUNK_LENGTH,
        "epochs": epochs,
        "world_size": world,
        "microbatch": 1,
        "grad_accum": 1,
        "unique_windows_per_task": counts,
        "unique_windows_per_epoch": total,
        "steps_per_epoch": steps,
        "max_iter": steps * epochs,
        "zero_weight_tail_slots_per_epoch": steps * world - total,
        "effective_window_exposures": total * epochs,
        "tail_loss_weight": "world/valid_count on valid ranks; zero on padding ranks",
        "canonical_order": "manifest task order, training episode order, ascending start",
    }


def exposure_plan(tasks, world=WORLD_SIZE, epochs=5):
    return _plan(tasks, world, epochs, _starts)


def ego_exposure_plan(tasks, world=WORLD_SIZE, epochs=5):
    plan = _plan(tasks, world, epochs, valid_starts)
    plan.update(
        training_short_segments_excluded=sum(
            int(segment["frames"]) <= CHUNK_LENGTH
            for task in tasks
            for episode in task["splits"]["training"]
            for segment in episode["segments"]
        ),
        training_sources_preserved=sum(len(t["splits"]["training"]) for t in tasks),
        canonical_order="manifest task/episode order then valid_start_indices32",
        discontinuity_policy="no training window crosses a valid reconstruction segment boundary",
    )
    return plan


def segment_window(videos, actions, raw_start, segment, action_dim):
    import numpy as np

    begin, end = int(segment["start"]), int(segment["end_exclusive"])
    if not begin <= raw_start < end:
        raise ValueError("requested window start is outside its Ego segment")
    video_indices = np.minimum(raw_start + np.arange(33), end - 1)
    video = np.array(videos[video_indices], copy=True)
    if end - begin > 1:
        action_indices = np.minimum(raw_start + np.arange(32), end - 2)
        action = np.array(actions[action_indices], dtype=np.float32, copy=True)
    else:
        action = np.zeros((32, action_dim), dtype=np.float32)
    return video, action


def pad_actions(actions):
    """Right-pad the native action coordinates and return their validity mask."""
    import numpy as np

    raw = np.asarray(actions, dtype=np.float32)
    if raw.ndim != 2 or not 0 < raw.shape[1] <= 64 or not np.isfinite(raw).all():
        raise ValueError("expected finite actions with 1 to 64 columns")
    return np.pad(raw, ((0, 0), (0, 64 - raw.shape[1]))), np.arange(64) < raw.shape[1]
