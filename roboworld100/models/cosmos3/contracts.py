"""Shared, deterministic dense-window and embodiment contracts (stdlib only)."""

from __future__ import annotations

import functools
import math
import random

SEED = 20260920
CHUNK_LENGTH = 32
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
    resolution = task["resolution"]
    if isinstance(resolution, (tuple, list)) and len(resolution) == 2:
        h, w = map(int, resolution)
        if min(h, w) <= 0:
            raise ValueError("resolution must be positive")
        resolution = f"h{h}w{w}"
    if not isinstance(resolution, str) or not resolution.startswith("h") or "w" not in resolution:
        raise ValueError(f"invalid resolution {resolution}")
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


def build_index(tasks):
    index = []
    for task_i, task in enumerate(tasks):
        for episode_i, episode in enumerate(task["splits"]["training"]):
            frames = int(episode["frames"])
            if frames <= CHUNK_LENGTH:
                raise ValueError(f"episode {episode['episode_id']} has no 32-transition window")
            index.extend((task_i, episode_i, start) for start in range(frames - CHUNK_LENGTH))
    if not index:
        raise ValueError("empty training window index")
    return index


@functools.lru_cache(maxsize=2)
def permutation(count, epoch, seed):
    order = list(range(count))
    random.Random(seed + epoch).shuffle(order)
    return order


def epoch_sample(count, step, rank, world, seed=SEED):
    """One-based optimizer step -> window and tail-unbiased loss weight."""
    if count < 1 or step < 1 or world < 1 or not 0 <= rank < world:
        raise ValueError("invalid count/step/rank/world")
    steps = math.ceil(count / world)
    epoch, batch = divmod(step - 1, steps)
    position = batch * world + rank
    valid = min(world, count - batch * world)
    weight = world / valid if position < count else 0.0
    return permutation(count, epoch, seed)[position % count], weight


def exposure_plan(tasks, world=WORLD_SIZE, epochs=5):
    counts = {
        task["task_id"]: sum(int(ep["frames"]) - CHUNK_LENGTH for ep in task["splits"]["training"])
        for task in tasks
    }
    total = sum(counts.values())
    if total < 1 or any(value < 1 for value in counts.values()):
        raise ValueError("training requires nonempty valid windows per task")
    steps = math.ceil(total / world)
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


def segments_for(episode):
    segments = episode.get("segments")
    if not segments:
        raise ValueError("Ego episode requires explicit reconstruction segments")
    cursor = 0
    for segment in segments:
        start, end = int(segment["start"]), int(segment["end_exclusive"])
        if start != cursor or end <= start or int(segment["frames"]) != end - start:
            raise ValueError(
                "Ego segments must exactly cover concatenated exported frames in order"
            )
        for key in ("source_indices", "source_timestamps_ns"):
            if len(segment[key]) != end - start:
                raise ValueError(f"Ego segment {key} length mismatch")
        cursor = end
    if cursor != int(episode["frames"]):
        raise ValueError("Ego segments do not cover all exported frames")
    return segments


def valid_starts(episode):
    expected = [
        start
        for segment in segments_for(episode)
        for start in range(int(segment["start"]), int(segment["end_exclusive"]) - 32)
    ]
    actual = list(map(int, episode["valid_start_indices32"]))
    if actual != expected or int(episode["valid_windows32"]) != len(expected):
        raise ValueError(
            "Ego valid_start_indices32 must enumerate every and only within-segment dense window"
        )
    return actual


def build_ego_index(tasks):
    result = []
    for task_i, task in enumerate(tasks):
        for episode_i, episode in enumerate(task["splits"]["training"]):
            result.extend((task_i, episode_i, start) for start in valid_starts(episode))
    if not result:
        raise ValueError("Ego training has zero valid within-segment windows")
    return result


def ego_exposure_plan(tasks, world=8, epochs=5):
    counts = {
        task["task_id"]: sum(len(valid_starts(ep)) for ep in task["splits"]["training"])
        for task in tasks
    }
    total = sum(counts.values())
    if any(value == 0 for value in counts.values()):
        raise ValueError("each Ego task requires valid training windows")
    steps = math.ceil(total / world)
    short = sum(
        int(segment["frames"]) < 33
        for task in tasks
        for episode in task["splits"]["training"]
        for segment in segments_for(episode)
    )
    return {
        "seed": SEED,
        "chunk_length": 32,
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
        "training_short_segments_excluded": short,
        "training_sources_preserved": sum(len(t["splits"]["training"]) for t in tasks),
        "tail_loss_weight": "world/valid_count on valid ranks; zero on padding ranks",
        "canonical_order": "manifest task/episode order then valid_start_indices32",
        "discontinuity_policy": "no training window crosses a valid reconstruction segment boundary",
    }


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
