# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Derive training-only motion scales and verify the resulting calibration artifact."""

import json
from pathlib import Path

import numpy as np

from .config import file_hash
from .control import select_tianji_action16
from .reward import command_velocity_and_acceleration, recursive_projection


def load_quantile_action_stats(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the q01/q99 pair from the pinned Cosmos action-stat artifact."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))

    def find_pair(value):
        if isinstance(value, dict):
            if "q01" in value and "q99" in value:
                lower = np.asarray(value["q01"], dtype=np.float32)
                upper = np.asarray(value["q99"], dtype=np.float32)
                if lower.shape == (16,) and upper.shape == (16,):
                    return lower, upper
            for child in value.values():
                pair = find_pair(child)
                if pair is not None:
                    return pair
        return None

    result = find_pair(payload)
    if result is None:
        raise ValueError(f"could not find 16D q01/q99 in {path}")
    lower, upper = result
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(upper <= lower):
        raise ValueError(f"invalid 16D q01/q99 in {path}")
    return lower, upper


def load_calibration(cfg):
    path = Path(cfg.tianji.control.artifact)
    digest = file_hash(path)
    if digest != cfg.assets.control_sha256:
        raise ValueError("calibration digest mismatch")
    data = json.loads(path.read_text())
    if data.get("schema") != "command-motion-v1":
        raise ValueError("unknown calibration schema")
    if data.get("train_episodes") != list(cfg.tianji.train_episodes):
        raise ValueError("calibration split mismatch")
    if data.get("world_stats_sha256") != cfg.assets.world_stats_sha256:
        raise ValueError("world normalization mismatch")
    if data.get("fps") != 10 or data.get("reset_offset") != cfg.tianji.reset_offset:
        raise ValueError("calibration timebase mismatch")
    for key, n in [
        ("q01", 16),
        ("q99", 16),
        ("max_step", 16),
        ("velocity_scale", 14),
        ("acceleration_scale", 14),
    ]:
        a = np.asarray(data[key])
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError("invalid calibration array: " + key)
    if np.any(np.asarray(data["q99"]) <= data["q01"]) or any(
        np.any(np.asarray(data[key]) <= 0)
        for key in ("max_step", "velocity_scale", "acceleration_scale")
    ):
        raise ValueError("invalid calibration bounds or scales")
    return data, digest


def calibrate(source, stats, episodes, offset=25, horizon=240):
    source, stats = Path(source), Path(stats)
    if not episodes or len(set(episodes)) != len(episodes):
        raise ValueError("explicit unique training IDs are required")
    lower, upper = load_quantile_action_stats(stats)
    trajectories = []
    hashes = {}
    deltas = []
    for episode in episodes:
        path = source / f"episode_{episode:03d}.npz"
        hashes[path.name] = file_hash(path)
        with np.load(path, allow_pickle=False) as data:
            indices = np.asarray(data["frame_index"])
            actions = np.asarray(data["actions"], np.float32)
            states = np.asarray(data["states"], np.float32)
        if actions.ndim == 2 and actions.shape[-1] == 30:
            actions = select_tianji_action16(actions)
        if states.ndim == 2 and states.shape[-1] == 30:
            states = select_tianji_action16(states)
        if (
            actions.ndim != 2
            or states.shape != actions.shape
            or actions.shape[1] != 16
            or indices.shape != (len(actions),)
        ):
            raise ValueError("invalid demonstration arrays")
        selected = (indices >= offset) & (indices < offset + horizon)
        q, state, idx = actions[selected], states[selected], indices[selected]
        if not len(q) or not np.array_equal(idx, np.arange(offset, offset + len(q))):
            raise ValueError("missing/noncontiguous reset-frame demonstration")
        if not np.isfinite(q).all() or not np.isfinite(state).all():
            raise ValueError("nonfinite demonstration")
        trajectories.append((state[0], q))
        deltas.append(np.abs(np.diff(np.vstack([state[0], q]), axis=0)))
    max_step = np.maximum(
        np.quantile(np.concatenate(deltas), 0.995, axis=0) * 1.25, np.deg2rad(0.25)
    )
    max_step[[7, 15]] = (upper - lower)[[7, 15]]
    velocities, accelerations = [], []
    for initial, commands in trajectories:
        projected = recursive_projection(
            commands, initial, lower, upper, max_step.astype(np.float32)
        )
        v, a = command_velocity_and_acceleration(projected, initial, np.zeros(14), 0.1)
        velocities.extend(v)
        accelerations.extend(a)
    sv = np.maximum(np.percentile(np.abs(velocities), 95, axis=0), np.deg2rad(1.0))
    sa = np.maximum(np.percentile(np.abs(accelerations), 95, axis=0), np.deg2rad(10.0))
    return dict(
        schema="command-motion-v1",
        train_episodes=list(episodes),
        fps=10,
        reset_offset=offset,
        world_stats_sha256=file_hash(stats),
        q01=lower.tolist(),
        q99=upper.tolist(),
        max_step=max_step.tolist(),
        velocity_scale=sv.tolist(),
        acceleration_scale=sa.tolist(),
        provenance=dict(
            source_hashes=hashes,
            physical_samples=len(velocities),
            max_steps=horizon,
            rate_quantile=0.995,
            rate_margin=1.25,
            scale_quantile=0.95,
            initial_velocity="zero",
            velocity_floor_deg_s=1.0,
            acceleration_floor_deg_s2=10.0,
        ),
    )


def write_calibration(source, stats, train_ids, output):
    if output.exists():
        raise FileExistsError("refusing to overwrite calibration")
    result = calibrate(source, stats, train_ids)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return {"control_sha256": file_hash(output)}


if __name__ == "__main__":
    from .cli import main

    main(default_mode="calibrate")
