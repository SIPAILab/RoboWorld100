"""Derive motion scales from explicitly selected demonstration episodes only."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .actions import load_quantile_action_stats, select_tianji_action16
from .control import ARM_INDICES, ActionControl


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
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path, allow_pickle=False) as data:
            indices = np.asarray(data["frame_index"])
            actions = np.asarray(data["actions"], np.float32)
            states = np.asarray(data["states"], np.float32)
        if actions.shape[-1] == 30:
            actions = select_tianji_action16(actions)
        if states.shape[-1] == 30:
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
    controller = ActionControl(lower, upper, max_step, fps=10, penalty_weight=0, identity={})
    velocities = []
    accelerations = []
    for initial, commands in trajectories:
        previous = initial.copy()
        pv = np.zeros(14)
        vs = []
        acc = []
        for raw in commands:
            # Project just this command. Extra copies are not included in statistics.
            q = controller.project(np.repeat(raw[None], 5, axis=0), previous)[0][0]
            v = (q[ARM_INDICES].astype(float) - previous[ARM_INDICES]) / 0.1
            acc.append((v - pv) / 0.1)
            vs.append(v)
            previous = q
            pv = v
        velocities.extend(vs)
        accelerations.extend(acc)
    sv = np.maximum(np.percentile(np.abs(velocities), 95, axis=0), np.deg2rad(1.0))
    sa = np.maximum(np.percentile(np.abs(accelerations), 95, axis=0), np.deg2rad(10.0))
    return dict(
        schema="command-motion-v1",
        train_episodes=list(episodes),
        fps=10,
        reset_offset=offset,
        world_stats_sha256=hashlib.sha256(stats.read_bytes()).hexdigest(),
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
    return {"control_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


if __name__ == "__main__":
    from .cli import main

    main(default_mode="calibrate")
