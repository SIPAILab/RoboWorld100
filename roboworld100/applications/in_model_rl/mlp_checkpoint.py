from __future__ import annotations

import os
import random
import shutil
from pathlib import Path
from typing import Any
from typing import Any as TianjiConfig

import numpy as np


def _stack_replay(buffer) -> dict[str, Any]:
    # Preserve physical ring slots, not insertion order.  For a full buffer,
    # get_all_transitions() rotates the list around ``_write_pos``; restoring
    # that rotated list and then reinstating the old write position would map
    # the same sampled indices to different transitions.  The official sampler
    # draws physical buffer indices, so exact resume requires the physical
    # layout as well as the write cursor.
    transitions = list(buffer.buffer[: int(buffer._size)])
    if not transitions:
        return {"size": 0, "transitions": None}
    return {
        "size": len(transitions),
        "write_pos": int(buffer._write_pos),
        "state": np.stack([item.obs["state"] for item in transitions]).astype(np.float32),
        "dino": np.stack([item.obs["dino_embedding"] for item in transitions]).astype(np.float32),
        "previous_velocity": np.stack(
            [item.obs["previous_velocity"] for item in transitions]
        ).astype(np.float32),
        "action": np.stack([item.action for item in transitions]).astype(np.float32),
        "reward": np.asarray([item.reward for item in transitions], dtype=np.float64),
        "next_state": np.stack([item.next_obs["state"] for item in transitions]).astype(np.float32),
        "next_dino": np.stack([item.next_obs["dino_embedding"] for item in transitions]).astype(
            np.float32
        ),
        "next_previous_velocity": np.stack(
            [item.next_obs["previous_velocity"] for item in transitions]
        ).astype(np.float32),
        "done": np.asarray([item.done for item in transitions], dtype=np.bool_),
        "truncated": np.asarray([item.truncated for item in transitions], dtype=np.bool_),
        "episode_id": [item.episode_id for item in transitions],
        "step_in_episode": np.asarray(
            [item.step_in_episode for item in transitions], dtype=np.int32
        ),
        "timestamp": [item.timestamp for item in transitions],
        "info": [item.info for item in transitions],
    }


def _restore_replay(buffer, payload: dict[str, Any]) -> None:
    buffer.clear()
    count = int(payload["size"])
    if count == 0:
        return
    if count > buffer.capacity or payload["state"].shape != (count, 16):
        raise ValueError("invalid official replay snapshot")
    for key in ("previous_velocity", "next_previous_velocity"):
        if (
            key not in payload
            or payload[key].shape != (count, 14)
            or not np.isfinite(payload[key]).all()
        ):
            raise ValueError("missing/invalid velocity replay history")
    for index in range(count):
        buffer.add(
            obs={
                "state": payload["state"][index],
                "dino_embedding": payload["dino"][index],
                "previous_velocity": payload["previous_velocity"][index],
            },
            action=payload["action"][index],
            reward=float(payload["reward"][index]),
            next_obs={
                "state": payload["next_state"][index],
                "dino_embedding": payload["next_dino"][index],
                "previous_velocity": payload["next_previous_velocity"][index],
            },
            done=bool(payload["done"][index]),
            truncated=bool(payload["truncated"][index]),
            episode_id=payload["episode_id"][index],
            step_in_episode=int(payload["step_in_episode"][index]),
            timestamp=payload["timestamp"][index],
        )
        buffer.buffer[index].info = payload["info"][index]
    write_pos = int(payload["write_pos"])
    if not 0 <= write_pos < buffer.capacity:
        raise ValueError("invalid official replay write position")
    if count < buffer.capacity and write_pos != count:
        raise ValueError("non-full official replay has an inconsistent write position")
    buffer._write_pos = write_pos


def learner_state_dict(cfg: TianjiConfig, algorithm, physical_steps: int) -> dict[str, Any]:
    import torch

    python_state = random.getstate()
    next_sample_indices = algorithm.buffer.sample_indices(algorithm.batch_size)
    random.setstate(python_state)
    return {
        "checkpoint_compatibility_id": cfg.official_contract.checkpoint_compatibility_id,
        "contract_sha256": cfg.contract_sha256,
        "physical_steps": int(physical_steps),
        "sac_updates": int(algorithm._n_updates),
        "actor": algorithm.actor.state_dict(),
        "reference_actor": algorithm.reference_actor.state_dict(),
        "reference_sha256": algorithm.reference_fingerprint(),
        "reference_kl_beta": algorithm.reference_kl_beta,
        "kl_controller": algorithm.controller_state_dict(),
        "old_actor": (
            algorithm.old_actor.state_dict()
            if getattr(algorithm, "old_actor", None) is not None
            else None
        ),
        "critic": algorithm.critic.state_dict(),
        "critic_target": algorithm.critic_target.state_dict(),
        "actor_optimizer": algorithm.actor_optimizer.state_dict(),
        "critic_optimizer": algorithm.critic_optimizer.state_dict(),
        "ent_coef_optimizer": algorithm.ent_coef_optimizer.state_dict(),
        "log_ent_coef": algorithm.log_ent_coef.detach().cpu(),
        "step_counter": int(algorithm.step_counter),
        "replay": _stack_replay(algorithm.buffer),
        "python_random_state": python_state,
        "next_sample_indices": next_sample_indices,
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "torch_cuda_random_state": torch.cuda.get_rng_state()
        if algorithm.device.type == "cuda"
        else None,
    }


def restore_learner_state(cfg: TianjiConfig, algorithm, payload: dict[str, Any]) -> int:
    import torch

    if (
        payload.get("checkpoint_compatibility_id")
        != cfg.official_contract.checkpoint_compatibility_id
        or payload.get("contract_sha256") != cfg.contract_sha256
    ):
        raise ValueError("old RLinf/DSRL or incompatible SAC checkpoint was rejected")
    if "kl_controller" not in payload or "reference_actor" not in payload:
        raise ValueError("missing/incompatible frozen KL reference")
    if algorithm.controller_config.get("reference") == "startup_nearzero_gaussian":
        if payload.get("reference_sha256") != algorithm.reference_fingerprint():
            raise ValueError("near-zero reference differs from seeded startup")
    algorithm.load_controller_state_dict(payload["kl_controller"])
    if payload["reference_kl_beta"] != algorithm.reference_kl_beta:
        raise ValueError("inconsistent beta snapshot")
    algorithm.reference_actor.load_state_dict(payload["reference_actor"])
    if (
        payload.get("reference_sha256")
        and payload["reference_sha256"] != algorithm.reference_fingerprint()
    ):
        raise ValueError("frozen reference hash mismatch")
    algorithm.reference_actor.eval().requires_grad_(False)
    algorithm.actor.load_state_dict(payload["actor"])
    if payload["old_actor"] is not None:
        if getattr(algorithm, "old_actor", None) is None:
            raise ValueError("snapshot KL actor is incompatible with the configured SAC")
        algorithm.old_actor.load_state_dict(payload["old_actor"])
    algorithm.critic.load_state_dict(payload["critic"])
    algorithm.critic_target.load_state_dict(payload["critic_target"])
    algorithm.actor_optimizer.load_state_dict(payload["actor_optimizer"])
    algorithm.critic_optimizer.load_state_dict(payload["critic_optimizer"])
    algorithm.ent_coef_optimizer.load_state_dict(payload["ent_coef_optimizer"])
    algorithm.log_ent_coef.data.copy_(payload["log_ent_coef"].to(algorithm.device))
    algorithm._n_updates = int(payload["sac_updates"])
    algorithm.step_counter = int(payload["step_counter"])
    _restore_replay(algorithm.buffer, payload["replay"])
    random.setstate(payload["python_random_state"])
    np.random.set_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_random_state"].detach().cpu().to(torch.uint8))
    if payload["torch_cuda_random_state"] is not None:
        torch.cuda.set_rng_state(payload["torch_cuda_random_state"].detach().cpu().to(torch.uint8))
    preview_state = random.getstate()
    actual_next_indices = algorithm.buffer.sample_indices(algorithm.batch_size)
    random.setstate(preview_state)
    if actual_next_indices != payload.get("next_sample_indices"):
        raise ValueError("restored official replay does not reproduce the next random batch")
    return int(payload["physical_steps"])


def atomically_publish_latest(stage: Path, latest: Path) -> None:
    """Publish one complete snapshot while retaining at most one predecessor briefly."""

    if not (stage / "COMPLETE").is_file():
        raise RuntimeError("refusing to publish an incomplete learner snapshot")
    previous = latest.with_name(latest.name + ".previous")
    if previous.exists():
        shutil.rmtree(previous)
    if latest.exists():
        os.replace(latest, previous)
    os.replace(stage, latest)
    if previous.exists():
        shutil.rmtree(previous)
