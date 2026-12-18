# Copyright (c) 2026 Robometer
# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Trusted algorithm warm starts and exact learner snapshots use separate formats."""

import json
import pickle
import random
from types import SimpleNamespace

import numpy as np
import torch

from .replay import sample_indices

COMPONENTS = (
    "actor",
    "critic",
    "critic_target",
    "actor_optimizer",
    "critic_optimizer",
    "ent_coef_optimizer",
    "log_ent_coef",
    "reference_actor",
)


class _LegacyUnpickler(pickle.Unpickler):
    """Old algorithm files pickle entire modules. Only their state dicts are needed."""

    def find_class(self, module, name):
        legacy = (
            module == "roboworld100.applications.in_model_rl.velocity_observation"
            or module.startswith(
                (__package__ + ".modules.", __package__ + ".utils.", __package__ + ".spaces")
            )
        )
        if legacy:
            if name in {
                "MLPActorConfig",
                "MLPCriticConfig",
                "VectorSpec",
                "ObservationSpec",
                "SquashedDiagGaussianDistribution",
            }:
                return SimpleNamespace
            if name in {
                "VelocityFeaturizer",
                "VelocityLinear",
                "ObservationFeaturizer",
                "FlattenFeaturizerWrapper",
                "CriticEnsemble",
                "MLPActor",
                "MLPCritic",
            }:
                return torch.nn.Module
        return super().find_class(module, name)


def save_algorithm(algorithm, directory, raw, episodes, metadata):
    directory.mkdir(parents=True, exist_ok=True)
    for name in COMPONENTS:
        torch.save(getattr(algorithm, name), directory / f"{name}.pt")
    state = dict(
        step=algorithm.step_counter,
        log_ent_coef=algorithm.log_ent_coef.item(),
        n_updates=algorithm._n_updates,
    )
    (directory / "training_state.json").write_text(json.dumps(state))
    manifest = dict(
        schema_version=1,
        checkpoint_type="algorithm_warm_start",
        resume_supported=False,
        supported_load_modes=["warm_start", "evaluate"],
        env_steps=raw,
        episodes=episodes,
        algo_step=algorithm.step_counter,
        n_updates=algorithm._n_updates,
        not_restored=["replay", "runner_counters", "scheduling", "episode_state", "rng"],
        metadata=metadata,
    )
    (directory / "checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_algorithm(algorithm, directory):
    """Load trusted component files into the objects already bound to the optimizers."""
    state = json.loads((directory / "training_state.json").read_text())
    for name in COMPONENTS:
        target = getattr(algorithm, name)
        saved = torch.load(
            directory / f"{name}.pt",
            map_location="cpu",
            weights_only=False,
            pickle_module=SimpleNamespace(Unpickler=_LegacyUnpickler, __name__="pickle"),
        )
        if name == "log_ent_coef":
            target.data.copy_(saved)
        else:
            target.load_state_dict(saved.state_dict())
    algorithm.step_counter = state["step"]
    algorithm._n_updates = int(state["n_updates"])
    algorithm.log_ent_coef.data.fill_(state["log_ent_coef"])


def preview_indices(buffer, count):
    rng = random.Random()
    rng.setstate(random.getstate())
    return sample_indices(len(buffer), count, rng) if buffer else []


def learner_state_dict(cfg, algorithm, physical_steps: int) -> dict:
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
        "old_actor": None,
        "critic": algorithm.critic.state_dict(),
        "critic_target": algorithm.critic_target.state_dict(),
        "actor_optimizer": algorithm.actor_optimizer.state_dict(),
        "critic_optimizer": algorithm.critic_optimizer.state_dict(),
        "ent_coef_optimizer": algorithm.ent_coef_optimizer.state_dict(),
        "log_ent_coef": algorithm.log_ent_coef.detach().cpu(),
        "step_counter": int(algorithm.step_counter),
        "replay": algorithm.buffer.state_dict(),
        "python_random_state": random.getstate(),
        "next_sample_indices": preview_indices(algorithm.buffer, algorithm.batch_size),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "torch_cuda_random_state": torch.cuda.get_rng_state()
        if algorithm.device.type == "cuda"
        else None,
    }


def restore_learner_state(cfg, algorithm, payload: dict) -> int:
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
        raise ValueError("incompatible entropy-replacing actor")
    algorithm.critic.load_state_dict(payload["critic"])
    algorithm.critic_target.load_state_dict(payload["critic_target"])
    algorithm.actor_optimizer.load_state_dict(payload["actor_optimizer"])
    algorithm.critic_optimizer.load_state_dict(payload["critic_optimizer"])
    algorithm.ent_coef_optimizer.load_state_dict(payload["ent_coef_optimizer"])
    algorithm.log_ent_coef.data.copy_(payload["log_ent_coef"].to(algorithm.device))
    algorithm._n_updates = int(payload["sac_updates"])
    algorithm.step_counter = int(payload["step_counter"])
    algorithm.buffer.load_state_dict(payload["replay"])
    random.setstate(payload["python_random_state"])
    np.random.set_state(payload["numpy_random_state"])
    torch.set_rng_state(payload["torch_random_state"].detach().cpu().to(torch.uint8))
    if payload["torch_cuda_random_state"] is not None:
        torch.cuda.set_rng_state(payload["torch_cuda_random_state"].detach().cpu().to(torch.uint8))
    if preview_indices(algorithm.buffer, algorithm.batch_size) != payload.get(
        "next_sample_indices"
    ):
        raise ValueError("restored official replay does not reproduce the next random batch")
    return int(payload["physical_steps"])
