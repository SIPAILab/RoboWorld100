# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Public entry points for Tianji latent-noise training and its services."""

import importlib
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from roboworld100.applications.pi05 import load_pi05_api

from .config import ARMS, DEFAULT_RECIPE, TASKS, DSRLConfig, file_hash, load_recipe


class LatentNoisePolicy(ABC):
    @abstractmethod
    def sample(self, observation, *, deterministic=False):
        """Return bounded noise, log probability, pre-tanh mean and std."""


class InModelRLTrainer:
    """One live recipe identifies a task, its frozen assets and its world model."""

    def __init__(
        self, config=DEFAULT_RECIPE, environment=None, frozen_generator=None, score_prefix=None
    ):
        self.config = config
        self.recipe_path = DEFAULT_RECIPE
        self.summary = DSRLConfig()
        if isinstance(config, DSRLConfig):
            self.summary = DSRLConfig.from_mapping(asdict(config))
        else:
            path = Path(config)
            values = yaml.safe_load(path.read_text())
            if "hyperparameters" in values:
                if tuple(values["tasks"]) != TASKS or tuple(values["simulator_arms"]) != ARMS:
                    raise ValueError("Expected all Table 21 tasks and simulator arms")
                self.summary = DSRLConfig.from_mapping(values["hyperparameters"])
            else:
                self.recipe_path = path
        self.environment = environment
        self.frozen_generator = frozen_generator
        self.score_prefix = score_prefix

    def describe(self, task=None, simulator_arm=None):
        from omegaconf import OmegaConf

        from .config import load_experiment_config

        cfg = load_experiment_config(self.recipe_path)
        missing = sorted(OmegaConf.missing_keys(cfg))
        if not missing:
            cfg = load_recipe(self.recipe_path)
        self._check_selection(cfg, task, simulator_arm)
        return dict(
            tasks=TASKS,
            simulator_arms=ARMS,
            task=task,
            simulator_arm=simulator_arm,
            hyperparameters=asdict(self.summary),
            recipe=str(self.recipe_path),
            required_fields=missing,
            runtime_config=OmegaConf.to_container(cfg, resolve=True),
        )

    @staticmethod
    def _check_selection(cfg, task, simulator_arm):
        for key, value, allowed in (("task", task, TASKS), ("simulator_arm", simulator_arm, ARMS)):
            if value is not None and value not in allowed:
                raise ValueError(f"Unknown {key}: {value}")
            configured = cfg.get("experiment", {}).get(key)
            if configured is not None and configured not in allowed:
                raise ValueError(f"Invalid recipe experiment.{key}: {configured}")
            if configured and value and configured != value:
                raise ValueError(f"Selected {key} {value} conflicts with recipe {configured}")

    def train(self, task=None, simulator_arm=None, output_dir=None, *, dry_run=False, **options):
        if dry_run:
            return self.describe(task, simulator_arm)
        cfg = load_recipe(self.recipe_path)
        self._check_selection(cfg, task, simulator_arm)
        selection = cfg.get("experiment", {})
        cfg.experiment = {
            **selection,
            **{
                key: value
                for key, value in (("task", task), ("simulator_arm", simulator_arm))
                if value is not None
            },
        }
        if output_dir is None:
            raise ValueError("Provide an output directory for training or evaluation")
        from .train import run

        return run(
            cfg,
            Path(output_dir),
            base=(simulator_arm or selection.get("simulator_arm")) == "base",
            environment=self.environment,
            frozen_generator=self.frozen_generator,
            score_prefix=self.score_prefix,
            **options,
        )

    def preflight(self, *, imports_only=False):
        if imports_only:
            return check_imports()
        return validate(load_recipe(self.recipe_path))

    def world_worker(self, factory, rank, run_id):
        from .world_worker import serve

        return serve(load_recipe(self.recipe_path), factory, rank, run_id)


def validate(cfg):
    for directory, key in [
        (cfg.dsrl.pi05_checkpoint, "pi05_sha256"),
        (cfg.model.dinov2_model, "dino_sha256"),
    ]:
        path = Path(directory) / "model.safetensors"
        if file_hash(path) != cfg.assets[key]:
            raise ValueError(f"{key} mismatch")
    from .control import ActionControl
    from .resets import ResetProvider

    provider = ResetProvider(cfg)

    control = ActionControl.from_config(cfg)
    for episode in list(cfg.tianji.train_episodes) + list(cfg.tianji.eval_episodes):
        reset = provider.load(episode)
        control.project(np.repeat(reset.state[None], 5, axis=0), reset.state)
    if not Path(cfg.tianji.paths.tokenizer).is_dir():
        raise FileNotFoundError("tokenizer directory missing")
    return dict(resets_checked=len(provider.allowed), asset_hashes_verified=True)


def use_robometer_checkout():
    """Make the manifest checkout importable in the current client process."""
    import os
    import sys

    root = os.environ.get("ROBOWORLD100_THIRD_PARTY_ROOT")
    if root is None:
        return
    checkout = (Path(root) / "robometer").resolve()
    if not (checkout / "robometer").is_dir():
        raise FileNotFoundError(f"Missing external RoboMeter checkout at {checkout}")
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))


def check_imports():
    use_robometer_checkout()
    for name in (
        "roboworld100.applications.in_model_rl.train",
        "roboworld100.applications.in_model_rl.rpl.sac",
        "robometer.evals.eval_utils",
    ):
        importlib.import_module(name)
    load_pi05_api()
    return {"runtime_imports": "ok"}
