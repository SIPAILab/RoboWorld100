# Copyright (c) 2026 Robometer
# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""One execute-five collector, including the episode-local success detector."""

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np

from .calibration import load_calibration
from .control import ActionControl, Smoothness
from .resets import wrist_pair
from .reward import ARM_INDICES, compute_step_reward
from .world_worker import AtomicNpzWorldClient


@dataclass
class ConsecutiveDetector:
    threshold: float = 0.92578125
    required: int = 2
    minimum_raw_step: int = 25
    streak: int = 0
    last_raw: int = 0
    last_probability: float = 0.0
    fired: bool = False

    def __post_init__(self):
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("invalid threshold")
        if type(self.required) is not int or self.required < 1 or self.minimum_raw_step < 0:
            raise ValueError("invalid detector window")

    def update(self, probability, raw):
        probability = float(probability)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("invalid probability")
        if type(raw) is not int or raw != self.last_raw + 5:
            raise ValueError("expected a new execute-five chunk")
        self.last_raw, self.last_probability = raw, probability
        self.streak = (
            self.streak + 1 if raw >= self.minimum_raw_step and probability > self.threshold else 0
        )
        detected = self.streak >= self.required
        self.fired = self.fired or detected
        return detected

    def state_dict(self):
        return asdict(self)

    @classmethod
    def from_state(cls, state):
        obj = cls(**state)
        if obj.last_raw < 0 or obj.last_raw % 5 or not 0 <= obj.streak <= obj.last_raw // 5:
            raise ValueError("invalid detector snapshot")
        return obj


def _last_prediction(outputs, head, key):
    if outputs.get(head) is None:
        raise ValueError(f"missing RoboMeter head {head}")
    values = outputs[head][key][0]
    try:
        return float(values[-1]) if isinstance(values, list) and values else 0.0
    except (TypeError, ValueError):
        return 0.0


class OfficialReward:
    def __init__(self, url):
        from .trainer import use_robometer_checkout

        use_robometer_checkout()
        self.url = url

    def __call__(self, history, task, episode_id):
        from robometer.evals.eval_utils import build_payload, post_batch_npy, raw_dict_to_sample

        sample = raw_dict_to_sample(
            raw_data=dict(
                frames=np.asarray(history, dtype=np.uint8),
                task=task,
                id=episode_id,
                metadata={"subsequence_length": len(history)},
                video_embeddings=None,
                text_embedding=None,
            ),
            max_frames=8,
            sample_type="progress",
        )
        files, data = build_payload([sample])
        outputs = post_batch_npy(self.url, files, data, timeout_s=120.0)
        progress = _last_prediction(outputs, "outputs_progress", "progress_pred")
        p = float(np.float32(max(0.0, min(1.0, progress))))
        s = float(np.float32(_last_prediction(outputs, "outputs_success", "success_probs")))
        if not np.isfinite([p, s]).all():
            raise ValueError("nonfinite RoboMeter result")
        return p, s


class Environment:
    def __init__(
        self,
        cfg,
        rank,
        provider,
        decoder,
        dino,
        reward,
        exchange,
        run_id,
        mode="train",
        *,
        control=None,
    ):
        self.cfg, self.rank, self.provider = cfg, rank, provider
        self.decoder, self.dino, self.reward = decoder, dino, reward
        self.world = AtomicNpzWorldClient(exchange)
        self.run_id, self.mode = run_id, mode
        self.rng = np.random.default_rng(
            np.random.SeedSequence([int(cfg.training.seed), rank, 0 if mode == "train" else 1])
        )
        self.serial = 0
        calibration = load_calibration(cfg)
        self.control = (
            control if control is not None else ActionControl.from_config(cfg, calibration)
        )
        self.smoothness = Smoothness.from_config(cfg, calibration)

    def observation(self):
        return {
            "state": self.state.copy(),
            "dino_embedding": self.dino(self.history[-1]),
            "previous_velocity": (self.previous_velocity / self.smoothness.sv).astype(np.float32),
        }

    def reset(self, episode=None):
        self.episode = int(
            self.rng.choice(list(self.cfg.tianji.train_episodes)) if episode is None else episode
        )
        if self.mode == "train" and self.episode not in self.cfg.tianji.train_episodes:
            raise ValueError("eval reset entered training")
        if self.mode == "eval" and self.episode not in self.cfg.tianji.eval_episodes:
            raise ValueError("train reset entered evaluation")
        initial = self.provider.load(self.episode)
        assert initial.frame_index == self.cfg.tianji.reset_offset
        self.state = initial.state.copy()
        self.initial_state = self.state.copy()
        self.previous_velocity = np.zeros(14, dtype=np.float64)
        self.previous_acceleration = np.zeros(14, dtype=np.float64)
        # Check first-step feasibility without changing the measured reset state.
        self.control.project(np.repeat(self.state[None], 5, axis=0), self.state)
        self.frame = initial.frame.copy()
        self.frames = [self.frame.copy()]
        self.history = [wrist_pair(self.frame)]
        self.raw = 0
        self.serial += 1
        self.success = False
        self.detector = ConsecutiveDetector(**dict(self.cfg.tianji.detector))
        self.episode_id = (
            f"{self.run_id}/{self.mode}/rank{self.rank}/serial{self.serial}/ep{self.episode}"
        )
        return self.observation()

    def step(self, noise, policy_version):
        started = time.monotonic()
        raw_actions = self.decoder.infer(
            self.frame, self.state, noise, str(self.cfg.tianji.policy_task)
        )
        actions, control_audit = self.control.project(raw_actions, self.state)
        state_before = self.state.copy()
        motion = self.smoothness.evaluate(
            actions, self.state, self.previous_velocity, self.previous_acceleration
        )
        pi_seconds = time.monotonic() - started
        world_start = time.monotonic()
        seed = int(
            np.random.SeedSequence(
                [
                    int(self.cfg.training.seed),
                    self.rank,
                    self.serial,
                    self.raw,
                    0 if self.mode == "train" else 1,
                ]
            ).generate_state(1)[0]
        )
        result = self.world.step(
            self.frame,
            self.state,
            actions,
            episode_index=self.episode,
            policy_chunk_index=self.raw // 5,
            seed=seed,
            run_id=self.run_id,
            rank=self.rank,
            episode_id=self.episode_id,
            policy_version=policy_version,
        )
        world_seconds = time.monotonic() - world_start
        if not np.array_equal(result.state, actions[-1]):
            raise ValueError("world state must match the last executed target")
        self.frames.extend(result.frames)
        self.history.extend(wrist_pair(f) for f in result.frames)
        self.frame = result.frames[-1]
        self.state = result.state
        self.previous_velocity = np.array(motion["action_velocity"][-1], dtype=np.float64)
        self.previous_acceleration = np.array(motion["action_acceleration"][-1], dtype=np.float64)
        self.raw += 5
        reward_start = time.monotonic()
        progress, prob = self.reward(self.history, str(self.cfg.tianji.task), self.episode_id)
        reward_seconds = time.monotonic() - reward_start
        hit = self.detector.update(prob, self.raw)
        first_success = hit and not self.success
        self.success = self.success or hit
        terminated = hit and self.mode == "train"
        truncated = self.raw >= self.cfg.env.max_episode_steps
        # Success termination only: a time limit is not a success. Evaluation
        # latches success but runs on, and must not repeatedly collect this bonus.
        bonus_cfg = self.cfg.tianji.get("reward", {})
        success_bonus = (
            float(bonus_cfg.get("success_terminal_bonus", 0.0))
            if terminated and first_success
            else 0.0
        )
        env_reward = -1.0 + success_bonus
        task_reward = compute_step_reward(progress, 0.0, success_bonus=success_bonus)
        reward = compute_step_reward(
            progress,
            -motion["smoothness_penalty"],
            success_bonus=success_bonus,
            correction_penalty=control_audit["action_correction_penalty"],
        )
        return (
            self.observation(),
            reward,
            terminated,
            truncated,
            dict(
                episode_id=self.episode_id,
                episode_index=self.episode,
                raw_steps=self.raw,
                chunk_index=self.raw // 5 - 1,
                progress=progress,
                success_probability=prob,
                detected=hit,
                success_once=self.success,
                policy_version=policy_version,
                detector_streak=self.detector.streak,
                detector_last_raw=self.detector.last_raw,
                pi05_seconds=pi_seconds,
                cosmos_seconds=sum(result.segment_seconds),
                world_seconds=world_seconds,
                reward_seconds=reward_seconds,
                total_seconds=time.monotonic() - started,
                task_reward=task_reward,
                env_reward=env_reward,
                **({"success_bonus": success_bonus} if bonus_cfg else {}),
                training_reward=reward,
                state_before=state_before.tolist(),
                state_after=self.state.tolist(),
                initial_state=self.initial_state.tolist(),
                cosmos_seed=seed,
                noise=np.asarray(noise).tolist(),
                action_near_rate_limit=(
                    np.abs(motion["action_velocity"]) / (self.control.max_step[ARM_INDICES] / 0.1)
                    > 0.9
                ).tolist(),
                **control_audit,
                **motion,
            ),
        )

    def state_dict(self):
        return copy.deepcopy(
            dict(
                contract_id=self.cfg.tianji.contract_id,
                control_identity=self.control.identity,
                smoothness_identity=self.smoothness.identity,
                previous_velocity=self.previous_velocity,
                previous_acceleration=self.previous_acceleration,
                initial_state=self.initial_state,
                episode=self.episode,
                serial=self.serial,
                state=self.state,
                frame=self.frame,
                frames=self.frames,
                history=self.history,
                raw=self.raw,
                success=self.success,
                episode_id=self.episode_id,
                rng=self.rng.bit_generator.state,
                detector=self.detector.state_dict(),
            )
        )

    def load_state_dict(self, payload):
        if (
            payload["contract_id"] != self.cfg.tianji.contract_id
            or payload.get("control_identity") != self.control.identity
            or payload.get("smoothness_identity") != self.smoothness.identity
        ):
            raise ValueError("incompatible environment or motion contract")
        for key in (
            "episode",
            "serial",
            "state",
            "frame",
            "frames",
            "history",
            "raw",
            "success",
            "episode_id",
            "previous_velocity",
            "previous_acceleration",
            "initial_state",
        ):
            setattr(self, key, copy.deepcopy(payload[key]))
        for value in (self.previous_velocity, self.previous_acceleration):
            if np.shape(value) != (14,) or not np.isfinite(value).all():
                raise ValueError("invalid saved motion history")
        self.rng.bit_generator.state = payload["rng"]
        self.detector = ConsecutiveDetector.from_state(payload["detector"])
        if self.detector.last_raw != self.raw or self.detector.fired != self.success:
            raise ValueError("environment/detector snapshot mismatch")
