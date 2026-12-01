"""State-consistent, position/rate-constrained absolute action execution.

Limits are data-support constraints, NOT certified hardware safety limits.
No acceleration state is introduced; the previous applied target is already
part of the 16D policy/replay observation and complete environment snapshot.
"""

import hashlib
from pathlib import Path

import numpy as np

ARM_INDICES = np.array([*range(7), *range(8, 15)])
GRIPPER_INDICES = np.array([7, 15])
LIMIT_SCHEMA = "tianji-absolute-action-rate-limits-v1"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ActionControl:
    def __init__(self, lower, upper, max_step, *, fps, penalty_weight, identity):
        self.lower = np.asarray(lower, dtype=np.float32)
        self.upper = np.asarray(upper, dtype=np.float32)
        self.max_step = np.asarray(max_step, dtype=np.float32)
        for value in (self.lower, self.upper, self.max_step):
            if value.shape != (16,) or not np.isfinite(value).all():
                raise ValueError("control bounds must be finite [16]")
        if np.any(self.upper <= self.lower) or np.any(self.max_step <= 0):
            raise ValueError("invalid control position/rate limits")
        self.fps, self.penalty_weight = float(fps), float(penalty_weight)
        if (
            not np.isfinite([self.fps, self.penalty_weight]).all()
            or self.fps <= 0
            or self.penalty_weight < 0
        ):
            raise ValueError("invalid control FPS or correction penalty weight")
        self.identity = dict(identity)
        self.identity.update(fps=self.fps, penalty_weight=self.penalty_weight)

    @classmethod
    def from_config(cls, cfg):
        from .calibration import load_calibration

        data, digest = load_calibration(cfg)
        return cls(
            data["q01"],
            data["q99"],
            data["max_step"],
            fps=10,
            penalty_weight=cfg.tianji.control.correction_penalty_weight,
            identity={"calibration_sha256": digest, "contract_id": cfg.tianji.contract_id},
        )

    def project(self, raw_actions, previous_target):
        raw = np.asarray(raw_actions, dtype=np.float32)
        previous = np.asarray(previous_target, dtype=np.float32).copy()
        if (
            raw.shape != (5, 16)
            or previous.shape != (16,)
            or not np.isfinite(raw).all()
            or not np.isfinite(previous).all()
        ):
            raise ValueError("control expects finite [5,16] actions and [16] state")
        executed = np.empty_like(raw)
        for index, target in enumerate(raw):
            lower = np.maximum(self.lower, previous - self.max_step)
            upper = np.minimum(self.upper, previous + self.max_step)
            if np.any(lower > upper):
                # Never silently teleport a reset state into q01/q99.
                raise ValueError(
                    "infeasible position/rate intersection: reset or previous state outside reachable bounds"
                )
            executed[index] = np.clip(target, lower, upper)
            previous = executed[index]
        with np.errstate(over="raise", invalid="raise"):
            correction = (raw.astype(np.float64) - executed)[:, ARM_INDICES] / self.max_step[
                ARM_INDICES
            ]
            cost = float(np.mean(correction**2))
            penalty = self.penalty_weight * cost
        if not np.isfinite(penalty):
            raise FloatingPointError("nonfinite action correction penalty")
        deltas = np.diff(np.vstack([previous_target, executed]), axis=0)
        audit = dict(
            action_raw=raw.tolist(),
            action_executed=executed.tolist(),
            action_correction_cost=cost,
            action_correction_penalty=penalty,
            action_corrected_fraction=float(np.mean(raw != executed)),
            action_max_step_rad=float(np.abs(deltas[:, ARM_INDICES]).max()),
            control_identity=self.identity,
        )
        return executed, audit
