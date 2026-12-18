# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Recursive position/rate control and motion costs for absolute Tianji commands."""

import numpy as np

from .config import TIANJI_ACTION16_SOURCE_COLUMNS
from .reward import (
    ARM_INDICES,
    command_velocity_and_acceleration,
    motion_cost,
    normalized_motion,
    projection_correction_cost,
    recursive_projection,
)


def select_tianji_action16(
    values: np.ndarray,
    columns: tuple[int, ...] = TIANJI_ACTION16_SOURCE_COLUMNS,
) -> np.ndarray:
    """Select the two 7-DoF arms and their grippers from Tianji 30D rows."""

    source = np.asarray(values, dtype=np.float32)
    if source.ndim < 1 or source.shape[-1] != 30 or not np.isfinite(source).all():
        raise ValueError(f"Tianji source rows must be finite [...,30], got {source.shape}")
    if tuple(columns) != TIANJI_ACTION16_SOURCE_COLUMNS:
        raise ValueError("the schema-8 Tianji 30D-to-16D column order is immutable")
    return np.ascontiguousarray(source[..., columns], dtype=np.float32)


def quantile_normalize_actions(actions, q01, q99):
    """Normalize validated world-worker inputs with the Cosmos training quantiles."""
    lower, upper = np.asarray(q01, np.float32), np.asarray(q99, np.float32)
    denominator = np.maximum(upper - lower, np.float32(1e-8))
    return np.clip(2.0 * (actions - lower) / denominator - 1.0, -1.0, 1.0).astype(np.float32)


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
    def from_config(cls, cfg, calibration=None):
        from .calibration import load_calibration

        data, digest = calibration or load_calibration(cfg)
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
        previous = np.asarray(previous_target, dtype=np.float32)
        if (
            raw.shape != (5, 16)
            or previous.shape != (16,)
            or not np.isfinite(raw).all()
            or not np.isfinite(previous).all()
        ):
            raise ValueError("control expects finite [5,16] actions and [16] state")
        executed = recursive_projection(raw, previous, self.lower, self.upper, self.max_step)
        with np.errstate(over="raise", invalid="raise"):
            cost = float(projection_correction_cost(raw, executed, self.max_step))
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


class Smoothness:
    def __init__(
        self,
        velocity_scale,
        acceleration_scale,
        lambda_v,
        lambda_a,
        *,
        multiplier=1.0,
        identity=None,
        formula="mean_v1",
    ):
        self.sv = np.asarray(velocity_scale, dtype=np.float64)
        self.sa = np.asarray(acceleration_scale, dtype=np.float64)
        self.lv, self.la, self.multiplier = float(lambda_v), float(lambda_a), float(multiplier)
        if formula not in ("mean_v1", "sum_squared_excess_v2"):
            raise ValueError("unknown motion cost formula")
        self.formula = formula
        if any(
            x.shape != (14,) or not np.isfinite(x).all() or np.any(x <= 0)
            for x in (self.sv, self.sa)
        ):
            raise ValueError("invalid denseva scales")
        if (
            not np.isfinite([self.lv, self.la, self.multiplier]).all()
            or min(self.lv, self.la, self.multiplier) < 0
        ):
            raise ValueError("invalid denseva weights")
        self.identity = dict(identity or {}, multiplier=self.multiplier)
        if formula != "mean_v1":
            self.identity["formula"] = formula

    @classmethod
    def from_config(cls, cfg, calibration=None):
        from .calibration import load_calibration

        data, digest = calibration or load_calibration(cfg)
        settings = cfg.tianji.smoothness
        return cls(
            data["velocity_scale"],
            data["acceleration_scale"],
            settings.lambda_v,
            settings.lambda_a,
            multiplier=settings.multiplier,
            identity={"calibration_sha256": digest},
            formula=settings.formula,
        )

    def evaluate(self, actions, previous_target, previous_velocity, previous_acceleration):
        velocity, acceleration = command_velocity_and_acceleration(
            actions, previous_target, previous_velocity, 0.1
        )
        jerk = np.diff(np.vstack([previous_acceleration, acceleration]), axis=0) / 0.1
        xv, xa = normalized_motion(velocity, acceleration, self.sv, self.sa)
        cv, ev = motion_cost(xv, formula=self.formula)
        ca, ea = motion_cost(xa, acceleration=True, formula=self.formula)
        extra = {}
        if self.formula == "sum_squared_excess_v2":
            extra = dict(
                velocity_excess_cost=ev,
                acceleration_excess_cost=ea,
                velocity_excess_penalty=self.multiplier * self.lv * ev,
                acceleration_excess_penalty=self.multiplier * self.la * ea,
            )
        vp = self.multiplier * self.lv * cv
        ap = self.multiplier * self.la * ca
        if not np.isfinite([cv, ca, vp, ap]).all():
            raise FloatingPointError("nonfinite denseva cost")
        return dict(
            action_velocity=velocity.tolist(),
            action_acceleration=acceleration.tolist(),
            action_jerk=jerk.tolist(),
            velocity_cost=cv,
            acceleration_cost=ca,
            velocity_penalty=vp,
            acceleration_penalty=ap,
            smoothness_penalty=vp + ap,
            **extra,
        )


def evaluation_motion_metrics(rows):
    """Aggregate physical joint entries, not means of per-rank percentiles."""
    metrics = {}
    for window in ("full", "first60", "until_success"):
        velocities = []
        accelerations = []
        near = []
        for row in rows:
            for chunk in row["curve"]:
                if window == "first60" and chunk["raw_steps"] > 60:
                    break
                velocities.extend(np.abs(chunk["action_velocity"]))
                accelerations.extend(np.abs(chunk["action_acceleration"]))
                near.extend(np.asarray(chunk["action_near_rate_limit"], dtype=bool))
                if window == "until_success" and chunk["detected"]:
                    break
        v = np.rad2deg(np.asarray(velocities))
        a = np.rad2deg(np.asarray(accelerations))
        metrics[f"{window}_velocity_p95_deg_s"] = float(np.percentile(v, 95))
        metrics[f"{window}_acceleration_p95_deg_s2"] = float(np.percentile(a, 95))
        metrics[f"{window}_near_rate_limit_fraction"] = float(np.mean(near))
    return metrics
