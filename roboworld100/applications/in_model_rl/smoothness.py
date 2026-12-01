"""Dense command-motion costs; no claim of measured robot dynamics."""

import numpy as np

from .control import ARM_INDICES

SCHEMA = "tianji-denseva-calibration-v1"
SUM_SCHEMA = "tianji-sumva-calibration-v2"


def huber_one(x):
    return np.where(np.abs(x) <= 1, 0.5 * x * x, np.abs(x) - 0.5)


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
    def from_config(cls, cfg):
        from .calibration import load_calibration

        data, digest = load_calibration(cfg)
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
        q = np.asarray(actions, dtype=np.float64)
        previous = np.asarray(previous_target, dtype=np.float64)
        pv = np.asarray(previous_velocity, dtype=np.float64)
        pa = np.asarray(previous_acceleration, dtype=np.float64)
        if q.shape != (5, 16) or previous.shape != (16,) or pv.shape != (14,) or pa.shape != (14,):
            raise ValueError("invalid denseva history shape")
        if not all(np.isfinite(x).all() for x in (q, previous, pv, pa)):
            raise ValueError("nonfinite denseva history")
        velocity = np.diff(np.vstack([previous, q])[:, ARM_INDICES], axis=0) / 0.1
        acceleration = np.diff(np.vstack([pv, velocity]), axis=0) / 0.1
        jerk = np.diff(np.vstack([pa, acceleration]), axis=0) / 0.1
        extra = {}
        if self.formula == "sum_squared_excess_v2":
            xv, xa = velocity / self.sv, acceleration / self.sa
            ev = float(np.sum(np.maximum(np.abs(xv) - 1, 0) ** 2))
            ea = float(np.sum(np.maximum(np.abs(xa) - 1, 0) ** 2))
            cv = float(np.sum(xv**2)) + ev
            ca = float(np.sum(huber_one(xa))) + ea
            extra = dict(
                velocity_excess_cost=ev,
                acceleration_excess_cost=ea,
                velocity_excess_penalty=self.multiplier * self.lv * ev,
                acceleration_excess_penalty=self.multiplier * self.la * ea,
            )
        else:
            cv = float(np.mean((velocity / self.sv) ** 2))
            ca = float(np.mean(huber_one(acceleration / self.sa)))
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
