"""Tianji-only additive KL. The upstream entropy/alpha/critic updates are unchanged."""

import copy
import math

import torch

from roboworld100.applications.in_model_rl.rpl.algorithms.sac import SAC


def gaussian_reference_kl(mean, log_std, reference_mean, reference_log_std):
    """KL(current || fixed base), sum 32 noise dimensions, mean over states.

    Computed in FP32 on pre-tanh diagonal normals. Both policies use the same
    tanh bijection, so this is also their exact squashed-distribution KL.
    This constrains noise distributions, not decoded physical joint limits.
    """
    mean, log_std = mean.float(), log_std.float()
    ref_mean, ref_log_std = reference_mean.detach().float(), reference_log_std.detach().float()
    if mean.ndim != 2 or mean.shape[-1] != 32:
        raise ValueError("reference KL requires single-column [B,32] noise")
    return sum(gaussian_reference_kl_parts(mean, log_std, ref_mean, ref_log_std))


def gaussian_reference_kl_parts(mean, log_std, ref_mean, ref_log_std):
    mean, log_std = mean.float(), log_std.float()
    ref_mean, ref_log_std = ref_mean.detach().float(), ref_log_std.detach().float()
    shift = (0.5 * (mean - ref_mean).square() * torch.exp(-2 * ref_log_std)).sum(-1).mean()
    variance = (
        (ref_log_std - log_std + 0.5 * (torch.exp(2 * (log_std - ref_log_std)) - 1)).sum(-1).mean()
    )
    return shift, variance


class ReferenceKLRegularizedSAC(SAC):
    def __init__(self, config, *, reference_kl_beta, controller_config=None):
        if config.train_actor_with_kl_divergence:
            raise ValueError("legacy entropy-replacing KL must be disabled")
        self.reference_kl_beta = float(reference_kl_beta)
        if not math.isfinite(self.reference_kl_beta) or self.reference_kl_beta < 0:
            raise ValueError("KL beta must be finite and nonnegative")
        super().__init__(config)
        # Copy AFTER seeded upstream initialization. No extra RNG draws.
        # Never replace this reference with the evolving online actor.
        self.reference_actor = copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.component_names.append("reference_actor")
        self.last_regularization = {}
        self.controller_config = dict(controller_config or {"kl_mode": "fixed"})
        self.kl_ema = None
        self.kl_controller_rounds = 0

    def reference_fingerprint(self):
        import hashlib

        digest = hashlib.sha256()
        for key, value in sorted(self.reference_actor.state_dict().items()):
            digest.update(key.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def finish_collection_round(self, rows):
        if not rows:
            raise ValueError("KL control needs a nonempty update round")
        if any(r["reference_kl_beta"] != self.reference_kl_beta for r in rows):
            raise ValueError("beta changed within round")
        k = sum(r["reference_kl"] for r in rows) / len(rows)
        if not math.isfinite(k):
            raise FloatingPointError("nonfinite KL controller input")
        cfg = self.controller_config
        a = float(cfg.get("kl_ema_alpha", 0.05))
        self.kl_ema = k if self.kl_ema is None else (1 - a) * self.kl_ema + a * k
        self.kl_controller_rounds += 1
        if cfg["kl_mode"] == "adaptive":
            target = float(cfg["kl_target"])
            if not 0.8 * target <= self.kl_ema <= 1.2 * target:
                increment = float(cfg["kl_control_lr"]) * max(
                    -0.2, min(0.2, self.kl_ema / target - 1)
                )
                self.reference_kl_beta = math.exp(
                    max(
                        math.log(cfg["kl_beta_min"]),
                        min(
                            math.log(cfg["kl_beta_max"]),
                            math.log(self.reference_kl_beta) + increment,
                        ),
                    )
                )
        return dict(
            reference_kl_ema=self.kl_ema,
            reference_kl_beta_next=self.reference_kl_beta,
            kl_controller_at_upper_bound=bool(
                cfg["kl_mode"] == "adaptive"
                and self.reference_kl_beta >= float(cfg["kl_beta_max"]) * (1 - 1e-12)
                and self.kl_ema > float(cfg["kl_target"])
            ),
        )

    def controller_state_dict(self):
        return dict(
            config=self.controller_config,
            beta=self.reference_kl_beta,
            ema=self.kl_ema,
            rounds=self.kl_controller_rounds,
        )

    def load_controller_state_dict(self, state):
        if state["config"] != self.controller_config:
            raise ValueError("incompatible KL controller")
        beta = float(state["beta"])
        ema = state["ema"]
        rounds = int(state["rounds"])
        if (
            not math.isfinite(beta)
            or beta < 0
            or rounds < 0
            or (ema is not None and not math.isfinite(ema))
        ):
            raise ValueError("invalid KL controller state")
        if (
            self.controller_config["kl_mode"] == "adaptive"
            and not self.controller_config["kl_beta_min"] - 1e-12
            <= beta
            <= self.controller_config["kl_beta_max"] + 1e-12
        ):
            raise ValueError("beta out of bounds")
        if (
            self.controller_config["kl_mode"] == "fixed"
            and "reference_kl_beta" in self.controller_config
            and beta != float(self.controller_config["reference_kl_beta"])
        ):
            raise ValueError("fixed KL beta changed in snapshot")
        self.reference_kl_beta, self.kl_ema, self.kl_controller_rounds = beta, ema, rounds

    def actor_regularization_loss(self, observations, mean_actions, log_std):
        self.reference_actor.eval()
        with torch.no_grad():
            reference_mean, reference_log_std, _ = self.reference_actor.get_action_dist_params(
                observations
            )
        # Preserve FP32 KL under any enclosing AMP context.
        with torch.autocast(device_type=mean_actions.device.type, enabled=False):
            shift, variance = gaussian_reference_kl_parts(
                mean_actions, log_std, reference_mean, reference_log_std
            )
            kl = shift + variance
        if not torch.isfinite(kl):
            raise FloatingPointError("nonfinite base actor KL")
        loss = self.reference_kl_beta * kl
        self.last_regularization = {
            "reference_kl": float(kl.detach()),
            "reference_kl_loss": float(loss.detach()),
            "reference_kl_mean": float(shift.detach()),
            "reference_kl_variance": float(variance.detach()),
            "reference_kl_beta": self.reference_kl_beta,
        }
        if self.controller_config.get("reference") == "startup_nearzero_gaussian":
            self.last_regularization.update(
                actor_raw_std_mean=float(log_std.detach().float().exp().mean()),
                noise_mean_shift_rms=float(
                    (mean_actions.detach().float() - reference_mean.float()).square().mean().sqrt()
                ),
            )
        return loss if self.reference_kl_beta else None
