# Copyright (c) 2026 Robometer
# Copyright (c) 2026 MarshCurrant
# SPDX-License-Identifier: MIT
"""Online SAC with additive pre-tanh KL to the frozen startup policy."""

import copy
import hashlib
import math
import os
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from ..reward import gaussian_kl_terms
from .networks import CriticEnsemble, build_networks, tanh_gaussian
from .replay import ReplayBuffer


def gaussian_reference_kl_parts(mean, log_std, ref_mean, ref_log_std):
    """Sum over the 32 pre-tanh dimensions, then average each term in FP32."""
    if mean.ndim != 2 or mean.shape[-1] != 32:
        raise ValueError("reference KL requires [B,32] noise")
    shift, variance = gaussian_kl_terms(
        mean.float(),
        log_std.float(),
        ref_mean.detach().float(),
        ref_log_std.detach().float(),
        exp=torch.exp,
    )
    return shift.mean(), variance.mean()


def gaussian_reference_kl(mean, log_std, reference_mean, reference_log_std):
    return sum(gaussian_reference_kl_parts(mean, log_std, reference_mean, reference_log_std))


def fingerprint(module):
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def optimize(loss, optimizer, params, clip):
    optimizer.zero_grad()
    loss.backward()
    if clip and clip > 0:
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=clip)
    else:
        norms = [p.grad.detach().float().norm(2) for p in params if p.grad is not None]
        norm = torch.stack(norms).norm(2) if norms else 0.0
    optimizer.step()
    return float(norm)


@contextmanager
def timed(times, name):
    start = time.perf_counter()
    yield
    times[f"time_{name}_s"] += time.perf_counter() - start


def select(obs, indices):
    return {k: v[indices] for k, v in obs.items()}


class ReferenceKLRegularizedSAC:
    def __init__(self, cfg, device):
        self.device = torch.device(device)
        self.actor, base = build_networks(cfg, self.device)
        self.amp = False
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
            major, _ = torch.cuda.get_device_capability()
            self.amp = major >= 7 or (major == 6 and os.getenv("DS_ALLOW_DEPRECATED_FP16") == "1")

        c = self.config = SimpleNamespace(
            **OmegaConf.to_container(cfg.online_algorithm, resolve=True)
        )
        self.buffer = ReplayBuffer(int(cfg.buffer.capacity))
        self.batch_size = c.batch_size
        self.learning_starts = c.learning_starts
        self.gamma = float(c.gamma) ** 5
        self.target_entropy = -16.0
        self.logger = None
        self.step_counter = self._n_updates = 0
        if c.num_critics != 5 or self.gamma != 0.99**5:
            raise ValueError("Tianji requires five critics and a 0.99 per-step discount")
        self.reduction = getattr(c, "critic_reduction", "min")
        if self.reduction not in {"min", "mean"} or int(c.ent_coef_update_interval) <= 0:
            raise ValueError("invalid SAC reduction or temperature interval")
        self.critic = CriticEnsemble(base, c.num_critics, c.pooled_critic_features)
        self.fixed_alpha = (
            None if c.ent_coef == "auto" else torch.tensor(float(c.ent_coef), device=self.device)
        )
        self.log_ent_coef = torch.tensor(0.0, device=self.device, requires_grad=True)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=c.actor_optimizer_lr,
            eps=c.actor_optimizer_eps,
            weight_decay=c.actor_optimizer_weight_decay,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=c.critic_optimizer_lr,
            betas=c.critic_optimizer_betas,
            eps=c.critic_optimizer_eps,
            weight_decay=c.critic_optimizer_weight_decay,
        )
        self.ent_coef_optimizer = torch.optim.Adam([self.log_ent_coef], lr=c.ent_coef_lr)
        # Reproduce independent target initialization draws before the hard copy.
        self.critic_target = CriticEnsemble(
            copy.deepcopy(base), c.num_critics, c.pooled_critic_features
        )
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_target.eval().requires_grad_(False)
        self.reference_actor = copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.controller_config = OmegaConf.to_container(cfg.tianji.regularization, resolve=True)
        self.reference_kl_beta = float(self.controller_config["reference_kl_beta"])
        self.last_regularization = {}
        self.kl_ema = None
        self.kl_controller_rounds = 0

    def reference_fingerprint(self):
        return fingerprint(self.reference_actor)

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

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.amp else nullcontext()

    def _clip(self, name):
        limit = getattr(self.config, name + "_clip_grad_norm")
        return limit if limit is not None else getattr(self.config, "clip_grad_norm", None)

    @torch.no_grad()
    def _target(self, obs, rewards, dones, alpha, times):
        c = self.config
        with timed(times, "actor_next_action_fwd"):
            actions, logp, _, _ = self.actor(obs)
        with timed(times, "critic_target_fwd"):
            indices = torch.randperm(c.num_critics)[: c.n_critics_to_sample]
            next_q = self.critic_target(obs, actions, indices).mean(dim=1, keepdim=True)
            if c.train_critic_with_entropy:
                next_q = next_q - alpha * logp.reshape(-1, 1)
            target = rewards.reshape(-1, 1) + (1 - dones.reshape(-1, 1)) * self.gamma * next_q
        return target, next_q

    @torch.no_grad()
    def _update_target(self):
        tau = self.config.tau
        for source, target in zip(self.critic.parameters(), self.critic_target.parameters()):
            target.mul_(1.0 - tau)
            target.add_(source, alpha=tau)

    def _critic_step(self, batch, idx, alpha, update, stats, times):
        with timed(times, "batch_slice"):
            obs = select(batch["obs"], idx)
            actions = batch["action"][idx]
            rewards = batch["reward"][idx]
            next_obs = select(batch["next_obs"], idx)
            dones = batch["done"][idx]
        target, next_q = self._target(next_obs, rewards, dones, alpha, times)
        with timed(times, "critic_current_fwd"):
            current_q = self.critic(obs, actions)
        loss = F.mse_loss(current_q.float(), target.float().expand_as(current_q))
        stats["critic_loss"].append(loss.item())
        with timed(times, "critic_backward"):
            norm = optimize(
                loss, self.critic_optimizer, self.critic.parameters(), self._clip("critic")
            )
            stats["critic_grad_norm"].append(norm)
        interval = self.config.target_update_interval
        if interval and interval > 0 and update % interval == 0:
            with timed(times, "target_update"):
                self._update_target()
        return current_q, next_q

    def _actor_step(self, obs, actions, logp, mean, log_std, alpha, stats, times):
        with self._autocast(), timed(times, "actor_value_fwd"):
            self.critic.eval()
            values = self.critic(obs, actions)
            self.critic.train()
        if self.reduction == "min":
            chosen = values.min(dim=1, keepdim=True)[0].float()
        else:
            chosen = values.mean(dim=1, keepdim=True).float()
        loss = (
            (alpha.float() * logp - chosen).mean()
            if self.config.train_actor_with_entropy
            else (-chosen).mean()
        )
        penalty = self.actor_regularization_loss(obs, mean, log_std)
        if penalty is not None:
            loss = loss + penalty
        stats["actor_chosen_q_mean"].append(chosen.mean().item())
        stats["actor_loss"].append(loss.item())
        with timed(times, "actor_backward"):
            norm = optimize(
                loss, self.actor_optimizer, self.actor.parameters(), self._clip("actor")
            )
            stats["actor_grad_norm"].append(norm)
        stats["actor_log_pis_mean"].append(logp.mean().item())
        stats["actor_raw_std_mean"].append(log_std.float().exp().mean().item())
        stats["actor_saturation_frac"].append(
            (actions.detach().float().abs() > 0.95).float().mean().item()
        )

    def train_step(self, logging_prefix="online", rollout_step=None):
        if not self.buffer or (rollout_step is not None and rollout_step < self.learning_starts):
            return {}
        start = time.perf_counter()
        c = self.config
        stats = defaultdict(list)
        times = defaultdict(
            float, time_old_actor_fwd_s=0.0, time_target_update_s=0.0, time_entcoef_opt_s=0.0
        )
        count = c.num_critic_updates_per_actor_update
        for step in range(c.num_updates_per_train_step):
            alpha = (
                self.log_ent_coef.detach().exp() if self.fixed_alpha is None else self.fixed_alpha
            )
            with timed(times, "sample"):
                batch = self.buffer.sample(self.batch_size * count, self.device)
            order = np.random.permutation(len(batch["reward"]))
            chunks = np.split(order, count)
            obs = select(batch["obs"], chunks[0])
            # Sample the actor before drawing any next actions or critic subsets.
            with self._autocast():
                with timed(times, "actor_params_fwd"):
                    mean, log_std, _ = self.actor.get_action_dist_params(obs)
                with timed(times, "actor_logprob"):
                    actions, logp, _, _ = tanh_gaussian(mean, log_std)
            for i, idx in enumerate(chunks):
                update = self._n_updates + step * count + i
                current_q, next_q = self._critic_step(batch, idx, alpha, update, stats, times)

            logp = logp.reshape(-1, 1).float()
            tune = self.fixed_alpha is None and (
                c.train_actor_with_entropy or c.train_critic_with_entropy
            )
            if tune and (self._n_updates + step) % int(c.ent_coef_update_interval) == 0:
                loss = -(self.log_ent_coef * (logp + self.target_entropy).detach()).mean()
                stats["ent_coef_loss"].append(loss.item())
                with timed(times, "entcoef_opt"):
                    self.ent_coef_optimizer.zero_grad()
                    loss.backward()
                    self.ent_coef_optimizer.step()
            # The actor uses alpha from before the temperature update.
            stats["ent_coef"].append(alpha.item())
            stats["reward_mean"].append(batch["reward"].mean().item())
            stats["q_values_mean"].append(np.mean([q.mean().item() for q in current_q]))
            stats["target_q_mean"].append(next_q.mean().item())
            for key, metric in (
                ("relabeled_reward", "progress_reward_mean"),
                ("success_prob", "success_prob_mean"),
            ):
                stats[metric].extend(
                    float(info[key]) for info in batch["info"] if info.get(key) is not None
                )
            self._actor_step(obs, actions, logp, mean, log_std, alpha, stats, times)

        self._n_updates += c.num_updates_per_train_step
        metrics = {key: np.mean(values) for key, values in stats.items() if values}
        for name in ("reward", "progress_reward"):
            values = stats[name + "_mean"]
            if values:
                metrics[name + "_min"] = np.min(values)
                metrics[name + "_max"] = np.max(values)
        metrics["actor_entropy"] = -metrics["actor_log_pis_mean"]
        metrics["ent_coef_update_fraction"] = (
            len(stats["ent_coef_loss"]) / c.num_updates_per_train_step
        )
        metrics.update(times, train_step_total_time_s=time.perf_counter() - start)
        if self.logger is not None:
            self.logger.log(metrics, step=self._n_updates, prefix=logging_prefix)
        return metrics
