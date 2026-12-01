"""Table 20 numerical reference. The last axis indexes coordinates.

Commands use [K,16] Tianji order or [K,J] joint-only arrays. In full commands
indices 7 and 15 are grippers. Motion functions return joint-only arrays.
"""

import numpy as np

from .config import LAMBDA_A, LAMBDA_V, DSRLConfig

_DEFAULT = DSRLConfig()
_JOINTS = [*range(7), *range(8, 15)]


def _finite(x):
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Expected finite values")
    return a


def _positive(x):
    a = _finite(x)
    if (a <= 0).any():
        raise ValueError("Expected positive scales or standard deviations")
    return a


def _chunk(x):
    a = _finite(x)
    if a.ndim != 2 or min(a.shape) == 0:
        raise ValueError("Expected nonempty [steps, coordinates] commands")
    return a


def _joints(a):
    return a[..., _JOINTS] if a.ndim and a.shape[-1] == 16 else a


def _vector(x, width):
    return np.broadcast_to(_joints(_finite(x)), (width,))


def gaussian_kl_divergence(mu, sigma, mu_ref, sigma_ref):
    """KL(actor || reference), summed over latent coordinates before tanh."""
    s, ref = _positive(sigma), _positive(sigma_ref)
    shift = (_finite(mu) - _finite(mu_ref)) / ref
    return 0.5 * np.sum((s / ref) ** 2 + shift**2 - 1 + 2 * np.log(ref / s), axis=-1)


def project_action_chunk(
    raw_actions, prev_action, lower_bounds, upper_bounds, max_delta, *, project_grippers=False
):
    """Apply recursive constraints. Include grippers for world-model execution."""
    raw = _chunk(raw_actions)
    projected = raw.copy()
    joint_slice = _JOINTS if raw.shape[1] == 16 and not project_grippers else slice(None)
    width = raw[:, joint_slice].shape[1]

    def bounds(values):
        values = _finite(values)
        return np.broadcast_to(values if project_grippers else _joints(values), (width,))

    previous = bounds(prev_action)
    lo, hi = bounds(lower_bounds), bounds(upper_bounds)
    delta = _positive(bounds(max_delta))
    for k, command in enumerate(raw[:, joint_slice]):
        lower, upper = np.maximum(lo, previous - delta), np.minimum(hi, previous + delta)
        if (lower > upper).any():
            raise ValueError("Joint and step constraints have an empty intersection")
        previous = np.clip(command, lower, upper)
        projected[k, joint_slice] = previous
    return projected


def projection_correction_cost(raw_actions, projected_actions, max_delta):
    raw, projected = _chunk(raw_actions), _chunk(projected_actions)
    if raw.shape != projected.shape:
        raise ValueError("Raw and projected chunks must have matching shapes")
    correction = _joints(raw - projected)
    return np.mean((correction / _positive(_vector(max_delta, correction.shape[1]))) ** 2)


def command_velocity_and_acceleration(projected_actions, prev_action, prev_velocity, dt):
    commands = _joints(_chunk(projected_actions))
    previous = _vector(prev_action, commands.shape[1])
    previous_v = _vector(prev_velocity, commands.shape[1])
    interval = float(_positive(dt))
    velocity = np.diff(commands, axis=0, prepend=previous[None]) / interval
    acceleration = np.diff(velocity, axis=0, prepend=previous_v[None]) / interval
    return velocity, acceleration


def normalized_motion(v, acceleration, velocity_scale, acceleration_scale):
    v, acceleration = _joints(_chunk(v)), _joints(_chunk(acceleration))
    if v.shape != acceleration.shape:
        raise ValueError("Velocity and acceleration must align")
    return (
        v / _positive(_vector(velocity_scale, v.shape[1])),
        acceleration / _positive(_vector(acceleration_scale, v.shape[1])),
    )


def squared_excess(x):
    return np.maximum(np.abs(_finite(x)) - 1, 0) ** 2


def huber_penalty(x):
    magnitude = np.abs(_finite(x))
    return 0.5 * np.minimum(magnitude, 1) ** 2 + np.maximum(magnitude - 1, 0)


def velocity_cost(v_norm):
    v = _joints(_chunk(v_norm))
    return np.sum(v**2 + squared_excess(v))


def acceleration_cost(a_norm):
    a = _joints(_chunk(a_norm))
    return np.sum(huber_penalty(a) + squared_excess(a))


def compute_dynamics_penalty(
    correction,
    velocity,
    acceleration,
    *,
    lambda_c=_DEFAULT.lambda_c,
    lambda_v=LAMBDA_V,
    lambda_a=LAMBDA_A,
):
    """Combine the three computed costs for one executed chunk."""
    return -lambda_c * correction - lambda_v * velocity - lambda_a * acceleration


def compute_step_reward(progress_reward, dynamics_penalty, progress_weight=1.0):
    return -1 + progress_weight * progress_reward + dynamics_penalty


def latent_noise(mu, sigma, epsilon, bound=1.0):
    """Reparameterize a caller-supplied standard-normal draw."""
    return _positive(bound) * np.tanh(_finite(mu) + _positive(sigma) * _finite(epsilon))


def generate_action_chunk(generator, observation, state, instruction, z, config=_DEFAULT):
    """Repeat one latent across H steps and retain the first K generator outputs."""
    z = _finite(z)
    if z.shape != (config.noise_dim,):
        raise ValueError("Expected one latent vector")
    noise = np.repeat(z[None], config.action_horizon, axis=0)
    raw = _chunk(generator(observation, state, instruction, noise))
    if raw.shape != (config.action_horizon, 16):
        raise ValueError("Expected one Tianji command per horizon step")
    return raw[: config.executed_action_length].copy()


def progress_reward(score_prefix, history, instruction, identity):
    progress, _ = score_prefix(history, instruction, identity)
    return float(progress)


def critic_target(reward, terminal, target_subset, discount, executed_steps):
    """Last axis contains the sampled target critics. Timeouts have terminal=False."""
    return reward + discount**executed_steps * (1 - np.asarray(terminal)) * np.mean(
        target_subset, axis=-1
    )


def critic_loss(predictions, targets):
    return np.mean((_finite(predictions) - _finite(targets)[..., None]) ** 2)


def temperature_loss(log_alpha, log_probability, target_entropy):
    return -np.mean(log_alpha * (_finite(log_probability) + target_entropy))


def update_target_critic(target, online, tau):
    return (1 - tau) * _finite(target) + tau * _finite(online)
