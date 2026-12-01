import copy
import dataclasses

from omegaconf import OmegaConf

from roboworld100.applications.in_model_rl.rpl.modules.mlp import (
    MLPActor,
    MLPActorConfig,
    MLPCritic,
    MLPCriticConfig,
)


def build_actor_critic_models(observation_space, action_space, cfg, device, remove_obs_keys=None):
    """Preserve upstream MLP construction order, including the value network RNG draws."""
    new_observation_space = copy.deepcopy(observation_space)
    for key in remove_obs_keys or ():
        new_observation_space.spaces.pop(key, None)
    featurizer = {key: [384] for key in new_observation_space.spaces}
    policy_cfg = cfg.policy
    value_cfg = cfg.value_function

    # Extract policy config fields for unpacking
    policy_kwargs = OmegaConf.to_container(policy_cfg.mlp, resolve=True)
    policy_kwargs["hidden_dims"] = tuple(policy_kwargs["hidden_dims"])
    # Add top-level policy config fields
    policy_kwargs.update(
        {
            "use_tanh_output": policy_cfg.use_tanh_output,
            "deterministic": policy_cfg.deterministic,
            "log_std_init": policy_cfg.log_std_init,
            "log_std_min": policy_cfg.log_std_min,
            "log_std_max": policy_cfg.log_std_max,
        }
    )

    actor_config = MLPActorConfig(
        observation_space=new_observation_space,
        action_space=action_space,
        preprocess_obs_transform=None,
        featurizer=featurizer,
        remove_obs_keys=remove_obs_keys,
        **policy_kwargs,
    )
    actor = MLPActor(actor_config)

    value_kwargs = OmegaConf.to_container(value_cfg.mlp, resolve=True)
    value_kwargs["hidden_dims"] = tuple(value_kwargs["hidden_dims"])

    critic_config = MLPCriticConfig(
        observation_space=new_observation_space,
        action_space=action_space,
        preprocess_obs_transform=None,
        featurizer=featurizer,
        use_action=True,
        remove_obs_keys=remove_obs_keys,
        **value_kwargs,
    )
    critic = MLPCritic(critic_config)
    v_net_config = dataclasses.replace(critic_config)
    v_net_config.use_action = False
    v_net_config.use_layer_norm = False
    v_net = MLPCritic(v_net_config)
    return actor.to(device), critic.to(device), v_net.to(device)
