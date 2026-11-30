# In-model RL integration

Load `configs/applications/dsrl_sac.yaml` with `DSRLConfig.from_mapping(yaml_config["hyperparameters"])`. The three evaluation arms are the frozen base policy, DSRL trained in the Task-centered simulator, and DSRL trained in the Play simulator. Use the same base checkpoint, task instruction, initial cohort and interaction budget for both trained arms. Each resulting policy receives 20 real-robot trials per task.

Implement `LatentNoisePolicy.sample` and `InModelRLTrainer.train` in `trainer.py`. Only the trainer loop and optimizer state are deferred. For each environment step:

1. Sample a 32D latent with the actor. Repeat it over the frozen pi0.5 generator’s 50-step horizon and take its first five commands. The base arm uses the base policy's native noise.
2. Project those commands with task-specific joint bounds and per-step deltas. Pass the projected chunk to `policy_eval.environment.SimulatorEnvironment.step`. Reset with shared RGB and 16D proprioception. Carry the last projected command and joint velocity across chunks. Initialize that history from the trial's initial state and velocity.
3. Feed the causal generated RGB history and instruction to the frozen `Robometer` in `roboworld100/eval/progress/robometer.py`. Its callable returns progress and success-head scores. Use the progress output as the step reward input. Use human binary completion labels for success-rate reporting.
4. Store the chunk reward, latent, observations and terminal flag in replay. Time-limit truncation leaves the terminal flag false. The critic target discounts by the number of executed commands and averages a sampled pair of target critics. Apply stop-gradient to the critic target and the temperature loss's log-probability term. Keep the generator, reference policy, reward model and world model frozen.

```python
from roboworld100.applications.in_model_rl import reward

a = reward.project_action_chunk(raw, last_command, lower, upper, max_delta)
generated, next_state = environment.step(a, world_seed)
v, accel = reward.command_velocity_and_acceleration(a, last_command, last_velocity, dt)
vn, an = reward.normalized_motion(v, accel, velocity_scale, acceleration_scale)
penalty = reward.compute_dynamics_penalty(
    reward.projection_correction_cost(raw, a, max_delta),
    reward.velocity_cost(vn), reward.acceleration_cost(an),
    lambda_c=config.lambda_c, lambda_v=config.lambda_v, lambda_a=config.lambda_a,
)
progress = reward.progress_reward(robometer, updated_visual_history, instruction, trial_id)
r = reward.compute_step_reward(progress, penalty, config.progress_reward_weight)
last_command, last_velocity = a[-1], v[-1]
```

Here `updated_visual_history` includes the new generated frames. Supply calibrated motion scales for the task in matching units and `dt` in seconds. Joint costs exclude gripper channels 7 and 15. The functions in `reward.py` provide NumPy reference values for validating a differentiable implementation.

Run `python scripts/run_in_model_rl.py --task pour_balls --simulator-arm play_dsrl --dry-run` to inspect the recipe. Connect the concrete trainer at the script’s training entry point when it becomes available.
