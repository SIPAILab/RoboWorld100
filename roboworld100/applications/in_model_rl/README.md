# In-model RL on Tianji

The learner optimizes the flow noise of frozen Pi0.5 inside a learned world model. It uses two wrist images for the policy and reward, and a four-camera mosaic to condition the simulator. Each synchronous collector sends five projected absolute 16D commands to its persistent worker. The returned fifth command becomes the next policy state. DINOv2 embeds the wrist pair. The actor also receives the previous 14 normalized joint velocities.

The actor broadcasts one bounded 32D noise sample over the decoder’s 50-step horizon. Rank zero stores the scored chunks in a global FIFO, samples uniformly, and updates the critic ensemble, actor and entropy temperature. The startup Gaussian actor is copied and frozen. Its additive pre-tanh reference KL is summed over coordinates and averaged over sampled states. The default eight collectors generate 40 physical steps per round. A 500,000-step run with 25,000 warmup steps earns 95,000 SAC updates.

## Prepare a task and simulator

Use the `rl` dependency group in the learner environment. Supply checkpoint-compatible LeRobot Pi0.5 with external `noise=[B,50,32]` support, the tokenizer and processors, frozen DINOv2, and ffmpeg with libx264 plus ffprobe for evaluation videos. W&B is optional. Local logging writes JSONL metrics. The world-model factory and the RoboMeter service can each use their own environment.

From the repository root, create the aligned resets and calibration. Set `TRAIN_IDS` to the comma-separated training episode IDs in the recipe, normally 0 through 79. `DEMOS` contains one `episode_NNN.npz` per training episode. The calibration command prints the digest to put in the recipe.

```sh
python scripts/prepare_rl_resets.py --source-dataset "$LEROBOT_DATA" --world-data "$WORLD_DATA" --output assets/resets
python scripts/run_in_model_rl.py --mode calibrate --source "$DEMOS" --stats "$WORLD_STATS" --train-ids "$TRAIN_IDS" --output assets/motion.json
```

Copy the [live recipe](../../../configs/applications/in_model_rl_world_model.yaml) alongside its [SAC parent](../../../configs/applications/in_model_rl_sac.yaml), fill every `???`, and point `RECIPE` to the completed file. Set the reward and Pi0.5 instructions separately. Use a distinct recipe per world checkpoint and dataset split. You can set `experiment.task` and `experiment.simulator_arm` to bind CLI selectors to a recipe. The published [Table 21 summary](../../../configs/applications/dsrl_sac.yaml) remains available through `DSRLConfig.from_mapping`.

## Start the services and learner

Fetch the manifest-pinned external RoboMeter with `scripts/setup_third_party.sh --component robometer` and set `ROBOWORLD100_THIRD_PARTY_ROOT` to the checkout parent. In the reward environment, expose that checkout on the module path and start its server with the checkpoint and port for `runtime.reward_urls`. Expose the same client package in the learner environment. The release contains no `vendor/robometer` tree.

```sh
export PYTHONPATH="$ROBOWORLD100_THIRD_PARTY_ROOT/robometer${PYTHONPATH:+:$PYTHONPATH}"
python -m robometer.evals.eval_server model_path="$REWARD_CHECKPOINT" num_gpus=1 server_port=8000
```

The HTTP client scores each causal prefix once, including the reset frame, with the upstream eight-frame sample builder. The progress head supplies absolute reward and the success head drives termination. The default detector needs two consecutive scores strictly above 0.92578125 starting at physical step 25. The earliest hit is step 30. Evaluation latches hits through the full horizon. Timeouts bootstrap in replay.

```sh
python scripts/run_in_model_rl.py --mode preflight --config "$RECIPE"
python scripts/run_in_model_rl.py --mode preflight --config "$RECIPE" --imports-only
```

Provide an installed `module:function` factory taking the resolved recipe. It loads the world model once, exposes `identity`, `stats_sha256` and `action_channels`, and implements `generate(frame, normalized_actions, *, seed, generation_steps)`. The worker normalizes physical commands with q01/q99, holds the fifth target to fill 16 steps and zero-pads additional channels. Return a uint8 RGB array of shape `[17,352,640,3]` with the input condition in slot zero. The worker sends frames 1 through 5 to the collector via atomic NPZ requests and responses.

Start one worker for each rank on its assigned device. Give all workers the same run ID as the training output directory basename. Each rank owns its exchange directory on shared storage. With eight collector GPUs, use the following commands in the worker and learner sessions respectively. Set `RANK` separately for each worker and `FACTORY` to the installed loader.

```sh
python scripts/run_in_model_rl.py --mode world-worker --config "$RECIPE" --factory "$FACTORY" --rank "$RANK" --run-id pour_play
torchrun --standalone --nproc-per-node=8 scripts/run_in_model_rl.py --mode train --config "$RECIPE" --task pour_balls --simulator-arm play_dsrl --output-dir outputs/pour_play
```

Use a fresh empty run directory for initial training. Full resume verifies the checkpoint contract and restores the actor, frozen reference, critics, optimizers, temperature, physical replay slots and cursor, RNGs, collector observations, motion histories and detectors. Restart the matching workers if necessary, then repeat the training command with `--resume`. The native algorithm checkpoints also support `--algorithm-checkpoint PATH --load-mode evaluate` or `warm_start` in a fresh run directory. The `base` arm evaluates Pi0.5 with native flow noise and performs no SAC updates.

[Reset preparation](resets.py) reads the exact LeRobot frame, selects the arm and gripper columns, and checks the world timestamp within one millisecond. The [worker and client](world_worker.py) share the request and response format.

The [MLPs](rpl/networks.py) retain the original parameter names and initialization order. The [SAC learner](rpl/sac.py) and [replay buffer](rpl/replay.py) restore through the [checkpoint loader](rpl/checkpoint.py). Use only trusted checkpoints. Older algorithm files contain pickled model objects. [Logging](rpl/logging.py) supports local JSONL and optional W&B.

## Numerical conventions

[Live control](control.py) and [calibration](calibration.py) use the same recursive projection as the [Table 20 helpers](reward.py). The live path projects all 16 targets in float32. The helper uses float64 and projects only the arms by default. Pass `project_grippers=True` to include the grippers. Correction is a mean over five steps and 14 arm joints. At 0.1 seconds per step, velocity and acceleration use history across chunks and zero motion history at reset. The `sum_squared_excess_v2` costs sum 70 entries, including squared excess above unit magnitude. The velocity base cost is squared normalized velocity. The acceleration base cost is unit Huber. Jerk is recorded.

Use the exact live coefficients 0.0019738817179516437 and 0.004797940643397393 for velocity and acceleration. The summary rounds these to 0.001974 and 0.004798. The reward subtracts both weighted costs and 0.01 times the correction from absolute progress minus one. The target averages two sampled critics out of five and discounts once by 0.99 to the fifth power. [Equations and real-robot results](../../../docs/policy_and_rl.md) · [Reset and calibration assets](../../../docs/checkpoints_and_data.md)
