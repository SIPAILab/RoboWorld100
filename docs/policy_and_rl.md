# Policy evaluation and in-model RL

The applications ask three different questions. Does play help at equal training exposure? Does a fixed policy succeed as often in a world model as on the robot? Can a policy improved in a world model transfer back to the robot? [CLI quickstart](../README.md) · [Published results](../catalog/benchmark_results.json)

## Matched-budget play ablation

Compare Cosmos Edge on Tianji `wipe_whiteboard` and `pour_balls`. Under `--data-root`, `scripts/run_play_ablation.py` expects `<task>/<arm>/manifest.json` for `task_centered` and `play`. Each arm has 100 training recordings and shares the same 20 evaluation and five long-rollout recordings. Rank training episodes by (length, source ID), pair by rank, and take the shorter length. Trim up to seven frames from the longest paired lengths to fill global batches of eight. Choose a contiguous crop per recording using the task, arm, source identity, and crop seed 20261113.

A crop of L frames yields L−32 stride-one windows. Shuffle using training seed 20260920 and consume each window exactly once per epoch for five epochs, with zero padding slots. Fit one action normalizer to both arms’ training crops. Each arm has the following exposure on the reference recordings.

| Per arm | Wipe whiteboard | Pour balls |
| --- | ---: | ---: |
| Distinct frames / transitions | 17,160 / 17,060 | 17,080 / 16,980 |
| Unique 33-frame windows | 13,960 | 13,880 |
| Optimizer updates | 8,725 | 8,675 |
| Window exposures | 69,800 | 69,400 |

Supply a new or empty `--output-dir` to materialize the two arm manifests, shared statistics, and `selection.json` with the scheduled budget. Use the training CLI with these manifests. `verify_exposure` accepts the actual completed batches for a post-training audit. `--scores` accepts paired trajectory score records for bootstrap comparison. [Ablation config](../configs/applications/play_ablation.yaml) · [Budget audit](../roboworld100/applications/play_ablation/budget.py) · [Model training](models_and_training.md)

## Closed-loop $\pi_{0.5}$ success-rate estimation

Hold the policy checkpoint, instruction, and initial RGB/state fixed across simulators. Choose the same held-out Tianji start from a cohort disjoint from all three training sets. The loader verifies the initial pixel and state hashes. The 10 Hz world model sees a 352×640 mosaic of the two eye cameras above the two wrists. The policy sees the wrist crops and 16D proprioception. Use frame 0 when initialized, or frame 1 for the documented whiteboard exception.

Generate 300 steps in 25-command chunks with 20 denoising steps and guidance 1.0. At each replan, repeat the current mosaic to fill 33 input frames and edge-pad the live commands to 32. Feed the final generated frame and last executed absolute command back to the policy. Only the initialization reads recorded observations. This enforces zero GT-future leakage. [Simulator boundary](../roboworld100/applications/policy_eval/environment.py)

For generation, pass `--task`, `--policy-ckpt`, `--world-model-ckpt` and `--output-dir` to `scripts/run_closed_loop_policy.py`. Configure `cohort` and `world_stats` in a copy of the YAML. For paired runs also pass `--play-world-model-ckpt` and `--play-world-stats`. The default config supplies prompts for whiteboard, tissue, and dice. The published four-task comparison also includes pour balls, which requires a task entry with its policy and world-model prompts. [Policy config](../configs/applications/closed_loop_pi05.yaml)

Human reviewers use one explicit completion criterion per task. Pass a JSON list to `--labels` with fields `task`, `criterion`, `environment` (`real`, `task_centered` or `play`), `trial_id` and binary `completed`. With `--output-dir` the CLI writes `success_rates.json`. For each environment, $SR=k/n$ and $\Delta SR=100|SR_{sim}-SR_{real}|$ in percentage points. The report also gives signed bias and per-rate 95% binomial intervals (Wilson by default, exact with `--ci clopper-pearson`). Average task-level gaps equally. In the published comparison with 10 trials per environment per task, the mean gap falls from 40 to 15 pp. [Success-rate estimator](../roboworld100/applications/policy_eval/metrics.py)

## In-model RL and real-robot transfer

The verified release implements the Table 20 numerical reference, Table 21 settings, and trainer interfaces. The full SAC+DSRL training loop is planned for an upcoming update. `scripts/run_in_model_rl.py` validates the configuration with `--dry-run`. The arms are `base`, `task_centered_dsrl` and `play_dsrl`. Across pour balls, clean tea residue, and roll a dice, with 20 real trials per task and arm, mean success was 26.7%, 33.3%, and 63.3%, respectively.

### Table 20. Latent policy, reward, and updates

- Draw $u=\mu+\sigma\odot\epsilon$ with standard normal $\epsilon$, and set $z=b\tanh u$. Repeat the same latent over the frozen generator’s $H$ steps and take the first $K$ commands. Pre-tanh Gaussian KL to the reference is $\tfrac12\sum_i[(\sigma_i^2+(\mu_i-\mu_{r,i})^2)/\sigma_{r,i}^2-1+2\log(\sigma_{r,i}/\sigma_i)]$.
- For each joint and command, clip the raw target to the intersection of the joint bounds and $[a_{prev}-\Delta,a_{prev}+\Delta]$. Carry the last projected command and velocity across chunks. Exclude the two gripper coordinates (indices 7 and 15) from joint projection and motion costs. $C_c$ is the **mean** squared correction $(a_{raw}-a)^2/\Delta^2$ over executed steps and joints.
- Compute $v=(a-a_{prev})/\delta$ and $a'= (v-v_{prev})/\delta$ for command interval $\delta$. Divide by per-joint velocity and acceleration scales to obtain $\tilde v,\tilde a$. Define $E(x)=\max(|x|-1,0)^2$ and $H(x)=\tfrac12\min(|x|,1)^2+\max(|x|-1,0)$. The motion costs are **sums** over steps and joints, $C_v=\sum(\tilde v^2+E(\tilde v))$ and $C_a=\sum(H(\tilde a)+E(\tilde a))$.
- Query frozen Robometer progress on the updated causal visual history and instruction. The step reward is $r=-1+w_p p-\lambda_c C_c-\lambda_v C_v-\lambda_a C_a$.
- The critic target is $y=r+\gamma^K(1-d)\operatorname{mean}_{j\in I}Q'_j(x',z')$ with a new policy sample and a sampled pair of target critics. Time-limit truncation keeps $d=0$. Minimize mean squared critic error against the stopped target. The temperature loss is $-\mathbb{E}[\log\alpha\,\operatorname{sg}(\log\pi+\mathcal H_{tar})]$. Update target parameters as $(1-\tau)\bar\omega+\tau\omega$. [Numerical reference](../roboworld100/applications/in_model_rl/reward.py)

### Table 21. Shared configuration

| Setting | Value |
| --- | --- |
| Latent dimension / bound / horizon / executed length | 32 / 1 / 50 / 5 |
| Actor / critic hidden widths | [512, 512] / [768, 512, 256] |
| Initial mean-head gain / pre-tanh standard deviation / KL coefficient | 0.010 / 0.100 / 0.010 |
| Critics / target subset / target entropy | 5 / 2 / −16 |
| Actor / critic / temperature learning rates | 1e−5 / 1e−5 / 3e−4 |
| Actor / critic weight decay | 1e−6 / 1e−6 |
| Batch size / discount / critic updates per actor update / UTD / target smoothing | 128 / 0.990 / 1 / 1 / 0.005 |
| Warmup / maximum training steps / maximum episode steps | 25,000 / 500,000 / 240 |
| Progress weight / correction / velocity / acceleration coefficients | 1 / 0.010 / 0.001974 / 0.004798 |

Implement `LatentNoisePolicy.sample` to return the bounded latent, log probability, pre-tanh mean and standard deviation. Implement `InModelRLTrainer.train(task, simulator_arm, output_dir)` using its environment, frozen generator, and prefix scorer. Store chunk transitions in replay and keep the reference policy, generator, world model, and reward model frozen. [Trainer integration](../roboworld100/applications/in_model_rl/README.md) · [Table 21 config](../configs/applications/dsrl_sac.yaml) · [Frozen assets](checkpoints_and_data.md)
