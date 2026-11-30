# Evaluation protocol

Evaluate each generated trajectory against its recorded ground truth (GT) under the same actions. `scripts/evaluate.py` accepts `--input-dir` (one pairs JSON file or a rollout tree), `--output-dir`, and `--suite video`, `idm`, `progress` or `all`. It writes episode scores and aggregate tables to `evaluation.json`. Use `--model` repeatedly for a model cohort and `--config` for YAML overrides. [Quickstart](../README.md) · [Evaluation configs](../configs/eval)

## Pair verification

The loader reads `pairs*.json` and resolves each `raw_npz` relative to its manifest. It binds available prepared metadata, rejects duplicate rollout identities, and verifies equal nonempty `uint8` RGB arrays `gt` and `pred` of shape [T, H, W, 3]. It checks frame count, scalar FPS, declared geometry, source identity, and any supplied archive and frame SHA-256 digests. Ego requires explicit contiguous segment bounds. Models compared on the same episode must share reference pixels, prompt, clock, and segmentation. Retain original archives for scoring and use encoded previews for inspection. [Pair reader](../roboworld100/eval/paired_io.py)

## Three prediction axes

**Visual quality.** Compute MAE and MSE on the complete model canvas in [0, 1]. Episode PSNR is −10 log₁₀(MSE) dB, infinite at zero MSE. Average framewise RGB SSIM with a uniform 7×7 window. For each model/task/split, pool individual frames for Frame FID (2,048D Inception features). Pool 16-frame clips at stride 8 for FVD, including the last eligible clip in each segment. The Kinetics-400 R3D-18 extractor uses 112×112 inputs and 512D features. Pooling precedes the Fréchet distance calculation. [Visual metrics](../roboworld100/eval/video_metrics.py)

**Action consistency.** Run the same frozen platform IDM on both visual streams with identical windows, preprocessing, seed, and training scales. Seven platforms use the unified SigLIP2 regression-head implementation with platform-specific fitted weights. Finger and Gripper use GR00T-Dreams sequence IDMs. Compare inferred position in mm, geodesic rotation in degrees, and gripper error normalized by the training range. Report Ego camera, wrist, and fingertip errors separately. [Platform contracts](../roboworld100/eval/idm/contracts.py) · [IDM settings and weight hashes](../configs/eval/idm.yaml)

| Platform | Endpoint gap / stride (sampled frames) |
| --- | --- |
| ALOHA, Astribot, Flexiv | 16 / 16 |
| Tianji | 5 / 5 |
| Simulation | 8 / 4 on a 15 Hz clock from 25 Hz recordings |
| UMI Single, Ego | 8 / 4 |
| Finger, Gripper | 12 / 4 |

For the published Gripper evaluation aggregate, pass a YAML override containing `idm: {independent_gripper: true}`. The shipped default is `false`. The independent cohort removes the 40 frozen-IDM selection captures by source identity, leaving 15 of 20 evaluation recordings on each of eight benchmark tasks. This filter applies to IDM scoring only. To fit an IDM, pass `--platform`, `--data-root`, and `--output-dir` to `scripts/train_idm.py`. SigLIP2 training consumes endpoint features and labels. GR00T uses RGB/action sidecars and train/validation manifests. Freeze the resulting weights and statistics for paired inference. [Selection identities](../configs/eval/gripper_selection_sources.json)

**Causal task progress.** Query frozen Robometer-4B separately on GT and generated RGB with the same task instruction. Score approximately every two seconds plus the final frame. At each endpoint sample up to eight evenly spaced frames from the prefix, including its beginning and end. Restart at Ego segment boundaries. The CUDA forward pass uses BF16 AMP. Convert discrete A-head logits to float32, **always softmax over bins**, then take the expectation of evenly spaced bin centers in [0, 1]. Read the last real prefix step. The success head uses a separate sigmoid.

For aligned times $t_i$, let $e_i=|p_i^{GT}-p_i^{pred}|$. The score is $S_{prog}=100(1-E)$, where $E$ is the trapezoidal integral of the absolute errors divided by elapsed time. A single-point curve uses its point error. Combine disjoint segments by duration, using the mean error when all durations are zero. [Robometer inference](../roboworld100/eval/progress/robometer.py) · [Curve arithmetic](../roboworld100/eval/progress/curve_metrics.py)

## Three-stage long-horizon stability

Generate five uninterrupted trajectories per shared non-Ego task on the `long_rollout` split. Divide elapsed time into early, middle and late thirds. Aggregate pixels by frame time and compute PSNR from each third’s MSE. Assign existing IDM windows by midpoint. Interpolate the original absolute progress-error curve at the boundaries and integrate each third, preserving the original causal context.

For metric $m$, report $D_m=m_{late}-m_{early}$ for errors and $D_m=m_{early}-m_{late}$ for PSNR, SSIM, and progress similarity. Positive values mean deterioration. Keep each metric in its original units. Resample **original paired trajectories within each task** 10,000 times (seed 42), sharing each draw across models and stages. Report the 2.5th and 97.5th percentiles for stage estimates, degradation and paired degradation differences. `scripts/run_long_horizon.py` takes `--input-dir` and `--output-dir`. It can score raw pairs or reaggregate stage records from completed `evaluation.json` files into `long_horizon.json`. [Stage metrics](../roboworld100/eval/long_horizon/stages.py) · [Bootstrap](../roboworld100/eval/long_horizon/bootstrap.py)

## Reading the tables

Rejoin Ego segments by original recording before episode means. Average trajectory metrics within task, tasks within category, then equally weight the represented categories for each metric. Frame FID and FVD enter as pooled task-level distances. Platform tables equally weight tasks within platform. Overall video and progress include Ego for both Cosmos models and DreamDojo-2B. Overall robot motion excludes Ego. Use the shared non-Ego table for identical four-model coverage. [Aggregation](../roboworld100/eval/aggregate.py) · [Published results](../catalog/benchmark_results.json) · [Checkpoint requirements](checkpoints_and_data.md)
