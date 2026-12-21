<div align="center">

<img src="assets/wordmark.webp" width="460" alt="RoboWorld100" />

<h3>Learning and Evaluating Robot World Models from Diverse Play</h3>

<p>
  <strong>Haowen Gong</strong><sup>1,2*</sup>,
  <strong>Qiming Qiu</strong><sup>1,3*</sup>,
  <strong>Mazeyu Ji</strong><sup>1*†</sup>,
  <strong>Zhongyuan Bao</strong><sup>3</sup>,
  <strong>Zijian Wu</strong><sup>1,4</sup>,<br/>
  <strong>Kaiyan Xiao</strong><sup>1,5</sup>,
  <strong>Zhe Cheng</strong><sup>1,5</sup>,
  <strong>Shengzhe Gan</strong><sup>1,6</sup>,
  <strong>Xinglei Yu</strong><sup>1,3</sup>,
  <strong>Fangneng Zhan</strong><sup>1,7✉</sup>
</p>

<p>
  <sub>
    <sup>1</sup>Simate ·
    <sup>2</sup>Shanghai Jiao Tong University ·
    <sup>3</sup>Fudan University ·
    <sup>4</sup>Nanjing University<br/>
    <sup>5</sup>Tongji University ·
    <sup>6</sup>Southern University of Science and Technology ·
    <sup>7</sup>The Hong Kong University of Science and Technology
  </sub>
</p>

<p>
  <sub>* Equal contribution &nbsp;·&nbsp; † Project lead &nbsp;·&nbsp; ✉ Corresponding author</sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.11069"><img src="https://img.shields.io/badge/ICLR-2027-4B44CE?style=flat-square" alt="Accepted to ICLR 2027" /></a>
  <a href="https://boardersmoved.github.io/roboworld100-page/"><img src="https://img.shields.io/badge/Project_Page-RoboWorld100-0F766E?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page" /></a>
  <a href="https://arxiv.org/abs/2612.11069"><img src="https://img.shields.io/badge/Paper-arXiv%3A_2612.11069-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper on arXiv (2612.11069)" /></a>
  <a href="https://huggingface.co/datasets/SIPAILab/RoboWorld100"><img src="https://img.shields.io/badge/Dataset-HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Dataset on HuggingFace (SIPAILab/RoboWorld100)" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563EB?style=flat-square" alt="License" /></a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
</p>

<p>
  <a href="#overview">Overview</a> &nbsp;|&nbsp;
  <a href="#overall-world-model-prediction">Benchmark Results</a> &nbsp;|&nbsp;
  <a href="#installation-and-third-party-setup">Installation</a> &nbsp;|&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;|&nbsp;
  <a href="#documentation">Documentation</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

![RoboWorld100 Overview](assets/overview.webp)

---

## News and Release Status

- [x] **Accepted to ICLR 2027!** Read the paper on [arXiv (2612.11069)](https://arxiv.org/abs/2612.11069).
- [x] **HuggingFace Dataset Released**: Download all 104 human-play settings (~13,000 episodes) in LeRobot v3.0 format from [HuggingFace (`SIPAILab/RoboWorld100`)](https://huggingface.co/datasets/SIPAILab/RoboWorld100) ([Data and external assets guide](docs/checkpoints_and_data.md)).
- [x] **Codebase & Benchmark Release (`v0.1.0`)**: Released the full RoboWorld100 software suite—9-platform data preparation, Ego 6-camera hand reconstruction, 4 world-model adapters with pinned upstream patches, 3-axis & long-horizon evaluation, matched-budget play ablation, closed-loop $\pi_{0.5}$ policy evaluation, and the full In-Model RL (Reference-KL SAC + DSRL) trainer.
- [x] Explore all 104 settings and watch video rollouts on the [**project page**](https://boardersmoved.github.io/roboworld100-page/).

## Overview

**RoboWorld100** is a human-play dataset, benchmark, and evaluation suite for action-conditioned robot world models. Rather than collecting only scripted successes, operators freely explore each task—capturing partial attempts, failures, recoveries, and alternative strategies—to test whether learned world models accurately predict **what a robot sees**, **what moves**, and **how far a task progresses**.

### Key Highlights

- **104 Playable Micro-Worlds across 9 Platforms.** ~13,000 trajectories span **104 task–platform settings**, **10 interaction categories** (T1–T10), **9 embodiments** (10D–57D actions: Tianji, ALOHA, Flexiv, Astribot T1, ARX Simulation, DAS Gripper, DAS Finger, UMI Single, and 6-camera Ego), and **6 camera-view types**, with leak-free `100 / 20 / 5` episode splits ([Task catalog](catalog/task_catalog.json) · [Platform specs](catalog/platforms.yaml)).
- **Four Action-Conditioned World Models.** Unified training and paired rollout interfaces for **Cosmos Nano**, **Cosmos Edge**, **DreamDojo-2B**, and **GigaWorld-1** (with minimal audited patches pinned to exact upstream revisions in [third_party/manifest.json](third_party/manifest.json)).
- **Three-Axis & Long-Horizon Evaluation.** Paired ground-truth and generated rollouts are scored across visual fidelity (MAE, MSE, PSNR, SSIM, Frame FID, R3D-18 FVD), action consistency (9 frozen platform IDMs: 7 SigLIP2 + 2 GR00T), task progress (Robometer-4B), and 3-stage Early/Middle/Late degradation with 10,000 paired trajectory bootstrap resamples ([Evaluation protocol](docs/evaluation_protocol.md)).
- **Downstream Policy Transfer & In-Model RL.** Switching simulator training data from task-centered demonstrations to matched-budget play reduced a fixed $\pi_{0.5}$ policy’s mean absolute sim-to-real success-rate gap from **40 → 15 percentage points**. Training residual-noise DSRL + Reference-KL SAC inside the learned world model raised real-robot success from **26.7%** (base) and **33.3%** (task-centered DSRL) to **63.3%** (play-trained DSRL, **+36.6 pp**) ([Policy and RL](docs/policy_and_rl.md)).

![RoboWorld100 Pipeline](assets/pipeline.webp)

## Overall World-Model Prediction

Evaluation split. Arrows indicate the preferred direction. Position, rotation, and gripper are errors between frozen inverse dynamics model (IDM) predictions on paired videos. [Benchmark results](catalog/benchmark_results.json)

| Model | MAE ↓ | MSE ↓ | PSNR (dB) ↑ | SSIM ↑ | Frame FID ↓ | FVD (R3D-18) ↓ | Position (mm) ↓ | Rotation (°) ↓ | Gripper (norm.) ↓ | Progress (0–100) ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmos Nano | 0.0590 | 0.0149 | 18.72 | 0.6531 | 19.12 | 9.67 | 11.09 | 2.07 | 0.0189 | 91.85 |
| Cosmos Edge | 0.0592 | 0.0147 | 18.86 | 0.6543 | 23.56 | 12.93 | 11.43 | 2.09 | 0.0174 | 91.26 |
| GigaWorld† | 0.0794 | 0.0217 | 17.10 | 0.5848 | 34.90 | 18.48 | 16.28 | 2.88 | 0.0239 | 89.23 |
| DreamDojo-2B | 0.0624 | 0.0161 | 18.42 | 0.6410 | 24.75 | 10.19 | 12.07 | 2.28 | 0.0200 | 91.70 |

Categories are equally weighted; motion excludes Ego and uses an independent IDM subset for Gripper. †GigaWorld evaluates non-Ego only.

## Documentation

| Guide | What It Covers |
| --- | --- |
| [Dataset and Schema](docs/dataset_and_schema.md) | 104 settings, 9 platform action schemas (10D–57D), split contracts, normalization, and Ego 6-camera reconstruction |
| [Models and Training](docs/models_and_training.md) | Cosmos Nano/Edge, DreamDojo-2B, and GigaWorld-1 adaptation, rollout splits (`evaluation`, `long_rollout`), and patches |
| [Evaluation Protocol](docs/evaluation_protocol.md) | Paired rollout integrity, video metrics, 9 frozen IDMs, Robometer-4B progress scoring, and 3-stage stability bootstrap |
| [Policy and RL](docs/policy_and_rl.md) | Matched-budget play ablation, closed-loop $\pi_{0.5}$ simulator evaluation, and Table 20/21 In-Model RL specifications |
| [In-Model RL Trainer Guide](roboworld100/applications/in_model_rl/README.md) | Reset preparation, motion calibration, RoboMeter HTTP server, world-model worker contract, `torchrun` training & resume |
| [Data and External Assets](docs/checkpoints_and_data.md) | Local directory layout, external prerequisites (Robometer-4B, Ego assets, base models), SHA-256 verification, and RL asset identities |

## Installation and Third-Party Setup

From the repository root in a Python 3.10+ environment, install the editable package, export the sample paths from [.env.example](.env.example), and preview the pinned external checkouts:

```sh
pip install -e ".[dev]"
set -a
. ./.env.example
set +a
./scripts/setup_third_party.sh --dest "$ROBOWORLD100_THIRD_PARTY_ROOT" --dry-run
```

Remove `--dry-run` to clone all six pinned upstream repositories (`cosmos-framework`, `dreamdojo`, `giga-world-1`, `robometer`, `groot-dreams`, `hggt`) and apply the minimal release patches automatically. When `ROBOWORLD100_THIRD_PARTY_ROOT` is set, IDM (`groot-dreams`), progress evaluation (`robometer`), and Ego reconstruction (`hggt`) discover their external checkouts automatically.

Install optional dependency groups matching the workflows you run:

| Extra | Purpose |
| --- | --- |
| `pip install -e ".[data]"` | 9-platform dataset conversion (`pyarrow`, `h5py`, `opencv-python-headless`, `mcap`, `av`, `protobuf`) |
| `pip install -e ".[eval]"` | Video quality metrics (PSNR, SSIM, Frame FID, R3D-18 FVD) and statistical aggregation |
| `pip install -e ".[idm]"` / `".[robometer]"` | Frozen SigLIP2/GR00T IDM scoring and Robometer-4B progress evaluation |
| `pip install -e ".[ego]"` | 6-camera Ego Double Sphere calibration, HGGT/MANO reconstruction, and optional WiLoR detector |
| `pip install -e ".[policy]"` / `".[rl]"` | Frozen LeRobot $\pi_{0.5}$ closed-loop evaluation and distributed In-Model RL (SAC + DSRL) |

## Quickstart

All commands below run cleanly with `--dry-run` from a fresh checkout (after sourcing `.env.example`) to print resolved configurations and launch plans before data or local weights are prepared. For asset-backed runs, see the linked guides.

### 1. Prepare Data and Reconstruct Ego Hands

Inspect Tianji’s split and 16D action contract, and Ego’s six-camera reconstruction settings ([Dataset and schema](docs/dataset_and_schema.md)):

```sh
python scripts/prepare_data.py --config configs/platforms/tianji.yaml --dry-run
python scripts/reconstruct_ego_hands.py --config configs/platforms/ego.yaml --input-has-vio --dry-run
```

### 2. Adapt a World Model and Roll It Out

Use the same `--model`, `--platform`, and prepared data directory for training and paired rollout generation ([Models and training](docs/models_and_training.md)):

```sh
python scripts/train_world_model.py --model cosmos3_edge --platform tianji \
  --data-root "$ROBOWORLD100_DATA_ROOT/prepared/tianji" --output-dir "$ROBOWORLD100_OUTPUT_ROOT/train" --dry-run
python scripts/rollout_world_model.py --model cosmos3_edge --platform tianji --split evaluation \
  --data-root "$ROBOWORLD100_DATA_ROOT/prepared/tianji" --checkpoint "$ROBOWORLD100_CHECKPOINT_ROOT/world_models/cosmos3_edge/tianji" \
  --output-dir "$ROBOWORLD100_OUTPUT_ROOT/pairs" --dry-run
```

### 3. Score Predictions and Long-Horizon Stability

Inspect the frozen IDM recipe, three-axis paired evaluator, and 10,000-resample bootstrap stability suite ([Evaluation protocol](docs/evaluation_protocol.md)):

```sh
python scripts/train_idm.py --platform tianji --backend siglip2 --dry-run
python scripts/evaluate.py --suite all --model cosmos3_edge --platform tianji \
  --input-dir "$ROBOWORLD100_OUTPUT_ROOT/pairs" --output-dir "$ROBOWORLD100_OUTPUT_ROOT/scores" --dry-run
python scripts/run_long_horizon.py --models cosmos3_nano cosmos3_edge --bootstrap-resamples 10000 --seed 42 --dry-run
```

### 4. Policy Applications and In-Model RL

Run matched-budget play ablation, closed-loop $\pi_{0.5}$ simulator evaluation, or the Tianji In-Model RL pipeline (reset alignment, motion calibration, asset preflight, persistent world-model workers, and distributed Reference-KL SAC + DSRL training) ([Policy and RL](docs/policy_and_rl.md) · [In-Model RL guide](roboworld100/applications/in_model_rl/README.md)):

```sh
python scripts/run_play_ablation.py --config configs/applications/play_ablation.yaml --dry-run
python scripts/run_closed_loop_policy.py --task wipe_whiteboard --dry-run
python scripts/prepare_rl_resets.py --dry-run
python scripts/run_in_model_rl.py --mode preflight --dry-run
python scripts/run_in_model_rl.py --task pour_balls --simulator-arm play_dsrl --dry-run
```

## Repository Structure

```text
RoboWorld100/
├── assets/                     Overview, pipeline, and wordmark figures
├── catalog/                    104-setting task catalog, 9 platform specs, splits, benchmark results
├── configs/                    Platform, model, evaluation, and application YAML recipes
├── docs/                       Dataset, training, evaluation, policy/RL, and asset guides
├── LICENSES/                   MIT notices for bundled in-model RL runtime components
├── roboworld100/
│   ├── catalog.py              Catalog access, validation, and installed-resource resolution
│   ├── third_party.py          Automatic checkout discovery for pinned upstream packages
│   ├── data/                   9 platform adapters, calibration, splits, and Ego 6-cam reconstruction
│   ├── models/                 Cosmos3, DreamDojo-2B, and GigaWorld-1 adapters & kinematics
│   ├── eval/                   Video quality, 9 frozen IDMs, Robometer-4B progress, and long-horizon stability
│   └── applications/           Play ablation, closed-loop Pi0.5 evaluation, and full In-Model RL trainer
├── scripts/                    Command-line entry points and third-party setup script
├── tests/                      Protocol, CLI, packaging, documentation, and release hygiene tests
└── third_party/                Pinned upstream manifest and minimal compatibility patches
```

## Citation

If you use RoboWorld100 in your research, please cite [our ICLR 2027 paper](https://arxiv.org/abs/2612.11069). For the software citation, see [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{gong2027roboworld100,
  title = {{RoboWorld100}: Learning and Evaluating Robot World Models from Diverse Play},
  author = {Haowen Gong and Qiming Qiu and Mazeyu Ji and Zhongyuan Bao and Zijian Wu and
            Kaiyan Xiao and Zhe Cheng and Shengzhe Gan and Xinglei Yu and Fangneng Zhan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year = {2027},
  eprint = {2612.11069},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.11069}
}
```

## License and Acknowledgements

RoboWorld100’s original source code is released under the [Apache-2.0 License](LICENSE). Upstream repositories, bundled MIT RL runtime modules, pretrained weights, and external reconstruction assets remain subject to their respective licenses and redistribution terms—please review [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing derived artifacts.

RoboWorld100 builds upon open-source contributions from [NVIDIA Cosmos](https://github.com/NVIDIA/cosmos-framework), [NVIDIA DreamDojo](https://github.com/NVIDIA/DreamDojo), [GigaWorld-1](https://github.com/open-gigaai/giga-world-1), [NVIDIA GR00T-Dreams](https://github.com/NVIDIA/GR00T-Dreams), [RoboMeter](https://github.com/robometer/robometer), [HGGT](https://github.com/lym29/HGGT), and [LeRobot](https://github.com/huggingface/lerobot).
