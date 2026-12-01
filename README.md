# RoboWorld100: Learning and Evaluating Robot World Models from Diverse Play

RoboWorld100 asks whether an action-conditioned world model can predict what a robot sees, what moves, and how far a task progresses. Its human-play trajectories include partial attempts, failures, and recoveries alongside successful executions.

[Project Page](https://roboworld100.github.io/) · **Paper / arXiv** (link pending) · **Dataset (HuggingFace)** (upload pending) · **Checkpoints (HuggingFace)** (upload pending)

## Highlights

- **Data.** About 13,000 human-play trajectories span 104 task-platform settings, 10 interaction categories, 9 collection platforms, and 6 camera-view types. Each setting reserves 20 episodes for evaluation and five for long rollouts. [Task catalog](catalog/task_catalog.json)
- **Prediction.** Cosmos Nano, Cosmos Edge, DreamDojo-2B, and GigaWorld-1 predict video under recorded actions. Paired reference and generated trajectories support three axes of evaluation (visual quality, action consistency, task progress) and three-stage long-horizon stability analysis. [Evaluation protocol](docs/evaluation_protocol.md)
- **Policy applications.** Switching the simulator’s training data from task-centered demonstrations to play reduced the fixed policy’s mean absolute success-rate gap to the real robot from **40 to 15 percentage points**. In a separate transfer experiment, mean real-robot success rose from **26.7%** for the base policy to **63.3%** for play-trained DSRL (+36.6 pp using the reported rates). Task-centered DSRL reached **33.3%**. [Policy and RL](docs/policy_and_rl.md)

## Overall World-Model Prediction

Evaluation split. Arrows indicate the preferred direction. Position, rotation, and gripper are errors between frozen inverse dynamics model (IDM) predictions on paired videos. [Benchmark results](catalog/benchmark_results.json)

| Model | MAE ↓ | MSE ↓ | PSNR (dB) ↑ | SSIM ↑ | Frame FID ↓ | FVD (R3D-18) ↓ | Position (mm) ↓ | Rotation (°) ↓ | Gripper (norm.) ↓ | Progress (0–100) ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmos Nano | 0.0590 | 0.0149 | 18.72 | 0.6531 | 19.12 | 9.67 | 11.09 | 2.07 | 0.0189 | 91.85 |
| Cosmos Edge | 0.0592 | 0.0147 | 18.86 | 0.6543 | 23.56 | 12.93 | 11.43 | 2.09 | 0.0174 | 91.26 |
| GigaWorld† | 0.0794 | 0.0217 | 17.10 | 0.5848 | 34.90 | 18.48 | 16.28 | 2.88 | 0.0239 | 89.23 |
| DreamDojo-2B | 0.0624 | 0.0161 | 18.42 | 0.6410 | 24.75 | 10.19 | 12.07 | 2.28 | 0.0200 | 91.70 |

Categories are equally weighted; motion excludes Ego and uses an independent IDM subset for Gripper. †GigaWorld evaluates non-Ego only.

## Installation and third-party setup

From the repository root in a Python 3.10+ environment, install the editable package and export the sample paths. Set local paths in your own copy of [.env.example](.env.example) as needed.

```sh
pip install -e ".[dev]"
set -a
. ./.env.example
set +a
./scripts/setup_third_party.sh --dest "$ROBOWORLD100_THIRD_PARTY_ROOT" --dry-run
```

The last command lists six pinned source revisions and their destinations. Remove `--dry-run` to fetch and patch fresh checkouts. For training or scoring, install the selected upstream’s native dependencies, the relevant package extras, and its separately distributed weights. [Model setup](docs/models_and_training.md) · [Checkpoint and data guide](docs/checkpoints_and_data.md)

## Quickstart

These commands print the actual configurations from a fresh checkout. They work before the data and weights arrive. For an asset-backed run, the linked guides specify the inputs, checkpoints, and output directories each command needs.

**Prepare data and reconstruct Ego hands.** Inspect Tianji’s split and action contract, then the six-camera reconstruction settings. [Dataset and schema](docs/dataset_and_schema.md)

```sh
python scripts/prepare_data.py --config configs/platforms/tianji.yaml --dry-run
python scripts/reconstruct_ego_hands.py --config configs/platforms/ego.yaml --input-has-vio --dry-run
```

**Adapt a world model and roll it out.** Use the same model, platform, and prepared data for both stages. [Models and training](docs/models_and_training.md)

```sh
python scripts/train_world_model.py --model cosmos3_edge --platform tianji \
  --data-root "$ROBOWORLD100_DATA_ROOT/prepared/tianji" --output-dir "$ROBOWORLD100_OUTPUT_ROOT/train" --dry-run
python scripts/rollout_world_model.py --model cosmos3_edge --platform tianji --split evaluation \
  --data-root "$ROBOWORLD100_DATA_ROOT/prepared/tianji" --checkpoint "$ROBOWORLD100_CHECKPOINT_ROOT/world_models/cosmos3_edge/tianji" \
  --output-dir "$ROBOWORLD100_OUTPUT_ROOT/pairs" --dry-run
```

**Score predictions.** Inspect the frozen IDM recipe, the three evaluation axes, and the bootstrap settings for long rollouts. [Evaluation protocol](docs/evaluation_protocol.md)

```sh
python scripts/train_idm.py --platform tianji --backend siglip2 --dry-run
python scripts/evaluate.py --suite all --model cosmos3_edge --platform tianji \
  --input-dir "$ROBOWORLD100_OUTPUT_ROOT/pairs" --output-dir "$ROBOWORLD100_OUTPUT_ROOT/scores" --dry-run
python scripts/run_long_horizon.py --models cosmos3_nano cosmos3_edge --bootstrap-resamples 10000 --seed 42 --dry-run
```

**Run the application protocols.** The in-model RL trainer learns a 32D noise policy for frozen Pi0.5 with reference-KL SAC. Collectors score simulated wrist-image histories through RoboMeter HTTP and exchange projected five-command chunks with persistent world-model workers. The guide covers asset preparation, preflight, distributed training and resume. [Policy and RL](docs/policy_and_rl.md)

```sh
python scripts/run_play_ablation.py --config configs/applications/play_ablation.yaml --dry-run
python scripts/run_closed_loop_policy.py --task wipe_whiteboard --dry-run
python scripts/run_in_model_rl.py --task pour_balls --simulator-arm play_dsrl --dry-run
```

## Repository layout

```text
catalog/                Task inventory, platform specifications, split contract, results
configs/                Platform, model, evaluation, and application recipes
docs/                   Dataset, training, evaluation, policy, and asset guides
roboworld100/
├── catalog.py          Catalog access and validation
├── data/               Platform adapters, preparation, and Ego reconstruction
├── models/             World-model training and rollout adapters
├── eval/               Paired scoring, aggregation, and long-horizon analysis
└── applications/       Play ablation, closed-loop policy evaluation, and in-model RL
scripts/                Command-line entry points
tests/                  Protocol, CLI, documentation, and release checks
third_party/            Pinned source manifest and compatibility patches
```

## Citation

Use the software citation for release 0.1.0. [Citation metadata](CITATION.cff)

```bibtex
@software{roboworld100,
  author = {Gong, Haowen and Qiu, Qiming and Ji, Mazeyu and Bao, Zhongyuan and
            Wu, Zijian and Xiao, Kaiyan and Cheng, Zhe and Gan, Shengzhe and
            Yu, Xinglei and Zhan, Fangneng},
  title = {{RoboWorld100}: Learning and Evaluating Robot World Models from Diverse Play},
  version = {0.1.0},
  url = {https://roboworld100.github.io/}
}
```

## License

RoboWorld100’s original code is licensed under Apache-2.0. Upstream code, weights, and model assets have their own terms. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
