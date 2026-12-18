# Models and training

Train one platform adapter at a time. Each example has 33 observations and 32 action transitions. The training recipes use eight ranks, microbatch one per rank, one accumulation step, and seed 20260920. Finger, Gripper, and UMI Single run for two epochs, all other supported platforms for five. [Model configs](../configs/models) · [Episode schema](dataset_and_schema.md)

## Table 10. Optimization settings

| Setting | Cosmos3-Nano | Cosmos3-Edge | GigaWorld-1 |
| --- | --- | --- | --- |
| Initialization | Cosmos3-Nano | Cosmos3-Edge | Stage-1 Nano with scene LoRA and partial weights |
| Trainable parameters (Table 10) | 6,982,401,216 | 1,423,379,648 | 209,590,272 |
| Optimizer | Fused AdamW | Fused AdamW | AdamW |
| Adam betas | 0.9, 0.99 | 0.9, 0.99 | 0.9, 0.999 |
| Weight decay | 0.05 | 0.05 | 0.0001 |
| Configured base learning rate | 0.0001 | 0.0001 | 0.00003 |
| Schedule | Linear multiplier 0.4 → 0, no warmup | Same as Nano | Constant |
| Action-module learning rate | 5× base before scheduling | 5× base before scheduling | Single configured rate |
| Gradient norm clip | 1.0 | 1.0 | 1.0 |
| Precision | BF16, FP32 master weights | BF16, FP32 master weights | BF16 autocast, FP32 trainable weights |

**Cosmos3** pads the action representation to width 64. At the first update the generation modules use a learning rate of 0.00004 and the action projections and modality embedding use 0.0002. **GigaWorld-1** renders platform-specific controls and uses history sizes [16, 2, 1]. Its adapter covers all eight non-Ego platforms.

**DreamDojo-2B** uses native action slots within a 384D vector, disables latent-action inference, and leaves slots 352–383 zero. It uses AdamW at 0.00016, betas (0.9, 0.999), weight decay 0.1, norm clip 0.1, and a LambdaLinear schedule with 100 warmup steps and a 400,000-step cycle (maximum factor 0.99, minimum 0.4). Prepare Reason1 full-concat text embeddings for the prompts and select the epoch EMA weights for rollout. [DreamDojo recipe](../configs/models/dreamdojo_2b.yaml)

## Pinned sources and patches

Export the variables in [.env.example](../.env.example) from the repository root. Preview the checkout paths and exact revisions before fetching sources.

```sh
./scripts/setup_third_party.sh --dest "$ROBOWORLD100_THIRD_PARTY_ROOT" --dry-run
```

Omit `--dry-run` to clone into a fresh destination and apply the manifest’s ordered patches. Use `--component` to select one checkout. Install the native runtime for the chosen model and supply its weights separately. The manifest records the reviewed revisions and licenses. [Third-party manifest](../third_party/manifest.json) · [Notices](../THIRD_PARTY_NOTICES.md)

| Checkout | Scope of the audited release patches |
| --- | --- |
| cosmos-framework | Edge processor and architecture support, canvas and action handling, exact sampling and model-only DCP handling. [Patch review](../third_party/patches/cosmos3/README.md) |
| dreamdojo | Optional latent-action model and explicit tokenizer cache selection. [Patch review](../third_party/patches/dreamdojo/README.md) |
| giga-world-1 | Initialize missing history projections and include them in the trainable parameter set. [Patch review](../third_party/patches/gigaworld/README.md) |
| groot-dreams | Trainer, optional import, and video reader compatibility. [Patch review](../third_party/patches/groot_dreams/README.md) |
| hggt | Validate expected aggregator, camera-head, and MANO-head checkpoint parameters. [Patch review](../third_party/patches/hggt/README.md) |
| robometer | Pinned upstream source. The release evaluator implements causal sampling and head decoding. [Evaluation protocol](evaluation_protocol.md) |

## From prepared episodes to paired predictions

Pass `--data-root` to `scripts/train_world_model.py` or `scripts/rollout_world_model.py`. Both accept a native manifest file, its enclosing directory, or prepared task directories containing `episodes.json`. Use catalog IDs for prepared directory names, or supply a `prompts` mapping in `--config`. Supply `--output-dir` for each operation and keep the episode files and training statistics available.

| CLI model ID | Local keys under `assets` in the model YAML | Rollout `--checkpoint` |
| --- | --- | --- |
| `cosmos3_nano`, `cosmos3_edge` | `repo`, `base_checkpoint`, `vae`, `tokenizer` | Model-only DCP directory containing `.metadata` |
| `dreamdojo_2b` | `repo`, `root`, `embeddings` | Epoch checkpoint containing the model DCP subdirectory |
| `gigaworld_1` | `repo`, `model`, `scene` | Final checkpoint directory or weights file in the training package |

Relative model asset paths resolve from the invocation directory. Preserve native Finger camera calibration and Flexiv source metadata for control rendering. For Cosmos3 and GigaWorld, the YAML `epochs` mapping sets a positive default and optional platform-specific durations. Manifest `epochs` records preparation provenance. Matched play manifests also set `training_epochs` to keep the two Cosmos3 arms on their scheduled budget. Training launches eight local ranks unless started under a distributed launcher. Rollout uses one worker, 20 denoising steps and seed 42. Guidance is 1.0 for Cosmos, 0.0 for DreamDojo, and 5.0 for GigaWorld. Write each `--split evaluation` and `--split long_rollout` to its own output directory. Keep the lossless pairs and their manifests for scoring.

[CLI quickstart](../README.md) · [Checkpoint layout](checkpoints_and_data.md) · [Native asset details](../configs/models/README.md)
