# Checkpoints and data

The repository contains code, catalog entries, recipes, and published results. The 104-setting benchmark trajectories are publicly hosted on [HuggingFace (`SIPAILab/RoboWorld100`)](https://huggingface.co/datasets/SIPAILab/RoboWorld100) ([release landing page](../README.md)). Trained RoboWorld100 world-model, IDM, and task policy weights are not publicly redistributed at this time; train them locally with the provided recipes or point the environment variables below to your local checkpoints. Use the root variables from [.env.example](../.env.example) to keep local data, weights, outputs, and upstream sources separate.

## Local layout

The platform YAMLs read `${ROBOWORLD100_DATA_ROOT}/raw/<platform>` and write `${ROBOWORLD100_DATA_ROOT}/prepared/<platform>` by default. Organize multi-task exports by catalog ID and override the input and output directories for each preparation run. The following example shows task 003 on Tianji and the optional Ego reconstruction inputs. Names in angle brackets are supplied by the download or exporter.

```text
${ROBOWORLD100_DATA_ROOT}/
├── raw/tianji/003/                  native task recordings
├── captures/ego/                    six-camera MCAPs
├── raw/ego/                         reconstructed captures
└── prepared/tianji/003/
    ├── episodes.json
    ├── normalization_stats.json
    └── <split>/<episode>/           episode.npz and metadata.json

${ROBOWORLD100_CHECKPOINT_ROOT}/
├── world_models/<model>/<platform>/ adapted weights in native checkpoint format
├── idm/<platform>/                  frozen platform weights and required statistics
├── pi05/                            local policy snapshots and processors
├── robometer/                       frozen Robometer-4B snapshot
└── weights/
    ├── detector/detector.pt
    ├── hggt/pytorch_model.bin
    └── mano/MANO_RIGHT.pkl
```

The checkpoint tree is a local convention. Point `--checkpoint` or the relevant asset setting to the actual model file or directory. Export specific `RW100_*` paths for the evaluators. Set `ROBOWORLD100_ASSETS_ROOT` to the **parent** of `weights` for Ego reconstruction. Model asset paths are configured separately for each backbone. [Model asset keys](models_and_training.md) · [Dataset preparation](dataset_and_schema.md)

## Artifact manifest

| Artifact | Availability | Consumer and required contents |
| --- | --- | --- |
| 104-setting human-play dataset | Public on [HuggingFace (`SIPAILab/RoboWorld100`)](https://huggingface.co/datasets/SIPAILab/RoboWorld100) | LeRobot v3.0 release trajectories across all 104 settings (9 platforms), with frozen split assignments, source IDs, and training statistics. [Split contract](../catalog/splits/README.md) |
| Nine frozen platform IDMs | Train locally (not publicly distributed) | Seven SigLIP2 platform heads and two GR00T-Dreams models. Set the nine `RW100_*_IDM` paths and `RW100_SIGLIP2_ENCODER`. Finger and Gripper also require their statistics and Ego requires its detector. [Paths and SHA-256 digests](../configs/eval/idm.yaml) |
| Adapted world-model checkpoints | Train locally (not publicly distributed) | Cosmos Nano, Cosmos Edge and DreamDojo-2B for all supported platforms, GigaWorld-1 for non-Ego. Keep base assets and training normalizers with the native checkpoint. [Backbone requirements](../configs/models/README.md) |
| $\pi_{0.5}$ base and task policies | Upstream base available; fine-tune locally | Closed-loop runs need the task policy and its processors with both Tianji wrist inputs. Pass the local snapshot via `--policy-ckpt`. [Base model card](https://huggingface.co/lerobot/pi05_base) |
| Robometer-4B | External frozen checkpoint | Point `RW100_ROBOMETER_CHECKPOINT` to the snapshot at revision `beef63bc914c5c189329d49c6d712d96d632aa34`. Use the pinned Robometer source for inference. [Pinned Robometer-4B weights](https://huggingface.co/robometer/Robometer-4B/tree/beef63bc914c5c189329d49c6d712d96d632aa34) · [Evaluator config](../configs/eval/robometer.yaml) |
| WiLoR detector, HGGT, MANO | External Ego prerequisites | RoboWorld100 does not redistribute these weights. Download WiLoR `detector.pt` (CC BY-NC-ND 4.0), the HGGT checkpoint, and the research-only MANO model directly from their upstream sources and place them at the paths above. Only the WiLoR detector requires the optional `ultralytics` runtime (AGPL-3.0 or commercial license). [WiLoR checkpoint](https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt) · [HGGT weights](https://huggingface.co/catmint123/HGGT) · [MANO](https://mano.is.tue.mpg.de/) · [Third-party terms](../THIRD_PARTY_NOTICES.md) |

Frame FID and FVD also require the Inception and Kinetics R3D-18 weights identified by `RW100_INCEPTION_WEIGHTS` and `RW100_KINETICS_R3D18_WEIGHTS`. [Video config](../configs/eval/video.yaml)

## Verify downloads before scoring

For the IDMs, compare the SHA-256 of each downloaded file to its platform’s `sha256` in the evaluation YAML. Apply `stats_sha256` to each GR00T statistics file and `detector_sha256` to the Ego IDM detector. The loaders enforce these digests. For example, after setting `RW100_TIANJI_IDM` to the downloaded file, this command exits successfully only on a byte-for-byte match.

```sh
printf '%s  %s\n' 105f34863b08a0f094ee4040ca65a89ee73e80b74c70b3e5267a349626dbb35b "$RW100_TIANJI_IDM" | sha256sum --check
```

For all three external Ego assets, the bundled manifest records expected sizes and SHA-256 values. With the files placed as above, run the full streaming hash check from the repository root.

```sh
export ROBOWORLD100_ASSETS_ROOT="$ROBOWORLD100_CHECKPOINT_ROOT"
python -c 'from roboworld100.data.ego_reconstruction.assets import verify_assets; errors = verify_assets(); raise SystemExit("\n".join(errors) if errors else 0)'
```

When downloading from [SIPAILab/RoboWorld100](https://huggingface.co/datasets/SIPAILab/RoboWorld100), pin the dataset revision and verify any supplied digest list. When evaluating pairs, the reader also checks any declared archive and decoded-frame hashes. [Evaluation protocol](evaluation_protocol.md)

## In-model RL assets and identities

Start from the [world-model recipe](../configs/applications/in_model_rl_world_model.yaml). Its SAC parent supplies the shared learner settings. Resolve each `???` in a local recipe. Model and reset paths are relative to the selected recipe. Set the Pi0.5 and DINOv2 identities to the SHA-256 digests of their respective `model.safetensors` files. The loader expects single-file weights. Supply the checkpoint’s tokenizer, LeRobot processors and two wrist camera inputs, and a LeRobot Pi0.5 implementation that accepts external flow noise.

`scripts/prepare_rl_resets.py` joins a 100-episode, 10 Hz LeRobot corpus to processed world episodes at the exact reset offset, normally frame 25. Each reset NPZ contains the episode ID, frame index, uint8 RGB mosaic of shape 352×640×3 and 16 float32 absolute coordinates. The 30D source column order is `[0,1,2,3,4,5,6,28,7,8,9,10,11,12,13,29]`. The reset manifest hashes every NPZ. Enter its printed digest in `assets.reset_manifest_sha256`.

Calibration reads only the requested training IDs from demonstration NPZs containing `frame_index`, `actions` and `states`. The `command-motion-v1` JSON records the split, reset offset, position quantiles, per-step limits, and per-joint P95 velocity and acceleration scales. Use the physical normalization file belonging to the chosen world checkpoint. Set both `assets.world_stats_sha256` and the printed `assets.control_sha256`. The worker verifies its backend identity and statistics digest. Record the frozen HTTP service’s identity from its deployment in `assets.reward_identity`.

RoboMeter loads from the manifest-pinned external checkout under `ROBOWORLD100_THIRD_PARTY_ROOT/robometer`. The release does not bundle `vendor/robometer`. Pi0.5, DINOv2, the reward model, and world-model weights are supplied separately. [Component manifest](../third_party/manifest.json) · [Training and resume commands](../roboworld100/applications/in_model_rl/README.md)
