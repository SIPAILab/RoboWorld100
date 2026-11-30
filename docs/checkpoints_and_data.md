# Checkpoints and data

The repository contains code, catalog entries, recipes, and published results. The public links for the benchmark trajectories and release checkpoints will appear on the [release landing page](../README.md). Use the root variables from [.env.example](../.env.example) to keep local data, weights, outputs, and upstream sources separate.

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
| 104-setting human-play dataset | Benchmark HuggingFace upload pending | Native or prepared episodes, source IDs, split assignments and training statistics. [Split contract](../catalog/splits/README.md) |
| Nine frozen platform IDMs | Release HuggingFace links pending | Seven SigLIP2 platform heads and two GR00T-Dreams models. Set the nine `RW100_*_IDM` paths and `RW100_SIGLIP2_ENCODER`. Finger and Gripper also require their statistics and Ego requires its detector. [Paths and SHA-256 digests](../configs/eval/idm.yaml) |
| Adapted world-model checkpoints | Release HuggingFace links pending | Cosmos Nano, Cosmos Edge and DreamDojo-2B for all supported platforms, GigaWorld-1 for non-Ego. Keep base assets and training normalizers with the native checkpoint. [Backbone requirements](../configs/models/README.md) |
| $\pi_{0.5}$ base and task policies | Upstream base available, benchmark policy links pending | Closed-loop runs need the task policy and its processors with both Tianji wrist inputs. Pass the local snapshot via `--policy-ckpt`. [Base model card](https://huggingface.co/lerobot/pi05_base) |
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

For forthcoming uploads, match the published revision and verify its supplied digest list once available. When evaluating pairs, the reader also checks any declared archive and decoded-frame hashes. [Evaluation protocol](evaluation_protocol.md)
