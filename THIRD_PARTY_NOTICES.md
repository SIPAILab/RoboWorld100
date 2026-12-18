# Third-party notices

RoboWorld100's Apache License 2.0 covers its original release code. The catalog reports results obtained with the components below. The model adapters load external implementations and weights. Benchmark recipes, compatibility patches and the FK inputs used by the control renderers accompany the adapters.

| Component and attribution | License and scope | Evidence |
| --- | --- | --- |
| NVIDIA Cosmos3 (`cosmos-framework`) | The root license is the OpenMDW License Agreement, version 1.1 (OpenMDW-1.1), copyright 2026 NVIDIA Corporation & Affiliates. Retain the agreement and applicable notices of origin when distributing covered materials. The Cosmos notice credits Apache-2.0 code from Transformers/Qwen, Bagel, Diffusers and Detectron2, and GPL-3.0 code from TaylorSeer. | Root `LICENSE`, `NOTICE` and the separate dependency attribution index in the [Cosmos repository](https://github.com/NVIDIA/cosmos-framework). |
| NVIDIA DreamDojo | Apache License 2.0 for the DreamDojo source code. | Root `LICENSE` and README license section in [DreamDojo](https://github.com/NVIDIA/DreamDojo). |
| GigaWorld-1, GigaAI | Apache License 2.0 for the source distribution. | Root `LICENSE` and README in [GigaWorld-1](https://github.com/open-gigaai/giga-world-1). |
| Robometer, Anthony Liang and contributors | The README declares MIT and the package classifier agrees. The inspected checkout has no root `LICENSE`, and its `pyproject.toml` has no license field. Obtain the upstream license text before redistributing its code. | README license section and `setup.py` in [Robometer](https://github.com/robometer/robometer). |
| NVIDIA GR00T-Dreams | Apache License 2.0. The license names NVIDIA Corporation, copyright 2025. | Root [LICENSE](https://github.com/NVIDIA/GR00T-Dreams/blob/main/LICENSE). |
| WiLoR hand detector (`rolpotamias/WiLoR`) | Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (`CC BY-NC-ND 4.0`). RoboWorld100 does not redistribute the checkpoint. Users download `detector.pt` directly from WiLoR. | [Upstream checkpoint](https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt) and [WiLoR license.txt](https://github.com/rolpotamias/WiLoR/blob/main/license.txt). |
| Ultralytics (`ultralytics`) | AGPL-3.0 or a commercial license from Ultralytics. The reconstruction code imports this optional external runtime dependency only when running the WiLoR YOLO detector. RoboWorld100 neither vendors nor redistributes the package. | [Ultralytics licensing](https://www.ultralytics.com/license). |
| HGGT contributors | The Ego kit bundles Apache License 2.0 with the runtime. Its notices record that the upstream README declares Apache-2.0, but the linked license file is absent at the audited revision. Confirm the source grant before redistribution. The kit reports Apache-2.0 in the separate HGGT weight metadata. | Ego kit third-party notices and bundled HGGT license, [audited source revision](https://github.com/lym29/HGGT/tree/84533e65e47a794c5d2dd18518d99360a58d4e63) and [model card](https://huggingface.co/catmint123/HGGT). |
| MANO hand model, Max Planck Institute for Intelligent Systems | Research-only model under the MANO agreement. The kit requires users to obtain the model directly. MANO weights are not redistributed. | Ego kit third-party notices and [MANO registration and terms](https://mano.is.tue.mpg.de/). |
| OpenPI and π0.5, Physical Intelligence | The OpenPI source carries Apache License 2.0. OpenPI also supplies the Gemma Terms of Use. The inspected LeRobot π0.5 base checkpoint declares `gemma` in its model card. | [OpenPI license files](https://github.com/Physical-Intelligence/openpi) and [LeRobot π0.5 model card](https://huggingface.co/lerobot/pi05_base). |
| InceptionV3 for frame FID, torch-fidelity | Apache License 2.0 for torch-fidelity, copyright 2020 Anton Obukhov. Its extractor credits pytorch-fid and identifies the original TensorFlow Inception weights as Apache-2.0. | Distribution `LICENSE.md` and `feature_extractor_inceptionv3.py` in [torch-fidelity](https://github.com/toshas/torch-fidelity). |
| Kinetics-400 R3D-18 for FVD, torchvision | BSD 3-Clause License for torchvision, copyright 2016 Soumith Chintala. Its video ResNet definition identifies the external `KINETICS400_V1` checkpoint. The inspected code license establishes terms for the library only. | Distribution `LICENSE` and `models/video/resnet.py` in [torchvision](https://github.com/pytorch/vision). |

## World-model adapters and kinematics

The Cosmos3 experiment recipe and native action specifications retain the NVIDIA OpenMDW notices. The pinned upstreams and the paths to their patches are listed in the [component manifest](third_party/manifest.json).

The GigaWorld control renderers use frozen robot descriptions and recorded-convention FK. The ALOHA candidate uses ARX X5 geometry from real-stanford/arx5-sdk, revision a8890c9bae94464abd1cb7c5e4da7c4a62104a3a. Simulator uses its separate RoboDojo X5 description. Tianji uses the WujiHand URDF, and Astribot uses its nominal full-body description and FK model. The Piper FK utility uses the Piper SDK DH parameters. Finger uses the wrist camera calibrations recorded with each episode.

## Six-camera hand reconstruction

The RoboWorld100 team adapted its Ego reconstruction modules from the internal Ego6 Hand Kit at revision `cf61644c0179e683b6f40b04b7ef03522a31a3af`. RoboWorld100 releases these modules under its [Apache License 2.0](LICENSE).

RoboWorld100 does not redistribute the three reconstruction weights. Users obtain each file directly from its upstream source under the applicable terms.

- WiLoR `detector.pt` is licensed under CC BY-NC-ND 4.0. [Checkpoint](https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt) · [WiLoR license.txt](https://github.com/rolpotamias/WiLoR/blob/main/license.txt)
- HGGT `pytorch_model.bin` is available from the [HGGT model repository](https://huggingface.co/catmint123/HGGT).
- MANO `MANO_RIGHT.pkl` requires registration under the research-only [MANO agreement](https://mano.is.tue.mpg.de/).

HGGT loads from an external checkout. The kit also added checkpoint validation to the audited HGGT loader. The [patch record](third_party/patches/hggt/README.md) identifies that change.

## In-model reinforcement learning

The Tianji world-model trainer, preparation tools and recipes are adapted from the MIT-licensed In-Model RL distribution, copyright 2026 MarshCurrant. The Pi0.5 residual-noise initialization and SAC integration derive from `robometer-pi05-sac-dsrl` at revision `0042f8ef23b0d34eb29817a80d6c2010076c89ad`. [MIT license](LICENSES/In-Model-RL-MIT.txt) · [Integration upstream](https://github.com/MarshCurrant/robometer-pi05-sac-dsrl)

The [SAC, replay, MLP, checkpoint and logging modules](roboworld100/applications/in_model_rl/rpl/) and the [RoboMeter response handling](roboworld100/applications/in_model_rl/environment.py) derive from RoboMeter Policy Learning revision `d5fd0b3`, copyright 2026 Robometer, under MIT. The [W&B logger](roboworld100/applications/in_model_rl/rpl/logging.py) retains its Meta Platforms copyright notice. [MIT license](LICENSES/RoboMeter-Policy-Learning-MIT.txt)

OpenPI, RLinf, LIBERO and the upstream RoboMeter runtime are external and are not bundled. The [component manifest](third_party/manifest.json) pins the RoboMeter checkout used by the HTTP client and reward service.
