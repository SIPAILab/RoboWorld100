# Dataset and schema

The unit of the catalog is a task performed on one platform. IDs `001` through `104` cover 100 real-world settings and four simulated settings. A goal description applies to successful and unsuccessful attempts alike. Each entry records its primary category, environment, platform, camera views, action dimension, and split budget. [JSON catalog](../catalog/task_catalog.json) · [CSV catalog](../catalog/task_catalog.csv)

## Table 8. Interaction categories

| Code | Primary category | Settings | Code | Primary category | Settings |
| --- | --- | ---: | --- | --- | ---: |
| T1 | Basic manipulation | 22 | T6 | Tool use | 9 |
| T2 | Dynamic interaction | 7 | T7 | Memory & occlusion | 4 |
| T3 | Articulated objects | 10 | T8 | Large workspace | 2 |
| T4 | High-precision tasks | 25 | T9 | Long-horizon tasks | 10 |
| T5 | Deformable objects | 11 | T10 | Physics-driven interaction | 4 |

## Table 9. Platform interfaces

Dimensions describe native conditions before model-specific padding. A relative 9D pose comprises translation and the first two rotation-matrix columns in the starting frame. [Platform specifications](../catalog/platforms.yaml) · [Preparation configs](../configs/platforms)

| Platform | Camera views | Hz | D | Condition for one transition |
| --- | --- | ---: | ---: | --- |
| ALOHA | Fixed global, two wrists | 30 | 14 | Next measured state, six joints and one gripper per arm |
| Tianji | Fixed global (two eyes), two wrists | 10 | 16 | Recorded command at the start, seven joints and one gripper per arm, left then right |
| Simulation (ARX) | Fixed global, two wrists | 25 | 14 | Next measured six joints and applied gripper target per arm |
| Flexiv | Two wrists | 30 | 16 | TCP target in each current TCP frame, with translation, quaternion (wxyz), and gripper |
| Astribot | Moving global, two wrists | 30 | 25 | Next body state with 3 base, 4 torso, 2 head coordinates and seven joints plus a gripper per arm |
| Gripper | Two wrists | 15 | 20 | Relative tool pose and calibrated gripper in [0, 1] per side |
| Finger | Moving global, wrists | 15 | 20 | Relative pose and raw gripper scalar per side, with 40 ms synchronization tolerance |
| UMI Single | One wrist | 15 | 10 | Relative tool pose and opening width normalized by the training range |
| Ego | Moving global | 15 | 57 | Relative camera pose, then relative wrist pose and five 3D endpoint fingertips for each hand |

## Episode and split contract

Assign **100 train / 20 eval / 5 long_rollout** distinct source episodes per setting before decoding or windowing. All views, segments and overlapping crops inherit the same assignment. Keep stable dataset-qualified source IDs across exports and give every model identical held-out recordings on its shared tasks. Both held-out splits are reserved for evaluation. [Split manifest schema](../catalog/splits/README.md)

Run `scripts/prepare_data.py` once per task. Use `--config` for the platform YAML, `--input-dir` for either raw native recordings or a RoboWorld100 LeRobot v3.0 task directory, and `--output-dir` for a new or empty task directory named with the three-digit ID. Adding `--input-dir` to a dry run also checks the source assignments. The export contains `episodes.json` and a directory per segment with `metadata.json` and `episode.npz`. The archive aligns `video` (T RGB frames), `timestamps_ns` and `source_frame_indices` with `actions` (T−1 rows of width D). Metadata preserves the source, segment, views, frame rate, and model geometry.

When preparing a RoboWorld100 LeRobot v3.0 release task from [SIPAILab/RoboWorld100](https://huggingface.co/datasets/SIPAILab/RoboWorld100), `scripts/prepare_data.py` preserves frozen `split` assignments without re-shuffling, reads precomputed transition `action` rows (`action_valid=true` on frames `0..T-2` and `false` on the zero-padded terminal frame) along with `source_timestamp_ns`, `source_frame_index`, and multi-segment `segment_id` metadata, and loads per-episode `camera_calibration` (Finger) and `gripper_range` (UMI Single) from `meta/roboworld100_sources.json`. Camera aliases (`cam_head` for ARX Simulation, `left_gripper_camera_0`/`right_gripper_camera_0` for 480×640 Flexiv tasks) are resolved automatically; 1296×1600 Flexiv wrist views crop 8 rows top and bottom before scaling to 256×320, while 480×640 Flexiv wrist views letterbox to 256×320 (240×320 with 8-pixel top/bottom padding) to preserve the native 4:3 aspect ratio.

Preparation fits per-coordinate 1st and 99th percentiles on **training transitions only** and writes `normalization_stats.json` with split and count. The percentile transform scales to [−1, 1] with a denominator floor of 1e−8 and clips to that interval. Retain these statistics with the task for rollout. [Training inputs](models_and_training.md)

## Ego six-camera reconstruction

Before reconstruction, obtain the WiLoR hand detector (`detector.pt`, CC BY-NC-ND 4.0), the HGGT checkpoint, and the research-only MANO right-hand model from their upstream sources. RoboWorld100 does not redistribute these weights. The WiLoR YOLO detector loads the optional `ultralytics` runtime (AGPL-3.0 or commercial license) when it runs. [Download WiLoR detector.pt](https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/pretrained_models/detector.pt) · [Asset paths and verification](checkpoints_and_data.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

1. Supply a single MCAP or directory of captures to `scripts/reconstruct_ego_hands.py` via `--input-dir` and choose a reconstruction root via `--output-dir`. Use `--input-has-vio` for captures with poses, or configure the external VIO Docker image via `--docker-image`. Match six image streams and visual-inertial odometry by timestamp and sample the synchronized timeline at 15 Hz.
2. Track left and right hands per camera. Calibrated Double Sphere projections turn detections into virtual pinhole crops. HGGT estimates pose and shape from multiple views, and MANO produces the hand mesh and 21 joints. The reconstruction uses an episode-level hand shape and fits hand placement against calibrated observations in the VIO world frame.
3. Camera 2 supplies model RGB. The motion camera frame uses the midpoint of cameras 2 and 3. The condition concatenates 9D camera motion, right wrist motion and 15 fingertip coordinates, then the corresponding left-hand values. Fingertips use the endpoint wrist frame.
4. Export action-connected LeRobot runs. Invalid endpoints, discontinuous source indices, or gaps above 100 ms break a run. Prepare the reconstructed output with the Ego adapter. Retain source identities so segment counts never inflate the episode budget. [Reconstruction assets](checkpoints_and_data.md) · [Segment-aware evaluation](evaluation_protocol.md)

[Release overview and CLI quickstart](../README.md)
