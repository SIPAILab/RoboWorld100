import concurrent.futures

import numpy as np
import pytest
import torch

from roboworld100.models.base import GIGA_NAMES, UnsupportedPlatformError
from roboworld100.models.gigaworld import contracts
from roboworld100.models.gigaworld.budget import TrainingBudget
from roboworld100.models.gigaworld.cache import AtomicWindowCache
from roboworld100.models.gigaworld.control_adapter import (
    FROZEN,
    VERSIONS,
    ControlRenderer,
    prepare_statistics,
)
from roboworld100.models.gigaworld.kinematics.candidate_fk import CandidateAlohaFK
from roboworld100.models.gigaworld.kinematics.simulator_fk import SimulatorFK
from roboworld100.models.gigaworld.kinematics.tianji_adapter import to_eepose
from roboworld100.models.gigaworld.rollout import decoded_frame_count, padded_control_length


def test_coverage_budget_and_full_exposures():
    assert len(VERSIONS) == 8 and set(VERSIONS) == set(GIGA_NAMES.values())
    for platform in VERSIONS:
        epochs = 2 if platform in ("Finger", "Gripper", "UMI") else 5
        b = TrainingBudget(platform, 17, 8)
        assert b.total_updates == 3 * epochs and b.should_checkpoint(3, b.total_updates)
        assert b.checkpoint_name(b.total_updates) == "final"
        assert contracts.examples_seen(17, b.total_updates, 8) == epochs * 17
    for name in ["Ego", "ego", "das_ego"]:
        with pytest.raises(UnsupportedPlatformError, match="Ego"):
            contracts.validate_manifest({"tasks": [{"platform": name}]})
    for n in (1, 32, 33, 34, 99, 1000):
        padded = padded_control_length(n)
        assert padded % 33 == 0 and decoded_frame_count(padded) >= n


def test_kinematics_and_action_only_control(model_tmpdir):
    for fk in (CandidateAlohaFK(), SimulatorFK()):
        q = np.zeros((2, 6))
        q[1, 1] = 0.5
        transforms = fk.forward(q)
        assert transforms.shape == (2, 4, 4)
        np.testing.assert_allclose(np.linalg.det(transforms[:, :3, :3]), 1)
        assert not np.allclose(transforms[0], transforms[1])
    poses = to_eepose("tianji", np.zeros((2, 16)), FROZEN / "vendor/tianji_wujihand.urdf")
    assert np.isfinite(poses).all() and len(poses) == 2
    path = model_tmpdir / "episode.npz"
    a = np.zeros((34, 20), np.float32)
    a[:, [3, 7, 13, 17]] = 1
    a[:, 0] = 0.01
    np.save(path.with_suffix(".actions.npy"), a)
    row = dict(episode_path=str(path), frames=35, source_id="a")
    task = dict(
        task_id="example",
        platform="Gripper",
        resolution=[256, 640],
        action_dim=20,
        splits={"training": [row], "evaluation": [{"source_id": "held"}]},
    )
    stats = prepare_statistics([task], model_tmpdir, "manifest", "runtime")
    assert stats["tasks"]["example"]["source_ids"] == ["a"]
    frames = ControlRenderer([task], stats).frames("example", 0, 1)
    assert frames.dtype == np.uint8 and frames.shape == (33, 256, 640, 3)
    np.testing.assert_array_equal(frames[0], frames[1])
    assert not np.array_equal(frames[1], frames[-1])


def test_initial_history_and_atomic_cache(model_tmpdir):
    from roboworld100.models.gigaworld.train import stage1_inputs

    noisy = torch.ones(1, 16, 9, 2, 2)
    target, control, empty = stage1_inputs(noisy, noisy * 2).chunk(3, dim=1)
    assert torch.equal(target, noisy) and torch.equal(control, noisy * 2) and not empty.any()
    h = {
        f"latents_history_{key}": torch.zeros(1, 16, n, 1, 1)
        for key, n in [("short", 2), ("mid", 2), ("long", 16)]
    }
    h["latents_history_short"][:, :, 0] = 1
    contracts.validate_initial_history(h)
    for key in ("mid", "long"):
        v = h["latents_history_" + key]
        v.fill_(1)
        with pytest.raises(ValueError, match="history"):
            contracts.validate_initial_history(h)
        v.zero_()
    cache = AtomicWindowCache(model_tmpdir)
    key = contracts.window_key(task="a", start=0)

    def access(_):
        return cache.get_or_create(key, lambda p: p.write_bytes(b"latent"))

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        hits = list(pool.map(access, range(4)))
    assert sum(created for _, created in hits) == 1
    hits[0][0].write_bytes(b"broken")
    path, created = access(0)
    assert created and path.read_bytes() == b"latent"


@pytest.mark.parametrize("platform", GIGA_NAMES)
def test_platform_control_geometry(platform, model_tmpdir):
    from roboworld100.data.adapters import get_adapter
    from roboworld100.data.contracts import MODEL_SIZE
    from roboworld100.models.gigaworld.kinematics.flexiv_relative_action import (
        absolute_to_relative_action,
    )

    n = 5
    width = get_adapter(platform).action_dim
    labels = np.zeros((n - 1, width), np.float32)
    row = dict(
        episode_id="one", source_id="one", frames=n, episode_path=str(model_tmpdir / "episode.npz")
    )
    if platform in {"gripper", "finger", "umi_single"}:
        for off in range(0, width, 10):
            labels[:, off + 3] = labels[:, off + 7] = 1
    if platform == "finger":
        row["calibration"] = [
            dict(
                topic=f"/robot{i}/sensor/camera0/camera_info",
                model="ds",
                width=1600,
                height=1300,
                parameters=[800, 800, 800, 650, 0.05, 0.45],
            )
            for i in (1, 2)
        ]
    if platform == "flexiv":
        import pyarrow as pa
        import pyarrow.parquet as pq

        state = np.zeros((n, 30))
        state[:, [19, 26]] = 1
        command = np.zeros((n, 16))
        command[:, [3, 11]] = 1
        command[:, 0] = np.arange(n) * 0.02
        labels = absolute_to_relative_action(state, command)[:-1].astype(np.float32)
        parquet = model_tmpdir / "source.parquet"
        pq.write_table(
            pa.table(
                {
                    "episode_index": [7] * n,
                    "frame_index": list(range(n)),
                    "action": command.tolist(),
                    "observation.state": state.tolist(),
                    "action_is_valid": [True] * n,
                }
            ),
            parquet,
        )
        row.update(source_episode_index=7, source_path=str(parquet))
    np.savez(row["episode_path"], actions=labels)
    task = dict(
        task_id="task",
        platform=GIGA_NAMES[platform],
        action_dim=width,
        resolution=MODEL_SIZE[platform],
        splits=dict(training=[row]),
    )
    stats = prepare_statistics([task], model_tmpdir, "manifest", "runtime")
    clip = ControlRenderer([task], stats).frames("task", 0, 0, count=3)
    assert clip.shape == (3, *MODEL_SIZE[platform], 3) and clip.dtype == np.uint8
    np.testing.assert_array_equal(clip[0], clip[1])
