"""Paired 12-transition GR00T-Dreams inference and rigid endpoint composition."""

import json
from pathlib import Path

import numpy as np

from roboworld100.data.calibration import calibrate_gripper
from roboworld100.third_party import ensure_third_party_import

from ..contracts import extract_views


def compose_endpoint(actions):
    actions = np.asarray(actions, np.float32)
    if actions.ndim != 3 or actions.shape[1:] != (12, 20) or not np.isfinite(actions).all():
        raise ValueError("Expected finite [batch,12,20] action chunks")
    result = {}
    for arm, offset in (("left", 0), ("right", 10)):
        # The sequence checkpoint uses the polar/SVD projection in its pose decoder.
        a, b = actions[..., offset + 3 : offset + 6], actions[..., offset + 6 : offset + 9]
        u, _, vh = np.linalg.svd(np.stack([a, b, np.cross(a, b)], axis=-1))
        u[..., :, -1] *= np.where(np.linalg.det(u @ vh) < 0, -1.0, 1.0)[..., None]
        delta = np.broadcast_to(np.eye(4), (len(actions), 12, 4, 4)).copy()
        delta[..., :3, :3] = u @ vh
        delta[..., :3, 3] = actions[..., offset : offset + 3]
        pose = delta[:, 0]
        for step in range(1, 12):
            pose = pose @ delta[:, step]
        result[arm + "_pose"] = pose
        result[arm + "_gripper"] = actions[:, -1, offset + 9]
    return result


class GrootIDM:
    def __init__(self, platform, settings):
        ensure_third_party_import("groot-dreams", "gr00t")

        import torch
        from gr00t.data.schema import EmbodimentTag
        from gr00t.model.idm import IDM
        from gr00t.model.transforms_idm import DefaultDataCollatorGR00TIDM, GR00TIDMTransform

        self.platform = platform
        count = 8 if platform == "finger" else 4
        self.transform = GR00TIDMTransform(
            training=False,
            max_action_dim=32,
            action_horizon=12,
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            max_num_images_per_sequence=count,
            max_sequence_length=max(112, count * 16),
        )
        self.collate = DefaultDataCollatorGR00TIDM()
        self.model = IDM.from_pretrained(
            str(Path(settings["checkpoint"]).parent), torch_dtype=torch.bfloat16
        )
        self.model.compute_dtype = self.model.config.compute_dtype = "bfloat16"
        self.model.cuda().eval().requires_grad_(False)
        from ...paired_io import file_hash

        if file_hash(settings["stats"]) != settings["stats_sha256"]:
            raise ValueError("Frozen GR00T action-stats checksum mismatch")
        stats = json.loads(Path(settings["stats"]).read_text())
        self.low = np.asarray(stats["q01"], np.float32)
        high = np.asarray(stats["q99"], np.float32)
        if (
            self.low.shape != (20,)
            or high.shape != (20,)
            or not np.isfinite([self.low, high]).all()
            or (high < self.low).any()
        ):
            raise ValueError("Invalid frozen GR00T normalization")
        self.scale = np.maximum(high - self.low, 1e-6)
        self.gripper_scale = (high - self.low)[[9, 19]]

    def predict(self, frames, windows, seed):
        import torch

        chunks = []
        for i in range(0, len(windows), 8):
            batch = windows[i : i + 8]
            samples = [
                self.transform(
                    {
                        "video": np.stack(
                            [extract_views(self.platform, frames[int(j)]) for j in pair]
                        )
                    }
                )
                for pair in batch
            ]
            data = self.collate(samples)
            batch_seed = (seed + int(batch[0, 0])) % (2**31 - 1)
            with (
                torch.random.fork_rng(devices=[torch.cuda.current_device()]),
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16),
            ):
                torch.manual_seed(batch_seed)
                values = self.model.get_action(data)["action_pred"].float().cpu().numpy()
            if values.shape != (len(batch), 12, 32):
                raise ValueError("Unexpected padded GR00T action shape")
            chunks.append(self.low + (values[..., :20] + 1) * 0.5 * self.scale)
        return compose_endpoint(np.concatenate(chunks))


def recalibrate_action_grippers(
    actions,
    timestamps_ns,
    left_times,
    left_values,
    right_times,
    right_values,
    *,
    left_closed,
    left_open,
    right_closed,
    right_open,
):
    actions = np.asarray(actions, np.float32)
    times = np.asarray(timestamps_ns, np.int64)
    if actions.shape != (len(times) - 1, 20) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected 20D actions on the transition timeline")
    result = actions.copy()
    for index, t, v, closed, opened in [
        (9, left_times, left_values, left_closed, left_open),
        (19, right_times, right_values, right_closed, right_open),
    ]:
        t = np.asarray(t, np.int64)
        if t.ndim != 1 or not len(t) or len(t) != len(v) or np.any(np.diff(t) < 0):
            raise ValueError("Invalid magnetic encoder timestamps")
        right = np.minimum(np.searchsorted(t, times[:-1]), len(t) - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(
            np.abs(t[left] - times[:-1]) <= np.abs(t[right] - times[:-1]), left, right
        )
        result[:, index] = calibrate_gripper(v, closed, opened)[nearest]
    return result
