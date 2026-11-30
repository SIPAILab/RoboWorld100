"""Thin prepared-manifest adapter to the production Cosmos action transforms."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .contracts import (
    SEED,
    build_ego_index,
    build_index,
    canonical_platform,
    epoch_sample,
    register_flexiv_domain,
    validate_profile,
)


def install_domains():
    from cosmos_framework.data.vfm.action.transforms import VIDEO_RES_SIZE_INFO

    VIDEO_RES_SIZE_INFO.setdefault("h224w224", {"1,1": (224, 224)})
    from cosmos_framework.data.vfm.action.domain_utils import (
        EMBODIMENT_TO_DOMAIN_ID,
        EMBODIMENT_TO_RAW_ACTION_DIM,
    )

    register_flexiv_domain(EMBODIMENT_TO_DOMAIN_ID, EMBODIMENT_TO_RAW_ACTION_DIM)


def read_window(episode, start, width):
    path = Path(episode["episode_path"])
    video_path = path.with_suffix(".video.npy")
    action_path = path.with_suffix(".actions.npy")
    if video_path.is_file() and action_path.is_file():
        video = np.load(video_path, mmap_mode="r", allow_pickle=False)
        actions = np.load(action_path, mmap_mode="r", allow_pickle=False)
        if len(video) != int(episode["frames"]) or len(actions) < len(video) - 1:
            raise ValueError(f"manifest/array temporal mismatch: {path}")
        v = np.array(video[start : start + 33], copy=True)
        a = np.array(actions[start : start + 32], dtype=np.float32, copy=True)
    else:
        with np.load(path, allow_pickle=False) as arrays:
            if (
                len(arrays["video"]) != int(episode["frames"])
                or len(arrays["actions"]) < len(arrays["video"]) - 1
            ):
                raise ValueError(f"manifest/array temporal mismatch: {path}")
            v = np.array(arrays["video"][start : start + 33], copy=True)
            a = np.array(arrays["actions"][start : start + 32], dtype=np.float32, copy=True)
    if v.ndim != 4 or v.shape[0] != 33 or v.shape[-1] != 3 or a.shape != (32, width):
        raise ValueError(
            f"invalid window {path}: video={v.shape}, action={a.shape}, expected33frames/32x{width}"
        )
    if not np.isfinite(a).all():
        raise ValueError(f"nonfinite actions: {path}")
    return v, a


class ExactEpochSampler(Sampler):
    def __init__(self, dataset):
        self.dataset = dataset
        self.epoch = 0

    def __len__(self):
        return math.ceil(len(self.dataset) / self.dataset.world_size)

    def __iter__(self):
        world = int(getattr(self.dataset, "shard_world_size", self.dataset.world_size))
        rank = int(getattr(self.dataset, "shard_rank", 0))
        if world != self.dataset.world_size:
            raise ValueError(
                f"dataset expected {self.dataset.world_size} actual data ranks, got {world}"
            )
        epoch = self.epoch
        self.epoch += 1
        for batch in range(len(self)):
            yield epoch_sample(
                len(self.dataset), epoch * len(self) + batch + 1, rank, world, self.dataset.seed
            )


class PreparedDeviceDataset(Dataset):
    def __init__(
        self, manifest_path, tokenizer_config, max_action_dim=64, cfg_dropout_rate=0.1, world_size=8
    ):
        from cosmos_framework.data.vfm.action.action_normalization import load_action_stats
        from cosmos_framework.data.vfm.action.domain_utils import get_domain_id
        from cosmos_framework.data.vfm.action.transforms import ActionTransformPipeline

        from ._action_spec import _action_spec_from_name

        install_domains()
        payload = json.loads(Path(manifest_path).read_text())
        self.tasks = payload["tasks"]
        self.seed = int(payload.get("seed", SEED))
        self.world_size = int(world_size)
        self.ego = canonical_platform(self.tasks[0]["platform"]) == "das_ego"
        self.index = (build_ego_index if self.ego else build_index)(self.tasks)
        self._transition_masks = {}
        self.specs, self.stats = [], []
        for task in self.tasks:
            task.update(validate_profile(task))
            task["domain_id"] = get_domain_id(task["domain_name"])
            if task["action_spec"] == "umi":
                from ._action_spec import _umi_action_spec

                self.specs.append(_umi_action_spec())
            else:
                self.specs.append(_action_spec_from_name(task["action_spec"]))
            self.stats.append(
                {
                    k: torch.from_numpy(v).float()
                    for k, v in load_action_stats(task["stats_path"]).items()
                }
            )
        self.transform = ActionTransformPipeline(
            tokenizer_config=tokenizer_config,
            cfg_dropout_rate=cfg_dropout_rate,
            max_action_dim=max_action_dim,
            append_viewpoint_info=True,
            append_duration_fps_timestamps=True,
            append_resolution_info=True,
            append_idle_frames=False,
        )

    def __len__(self):
        return len(self.index)

    def build_epoch_offset_sampler(self):
        return ExactEpochSampler(self)

    def __getitem__(self, sample):
        index, weight = sample
        task_i, episode_i, start = self.index[index]
        task = self.tasks[task_i]
        episode = task["splits"]["training"][episode_i]
        if self.ego:
            path = episode["episode_path"]
            if path not in self._transition_masks:
                with np.load(path, allow_pickle=False) as raw:
                    if "transition_valid" in raw:
                        mask = np.asarray(raw["transition_valid"], dtype=bool)
                    else:
                        if len(episode["segments"]) != 1:
                            raise ValueError("concatenated Ego segments require transition_valid")
                        mask = np.ones(episode["frames"] - 1, dtype=bool)
                if mask.shape != (episode["frames"] - 1,):
                    raise ValueError("invalid Ego transition mask")
                self._transition_masks[path] = mask
            if not self._transition_masks[path][start : start + 32].all():
                raise ValueError("invalid transition inside Ego window")
        video_np, action_np = read_window(episode, start, task["action_dim"])
        return self.condition(task_i, video_np, action_np, weight)

    def condition(self, task_i, video_np, action_np, weight=1.0):
        from cosmos_framework.data.vfm.action.action_normalization import normalize_action

        task = self.tasks[task_i]
        action = normalize_action(torch.from_numpy(action_np), "quantile", self.stats[task_i])
        default_view = {"das_finger": "four_view_das_finger", "das_ego": "ego_view"}.get(
            task["platform"], "concat_view"
        )
        raw = {
            "ai_caption": task["prompt"],
            "video": torch.from_numpy(video_np).permute(3, 0, 1, 2).contiguous(),
            "action": action,
            "conditioning_fps": torch.tensor(int(task["fps"]), dtype=torch.long),
            "mode": "forward_dynamics",
            "domain_id": torch.tensor(task["domain_id"], dtype=torch.long),
            "viewpoint": task.get("viewpoint", default_view),
            "idle_frames": torch.tensor(0),
            "action_spec_names": tuple(self.specs[task_i].names),
        }
        result = self.transform(raw, task["resolution"])
        result["action_valid_mask"] = (
            torch.arange(self.transform.action_processor.max_action_dim) < task["action_dim"]
        )
        result["sample_loss_weight"] = torch.tensor(weight, dtype=torch.float32)
        return result
