"""Dense, within-segment windows for native DreamDojo conditioning."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from roboworld100.data.contracts import model_canvas

from ..sampling import SEED, DenseWindowIndex, dense_starts, epoch_sample, steps_per_epoch
from ..sampling import valid_starts as ego_starts
from .config import platform_spec


def canvas(platform, frames):
    height, width = frames.shape[1:3]
    expected = platform_spec(platform)["resolution"]
    if height > expected[0] or width > expected[1]:
        raise ValueError("DreamDojo input exceeds native model canvas")
    if platform in ("aloha", "tianji") and [height, width] != expected:
        raise ValueError(f"{platform} requires the prepared native canvas")
    return model_canvas(platform, frames)


def valid_starts(row, platform):
    if platform == "ego":
        return ego_starts(row)
    return dense_starts(row["frames"])


def normalize_pack(actions, stats, action_slice):
    actions = np.asarray(actions, dtype=np.float32)
    lo_slot, hi_slot = action_slice
    dim = hi_slot - lo_slot
    if not 0 <= lo_slot < hi_slot <= 352:
        raise ValueError("Action overlaps native LAM block")
    if actions.ndim != 2 or actions.shape[1] != dim or not np.isfinite(actions).all():
        raise ValueError("Frozen action shape/values mismatch")
    lo = np.asarray(stats["q01"], np.float32)
    hi = np.asarray(stats["q99"], np.float32)
    if (
        lo.shape != (dim,)
        or hi.shape != (dim,)
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
    ):
        raise ValueError("Invalid action statistics")
    normalized = np.clip(2 * (actions - lo) / np.maximum(hi - lo, 1e-8) - 1, -1, 1)
    packed = np.zeros((len(actions), 384), np.float32)
    packed[:, lo_slot:hi_slot] = normalized
    return torch.from_numpy(packed)


class DreamDojoWindows(Dataset):
    def __init__(self, manifest, embeddings, platform):
        self.manifest = json.loads(Path(manifest).read_text())
        self.plan = dict(platform_spec(platform), platform=platform)
        self.height, self.width = self.plan["resolution"]
        self.embeddings = (
            embeddings
            if isinstance(embeddings, dict)
            else torch.load(embeddings, map_location="cpu", weights_only=True)
        )
        self.rows = []
        episode_starts = []
        self.actions = []
        self.stats = {}
        for task in self.manifest["tasks"]:
            if (
                task.get("fps") != self.plan["fps"]
                or list(task["resolution"]) != self.plan["resolution"]
                or task["action_dim"] != self.plan["action_dim"]
            ):
                raise ValueError("Task geometry or rate differs from the DreamDojo platform spec")
            tid = task["task_id"]
            self.stats[tid] = json.loads(Path(task["stats_path"]).read_text())
            if self.embeddings[tid]["prompt"] != task["prompt"]:
                raise ValueError("Embedding prompt mismatch")
            for row in task["splits"]["training"]:
                with np.load(row["episode_path"], allow_pickle=False) as episode:
                    a = episode["actions"].copy()
                # The frozen manifest hashes the float32 payload, excluding the NPY header.
                if a.dtype != np.float32 or (
                    "actions_sha256" in row
                    and hashlib.sha256(a.tobytes(order="C")).hexdigest() != row["actions_sha256"]
                ):
                    raise ValueError("Action digest mismatch: " + row["episode_id"])
                if a.shape != (row["frames"] - 1, self.plan["action_dim"]):
                    raise ValueError("Action alignment mismatch")
                self.actions.append(
                    normalize_pack(a, self.stats[tid], self.plan["native_action_slice"])
                )
                starts = valid_starts(row, self.plan["platform"])
                episode_starts.append(starts)
                if self.plan["platform"] == "ego":
                    with np.load(row["episode_path"], allow_pickle=False) as episode:
                        mask = episode.get("transition_valid")
                    if mask is None and len(row["segments"]) != 1:
                        raise ValueError("Missing segmented Ego transition mask")
                    if "transition_valid" in row and not np.array_equal(
                        mask, row["transition_valid"]
                    ):
                        raise ValueError("Ego action archive and manifest validity disagree")
                    if mask is not None and (
                        mask.shape != (row["frames"] - 1,)
                        or any(not mask[s : s + 32].all() for s in starts)
                    ):
                        raise ValueError("Invalid transition in Ego training window")
                self.rows.append((task, row))
        self.index = DenseWindowIndex(starts=episode_starts)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, key):
        index, weight, valid = key if isinstance(key, tuple) else (key, 1.0, 1)
        i, start, end = self.index.lookup(index)
        task, row = self.rows[i]
        tid = task["task_id"]
        if row.get("video_memmap_path"):
            mmap = np.load(row["video_memmap_path"], mmap_mode="r", allow_pickle=False)
        else:
            with np.load(row["episode_path"], allow_pickle=False) as episode:
                mmap = episode["video"]
        if mmap.shape != (row["frames"], *row["stored_shape"]) or mmap.dtype != np.uint8:
            raise ValueError("Video memmap contract mismatch")
        video = canvas(self.plan["platform"], np.array(mmap[start:end], copy=True))
        emb = self.embeddings[tid]
        return dict(
            video=torch.from_numpy(video).permute(3, 0, 1, 2).contiguous(),
            action=self.actions[i][start : start + 32].clone(),
            fps=torch.tensor(float(self.plan["fps"])),
            num_frames=torch.tensor(33),
            padding_mask=torch.zeros(1, self.height, self.width),
            image_size=torch.tensor([self.height, self.width, *row["stored_shape"][:2]]),
            ai_caption=task["prompt"],
            t5_text_embeddings=emb["embedding"],
            t5_text_mask=emb["mask"],
            sample_weight=torch.tensor(weight),
            sample_valid=torch.tensor(valid),
            dataset="roboworld100_" + self.plan["platform"],
            __key__=row["episode_id"] + ":" + str(start),
            window_index=torch.tensor(index),
        )


class ExactEpochSampler(Sampler):
    """Every window once/epoch; padded rank slots have zero loss and zero tokens."""

    def __init__(self, size, rank, world, seed=SEED, start_step=0):
        if not 0 <= rank < world or start_step < 0:
            raise ValueError("invalid rank or resume step")
        self.size = size
        self.rank = rank
        self.world = world
        self.seed = seed
        self.steps = steps_per_epoch(size, world)
        self.epoch, self.offset = divmod(start_step, self.steps)

    def __len__(self):
        return self.steps - self.offset

    def __iter__(self):
        first = self.epoch * self.steps + self.offset + 1
        self.offset = 0
        self.epoch += 1
        for step in range(first, self.epoch * self.steps + 1):
            index, weight = epoch_sample(self.size, step, self.rank, self.world, self.seed)
            yield index, weight, int(weight > 0)


def prepare(reason_checkpoint, prompts, output):
    import torch
    from cosmos_oss.init import init_environment
    from cosmos_predict2._src.predict2.text_encoders.text_encoder import (
        TextEncoder,
        TextEncoderConfig,
    )

    init_environment()
    config = TextEncoderConfig(
        compute_online=True,
        embedding_concat_strategy="full_concat",
        ckpt_path=str(reason_checkpoint),
    )
    config.model_config.tokenizer.cache_dir = str(reason_checkpoint)
    encoder = TextEncoder(config)
    # Native loader is intentionally permissive. Verify the published checkpoint covers the instantiated model.
    from safetensors import safe_open

    keys = set()
    for pth in (reason_checkpoint).glob("*.safetensors"):
        with safe_open(str(pth), framework="pt") as f:
            keys.update(f.keys())
    required = {n for n, _ in encoder.model.named_parameters()}
    missing = sorted(required - keys)
    if missing:
        raise RuntimeError("Reason1 checkpoint missing learned parameters: " + str(missing[:20]))
    original = encoder.model.tokenizer.apply_chat_template
    lengths = []

    def observed(*a, **kw):
        out = original(*a, **kw)
        lengths.append(min(512, len(out["input_ids"])))
        return out

    encoder.model.tokenizer.apply_chat_template = observed
    prompts = dict(prompts)
    prompts["empty"] = ""
    result = {}
    for key, prompt in prompts.items():
        lengths.clear()
        with torch.inference_mode():
            embedding = encoder.compute_text_embeddings_online(
                {"ai_caption": [prompt]}, "ai_caption"
            )[0].cpu()
        if embedding.shape != (512, 100352) or not torch.isfinite(embedding).all():
            raise ValueError("Native text embedding mismatch")
        mask = torch.arange(512) < lengths[0]
        result[key] = {"prompt": prompt, "embedding": embedding, "mask": mask}
        print(
            json.dumps(
                {"embedding": key, "shape": list(embedding.shape), "valid_tokens": lengths[0]}
            ),
            flush=True,
        )
    torch.save(result, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cache native Reason1 embeddings for all task prompts"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reason-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = json.loads(args.manifest.read_text())["tasks"]
    prepare(args.reason_checkpoint, {t["task_id"]: t["prompt"] for t in tasks}, args.output)
