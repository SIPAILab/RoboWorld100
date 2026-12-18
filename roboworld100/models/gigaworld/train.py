"""One same-device multitask Giga model; eight ranks, exact dense device budget."""

import argparse
import hashlib
import json
import os
import shutil
import time
from datetime import timedelta
from pathlib import Path

from .budget import TrainingBudget
from .cache import atomic_json, sha
from .contracts import (
    DenseWindowIndex,
    epoch_sample,
    estimate_cache_bytes,
    examples_seen,
    validate_manifest,
)


def stage1_inputs(noisy, control):
    """Concatenate noisy target, encoded control and the zero auxiliary slot."""
    import torch

    if noisy.shape != control.shape:
        raise ValueError("Target and control latent geometries differ")
    return torch.cat((noisy, control, torch.zeros_like(noisy)), dim=1)


def runtime_files():
    root = Path(__file__).resolve().parent
    paths = {
        str(p.relative_to(root)): p
        for p in root.rglob("*")
        if p.is_file() and p.suffix in (".py", ".urdf", ".json") and p.name != "rollout.py"
    }
    # Shared code affects cached windows and the reproducibility of control rendering.
    paths.update(
        {
            "shared/sampling.py": root.parent / "sampling.py",
            "shared/_flexiv.py": root.parents[1] / "data/_flexiv.py",
            "shared/contracts.py": root.parents[1] / "data/contracts.py",
        }
    )
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--platform",
        choices=["ALOHA", "Tianji", "Flexiv", "Finger", "Gripper", "Astribot", "UMI", "Simulator"],
    )
    parser.add_argument("--epochs", type=int, help="override the platform training budget")
    parser.add_argument("--until", type=int)
    parser.add_argument("--smoke-updates", type=int, default=0)
    parser.add_argument("--capacity-only", action="store_true")
    args = parser.parse_args(argv)
    data = json.loads(args.manifest.read_text())
    tasks = validate_manifest(data, args.platform)
    platforms = {t["platform"] for t in tasks}
    if len(platforms) != 1:
        raise ValueError("one device per training run required")
    platform = next(iter(platforms))
    episodes = [
        (task, row, index) for task in tasks for index, row in enumerate(task["splits"]["training"])
    ]
    windows = DenseWindowIndex([row["frames"] for _, row, _ in episodes])
    budget = TrainingBudget(
        platform, len(windows), 8, args.epochs, source_epochs=data.get("epochs", 5)
    )
    geometries = [
        (sum(r["frames"] - 32 for r in t["splits"]["training"]), *t["resolution"]) for t in tasks
    ]
    capacity = estimate_cache_bytes(geometries)
    if args.capacity_only:
        print(
            json.dumps(
                dict(
                    budget.contract_fields(),
                    platform=platform,
                    cache_minimum_bytes=capacity,
                    minimum_work_bytes=capacity + 40 * 2**30,
                )
            )
        )
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    from functools import partial

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.checkpoint import checkpoint

    from .control_adapter import ControlRenderer, prepare_statistics
    from .encoder import STATIC, WindowEncoder
    from .native import MODEL, REPO, SCENE, make_model

    rank, world, local_rank = [int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")]
    if world != 8 or torch.cuda.device_count() != 8:
        raise ValueError("exactly eight visible GPUs/ranks required")
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=2))
    digest = sha(args.manifest)
    paths = runtime_files()
    files = {name: sha(path) for name, path in paths.items()}
    runtime_sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if rank == 0:
        if (
            not (output / "resume_latest.json").exists()
            and shutil.disk_usage(output).free < capacity + 40 * 2**30
        ):
            raise ValueError("insufficient capacity for full lazy cache plus checkpoint peak")
        existing = output / "input_manifest.json"
        if existing.exists() and sha(existing) != digest:
            raise ValueError("manifest changed for existing run")
        existing.write_bytes(args.manifest.read_bytes())
        atomic_json(output / "runtime_sha256.json", dict(sha256=runtime_sha, files=files))
        for name in files:
            dest = output / "_runtime" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(paths[name], dest)
        prepare_statistics(tasks, output, digest, runtime_sha)
    dist.barrier()
    statistics = json.loads((output / "control_stats.json").read_text())
    control_sha = sha(output / "control_stats.json")
    renderer = ControlRenderer(tasks, statistics)
    run = output / "smoke" if args.smoke_updates else output
    run.mkdir(exist_ok=True)
    pointer = run / "resume_latest.json"
    previous = json.loads(pointer.read_text()) if pointer.exists() else None
    total = budget.total_updates
    until = args.smoke_updates or args.until or total
    if not 1 <= until <= total:
        raise ValueError("requested update outside device epoch budget")
    start_step = previous["step"] if previous else 0
    if previous:
        if previous["epochs"] != budget.epochs:
            raise ValueError("resume epoch budget mismatch")
        if previous["manifest_sha256"] != digest or previous["runtime_sha256"] != runtime_sha:
            raise ValueError("resume manifest/runtime mismatch")
        for field in ("weights", "optimizer"):
            if sha(previous[field]) != previous[field + "_sha256"]:
                raise ValueError("resume checksum mismatch")
    if start_step >= until:
        dist.destroy_process_group()
        return
    torch.manual_seed(44 + rank)
    torch.cuda.manual_seed(44 + rank)
    model, audit = make_model(torch.float32, previous["weights"] if previous else None)
    trainable = {
        name: param
        for name, param in model.named_parameters()
        if ".lora_" in name
        or name.startswith(("patch_short.", "patch_mid.", "patch_long.", "patch_embedding."))
    }
    if len(trainable) != 742:
        raise ValueError("released trainable tensor contract changed")
    for param in trainable.values():
        param.requires_grad_(True)
    encoder = WindowEncoder(model, renderer, output, digest, runtime_sha, control_sha)
    model.enable_gradient_checkpointing()
    model._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    model.train()
    optimizer = torch.optim.AdamW(
        trainable.values(), lr=3e-5, betas=(0.9, 0.999), weight_decay=1e-4
    )
    if previous:
        state = torch.load(previous["optimizer"], map_location="cpu", weights_only=True)
        if state["step"] != start_step or state["world_size"] != world:
            raise ValueError("optimizer resume step/world mismatch")
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng_states"][rank]["cpu"])
        torch.cuda.set_rng_state(state["rng_states"][rank]["cuda"])
        del state
    ddp = DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
    )
    projection = model.patch_embedding.get_base_layer()
    before = projection.weight.detach().clone()
    history_keys = STATIC + ["latents_history_short"]
    contract = dict(
        model="giga",
        device=platform,
        world_size=world,
        global_batch=world,
        micro_batch=1,
        gradient_accumulation=1,
        seed=data["seed"],
        **budget.contract_fields(),
        frames=33,
        transitions=32,
        manifest_sha256=digest,
        runtime_sha256=runtime_sha,
        control_stats_sha256=control_sha,
        load_audit=audit,
        initialization="official_released_scene_no_task_warmstart",
        base_model=str(MODEL),
        scene_model=str(SCENE),
        repository=str(REPO),
        learning_rate=3e-5,
        trainable_tensors=len(trainable),
        runtime_gpu=torch.cuda.get_device_name(),
        cache="independent_native33frame_encode_on_first_use",
        estimated_cache_bytes=capacity,
        task_counts={
            t["task_id"]: sum(r["frames"] - 32 for r in t["splits"]["training"]) for t in tasks
        },
    )
    if rank == 0:
        atomic_json(run / "training_contract.json", contract)

    def verify_sync(step):
        values = projection.weight.detach().double()
        summary = torch.stack([values.sum(), values.square().sum()])
        peers = [torch.empty_like(summary) for _ in range(world)]
        dist.all_gather(peers, summary)
        if not all(torch.allclose(summary, p, rtol=1e-8, atol=1e-8) for p in peers):
            raise ValueError("DDP parameter divergence")
        if rank == 0:
            atomic_json(
                run / f"ddp_verified_step{step}.json",
                dict(step=step, world_size=world, passed=True),
            )

    def save_checkpoint(step):
        rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
        states = [None for _ in range(world)]
        dist.all_gather_object(states, rng)
        if rank == 0:
            folder = (
                run / "checkpoints" / budget.checkpoint_name(step, smoke=bool(args.smoke_updates))
            )
            folder.mkdir(parents=True, exist_ok=True)
            for name, obj in [
                (
                    "weights",
                    dict(
                        step=step,
                        state={k: p.detach().cpu().clone() for k, p in trainable.items()},
                        trainable_names=sorted(trainable),
                        manifest_sha256=digest,
                        variant="paper_device_mix_giga_r2",
                        **budget.contract_fields(),
                    ),
                ),
                (
                    "optimizer",
                    dict(
                        step=step,
                        optimizer=optimizer.state_dict(),
                        rng_states=states,
                        world_size=world,
                    ),
                ),
            ]:
                temp = folder / (name + ".tmp")
                torch.save(obj, temp)
                temp.replace(folder / (name + ".pt"))
            record = dict(
                step=step,
                manifest_sha256=digest,
                runtime_sha256=runtime_sha,
                world_size=world,
                **budget.contract_fields(),
            )
            for name in ("weights", "optimizer"):
                record[name] = str(folder / (name + ".pt"))
                record[name + "_sha256"] = sha(record[name])
            atomic_json(folder / "checkpoint.json", record)
            atomic_json(pointer, record)
        dist.barrier()

    began = time.time()
    for step in range(start_step + 1, until + 1):
        index, weight = epoch_sample(len(windows), step, rank, world, data["seed"])
        ep, start, stop = windows.lookup(index)
        task, row, episode_index = episodes[ep]
        tensors, created = encoder.get(task, row, episode_index, start)
        generator = torch.Generator(device="cuda").manual_seed(27000 + step * world + rank)
        z = tensors["target"].float()
        noise = torch.randn(z.shape, device="cuda", generator=generator)
        sigma = torch.randn((), device="cuda", generator=generator).sigmoid()
        if step % 2 == 0:
            sigma = 0.95 + 0.049 * sigma
        negative = bool(torch.rand((), device="cuda", generator=generator) < 0.2)
        noisy = (1 - sigma) * z + sigma * noise
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = ddp(
                hidden_states=stage1_inputs(noisy, tensors["control_latents"]),
                timestep=sigma.reshape(1) * 1000,
                encoder_hidden_states=tensors[
                    "negative_prompt_embeds" if negative else "prompt_embeds"
                ],
                **{k: tensors[k] for k in history_keys},
                return_dict=False,
            )[0].float()
        loss = (prediction - (noise - z)).square().mean() * weight
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0)
        if not torch.isfinite(grad) or not grad > 0:
            raise ValueError("invalid synchronized gradients")
        if step == start_step + 1:
            control_grad = float(projection.weight.grad[:, 16:32].square().mean().sqrt())
            if not control_grad > 0:
                raise ValueError("control channel has zero gradient")
            atomic_json(
                run / f"gradient_rank{rank}_step{step}.json",
                dict(control_input_grad_rms=control_grad, step=step),
            )
        optimizer.step()
        metrics = torch.tensor([float(loss.detach()), float(grad), float(created)], device="cuda")
        dist.all_reduce(metrics)
        if rank == 0:
            metric = dict(
                step=step,
                loss=float(metrics[0]) / world,
                grad_norm=float(metrics[1]) / world,
                cache_created=int(metrics[2]),
                clips_seen=examples_seen(len(windows), step, world),
                equivalent_dataset_passes=examples_seen(len(windows), step, world) / len(windows),
                elapsed_seconds=time.time() - began,
                max_gpu_memory_gb=torch.cuda.max_memory_allocated() / 2**30,
            )
            with (run / "training_metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(metric) + "\n")
            if step == start_step + 1 or step % 10 == 0:
                print("GIGA_TRAIN_STEP", json.dumps(metric), flush=True)
        if step == start_step + 1 or step == until:
            if torch.equal(before, projection.weight.detach()):
                raise ValueError("optimizer did not change trainable parameters")
            verify_sync(step)
        if budget.should_checkpoint(step, until):
            save_checkpoint(step)
    if rank == 0:
        if args.smoke_updates:
            atomic_json(
                run / "smoke_complete.json", dict(passed=True, steps=until, manifest_sha256=digest)
            )
        elif until == total:
            atomic_json(
                output / "training_complete.json", budget.completion_record(total, output, digest)
            )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
