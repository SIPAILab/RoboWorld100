"""Eight synchronous collectors with additive reference KL and constrained actions."""

import gc
import hashlib
import json
import os
import random
import shutil
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from .config import checkpoint_contract
from .environment import Environment, OfficialReward, make_provider
from .metrics import (
    EpisodeMetrics,
    buffer_metrics,
    create_logger,
    log_continuity_penalty,
    log_reference_kl,
)
from .mlp_checkpoint import learner_state_dict, restore_learner_state
from .models import Dino, ResidualNoisePolicy, WristPi05, build_sac, policy_batch, seed_all
from .schedule import crossed, expected_updates, rank_episodes, round_updates


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n")
    os.replace(tmp, path)


def timing_event(root, event, started, **details):
    # Diagnostics are local artifacts, never additions to the W&B allowlist.
    record = dict(event=event, rank=dist.get_rank(), seconds=time.monotonic() - started, **details)
    from .telemetry import record_timing

    record_timing(event, record["seconds"], rank=record["rank"], **details)
    with (root / f"events_rank_{dist.get_rank()}.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def fingerprint(module):
    digest = hashlib.sha256()
    for k, v in sorted(module.state_dict().items()):
        digest.update(k.encode())
        digest.update(v.detach().cpu().float().numpy().tobytes())
    return digest.hexdigest()


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None,
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def broadcast_actor(actor):
    # Include buffers: actor normalization state must not drift across ranks.
    for value in actor.state_dict().values():
        dist.broadcast(value, src=0)


def gather(value):
    output = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(value, output, dst=0)
    return output


def save_checkpoint(
    cfg, algorithm, actor, env, obs, raw, root, completed_evals, initial_actor, tracker
):
    rank = dist.get_rank()
    stage = root / "checkpoints" / f"snapshot_{raw:09d}"
    stage.mkdir(parents=True, exist_ok=True)
    state = rng_state()
    from .topology import rank_route

    torch.save(
        dict(
            contract_id=cfg.tianji.contract_id,
            raw=raw,
            rng=state,
            environment=env.state_dict(),
            observation=obs,
            completed_evals=completed_evals,
            placement=rank_route(rank),
            reward_url=cfg.runtime.reward_urls[rank % len(cfg.runtime.reward_urls)],
        ),
        stage / f"rank_{rank}.pt",
    )
    if rank == 0:
        payload = learner_state_dict(checkpoint_contract(cfg), algorithm, raw)
        payload.update(
            wandb_run_id=root.name,
            initial_actor=initial_actor,
            completed_evals=completed_evals,
            episode_tracker=tracker.state_dict(),
            placement_manifest={
                p.name: json.loads(p.read_text())
                for p in sorted((root / "topology").glob("*.json"))
                if not p.name.endswith("_memory.json")
            },
        )
        torch.save(payload, stage / "learner.pt")
        # Native algorithm checkpoint: warm_start/evaluate, never exact resume.
        from types import SimpleNamespace

        from roboworld100.applications.in_model_rl.rpl.runners.serial_runner import SerialRunner

        runner = SimpleNamespace(
            save_dir=str(root / "checkpoints/algorithm"),
            algorithm=algorithm,
            total_env_steps=raw,
            total_episodes_completed=len(tracker.tracker.completed_rewards),
            logger=None,
        )
        from .config import algorithm_metadata

        SerialRunner._save_checkpoint(runner, str(raw), metadata=algorithm_metadata(cfg))
    dist.barrier()
    if rank == 0:
        # Re-open every serialized part before publishing/deleting a predecessor.
        # Hashes alone would bless an unreadable or incomplete serialization.
        for path in sorted(stage.glob("*.pt")):
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
            verified = torch.load(path, map_location="cpu", weights_only=False)
            if path.name == "learner.pt":
                contract = checkpoint_contract(cfg)
                assert verified["checkpoint_compatibility_id"] == cfg.tianji.contract_id
                assert verified["contract_sha256"] == contract.contract_sha256
                assert verified["physical_steps"] == raw
                replay = verified["replay"]
                assert replay["action"].shape == (replay["size"], 32)
                assert len(replay["info"]) == replay["size"]
                preview = random.Random()
                preview.setstate(verified["python_random_state"])
                sample = (
                    preview.sample(range(replay["size"]), algorithm.batch_size)
                    if replay["size"] >= algorithm.batch_size
                    else preview.choices(range(replay["size"]), k=algorithm.batch_size)
                )
                assert sample == verified["next_sample_indices"]
            else:
                assert verified["contract_id"] == cfg.tianji.contract_id and verified["raw"] == raw
                from .detector import ConsecutiveDetector

                detector = ConsecutiveDetector.from_state(verified["environment"]["detector"])
                assert detector.last_raw == verified["environment"]["raw"]
            del verified
        hashes = {p.name: sha256_file(p) for p in sorted(stage.glob("*.pt"))}
        assert len(hashes) == dist.get_world_size() + 1
        atomic_json(
            stage / "COMPLETE", dict(contract_id=cfg.tianji.contract_id, raw=raw, hashes=hashes)
        )
        latest = stage.parent / "latest"
        old = latest.resolve() if latest.exists() else None
        link = stage.parent / "latest.new"
        link.symlink_to(stage.name, target_is_directory=True)
        os.replace(link, latest)
        if old and old != stage and old.parent == stage.parent and old.name.startswith("snapshot_"):
            shutil.rmtree(old)
    dist.barrier()
    restore_rng(state)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def restore_checkpoint(cfg, algorithm, actor, env, root, tracker):
    rank = dist.get_rank()
    latest = root / "checkpoints/latest"
    manifest = json.loads((latest / "COMPLETE").read_text())
    assert manifest["contract_id"] == cfg.tianji.contract_id
    name = f"rank_{rank}.pt"
    if sha256_file(latest / name) != manifest["hashes"][name]:
        raise ValueError("rank snapshot hash mismatch")
    local = torch.load(latest / name, map_location="cpu", weights_only=False)
    assert local["contract_id"] == cfg.tianji.contract_id
    from .topology import rank_route

    assert local["placement"] == rank_route(rank)
    initial_actor = None
    if rank == 0:
        if sha256_file(latest / "learner.pt") != manifest["hashes"]["learner.pt"]:
            raise ValueError("learner hash mismatch")
        payload = torch.load(latest / "learner.pt", map_location="cpu", weights_only=False)
        assert payload["wandb_run_id"] == root.name
        assert payload["replay"]["action"].shape == (payload["replay"]["size"], 32)
        assert restore_learner_state(checkpoint_contract(cfg), algorithm, payload) == local["raw"]
        initial_actor = payload["initial_actor"]
        tracker.load_state_dict(payload["episode_tracker"])
    broadcast_actor(actor)
    env.load_state_dict(local["environment"])
    restore_rng(local["rng"])
    return local["observation"], local["raw"], local["completed_evals"], initial_actor


def evaluate(cfg, actor, env, root, raw, wandb_logger, smoke=False, episodes=None):
    from .video import verify_h264_mp4
    from .visualization import save_curve_video

    policy = ResidualNoisePolicy(actor) if actor is not None else None
    saved_rng = rng_state()
    started = time.monotonic()
    seed_all(int(cfg.env.eval_seed) + dist.get_rank())
    env.serial = 0  # Identical Cosmos seed schedule at every checkpoint.
    out = root / "evaluations" / f"physical_steps_{raw:09d}"
    rows = []
    episodes = list(cfg.tianji.eval_episodes) if episodes is None else list(episodes)
    try:
        for episode in rank_episodes(episodes, dist.get_rank(), dist.get_world_size()):
            episode_started = time.monotonic()
            # Keep each episode's original rank/serial seed even if another
            # episode on this rank was excluded from the evaluation set.
            env.serial = episodes.index(episode) // dist.get_world_size()
            obs = env.reset(episode)
            curve = []
            while env.raw < (30 if smoke else cfg.env.max_episode_steps):
                noise = None
                if policy is not None:
                    latent, *_ = policy.sample(
                        policy_batch(obs, next(actor.parameters()).device), deterministic=True
                    )
                    noise = latent.cpu().numpy()[0]
                obs, reward, done, trunc, info = env.step(noise, raw // (5 * dist.get_world_size()))
                assert not done
                curve.append(info)
            rollout_seconds = time.monotonic() - episode_started
            video_started = time.monotonic()
            video = out / "videos" / f"episode_{episode:03d}.mp4"
            save_curve_video(
                video,
                np.stack(env.frames),
                wrist_pair_frames=np.stack(env.history),
                curve_raw_steps=[v["raw_steps"] for v in curve],
                progress=[v["progress"] for v in curve],
                success_probability=[v["success_probability"] for v in curve],
                fps=10,
                max_steps=cfg.env.max_episode_steps,
                episode_index=episode,
                terminated=env.success,
                truncated=env.raw == cfg.env.max_episode_steps,
                success_threshold=cfg.tianji.detector.threshold,
                detection_signal="success_probability",
                detection_family="all_consecutive",
                detection_window=cfg.tianji.detector.required,
                detection_required=cfg.tianji.detector.required,
                minimum_raw_step=cfg.tianji.detector.minimum_raw_step,
            )
            probe = verify_h264_mp4(video, expected_frames=env.raw + 1)
            row = dict(
                episode=episode,
                raw_steps=env.raw,
                success=env.success,
                rollout_seconds=rollout_seconds,
                video_and_probe_seconds=time.monotonic() - video_started,
                max_progress=max(v["progress"] for v in curve),
                final_progress=curve[-1]["progress"],
                reward=sum(-1 + v["progress"] for v in curve),
                curve=curve,
                video=probe,
            )
            row["regularized_reward"] = sum(v["training_reward"] for v in curve)
            atomic_json(out / f"episode_{episode:03d}.json", row)
            rows.append(row)
        all_rows = gather(rows)
        if dist.get_rank() == 0:
            rows = sorted([r for group in all_rows for r in group], key=lambda r: r["episode"])
            assert [r["episode"] for r in rows] == episodes
            summary = dict(
                success_rate=float(np.mean([r["success"] for r in rows])),
                mean_max_progress=float(np.mean([r["max_progress"] for r in rows])),
                mean_final_progress=float(np.mean([r["final_progress"] for r in rows])),
                avg_reward=float(np.mean([r["reward"] for r in rows])),
                avg_steps=float(np.mean([r["raw_steps"] for r in rows])),
                num_eval_episodes=len(rows),
                episode_rollout_seconds=[r["rollout_seconds"] for r in rows],
                episode_video_seconds=[r["video_and_probe_seconds"] for r in rows],
                seconds=time.monotonic() - started,
            )
            from .smoothness import evaluation_motion_metrics

            summary.update(evaluation_motion_metrics(rows))
            atomic_json(
                out / "report.json",
                dict(
                    contract_id=cfg.tianji.contract_id,
                    raw_steps=raw,
                    episodes=rows,
                    summary=summary,
                ),
            )
            if wandb_logger:
                wandb_logger.log(summary, step=raw, prefix="eval")
            print(json.dumps({"event": "eval_complete", "raw": raw, **summary}), flush=True)
        dist.barrier()
    finally:
        restore_rng(saved_rng)


def run(cfg, run_dir, *, device=None, **options):
    """Run one torchrun collector per rank. CPU collectors use Gloo."""
    if "LOCAL_RANK" not in os.environ:
        raise ValueError("Launch the learner with torchrun, one process per collector")
    local_rank = int(os.environ["LOCAL_RANK"])
    if device is None:
        device = torch.device("cuda", local_rank)
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=45)
    )
    try:
        if dist.get_world_size() != cfg.training.num_envs:
            raise ValueError("torchrun world size must equal training.num_envs")
        return _collect(cfg, run_dir, device=device, local_rank=local_rank, **options)
    finally:
        dist.destroy_process_group()


def _collect(
    cfg,
    run_dir,
    *,
    device,
    local_rank,
    resume=False,
    smoke=False,
    algorithm_checkpoint=None,
    load_mode=None,
    target_raw=None,
    base=False,
    environment=None,
    frozen_generator=None,
    score_prefix=None,
):
    from roboworld100.applications.in_model_rl.rpl.runners.serial_runner import SerialRunner

    if resume and (algorithm_checkpoint or load_mode):
        raise ValueError("full resume and algorithm checkpoint loading are distinct")
    if algorithm_checkpoint or load_mode:
        SerialRunner.validate_checkpoint_load(
            algorithm_checkpoint,
            load_mode,
            num_rollouts=0 if load_mode == "evaluate" else cfg.training.num_rollouts,
        )
    if base and (resume or algorithm_checkpoint or load_mode or target_raw):
        raise ValueError(
            "base evaluates native Pi0.5 noise without a learner checkpoint or training budget"
        )
    rank = dist.get_rank()
    from .topology import policy_identity

    policy_identity(rank, local_rank)
    root = Path(run_dir).resolve()
    if not resume and root.exists() and any(root.iterdir()):
        raise ValueError("fresh run directory must be empty")
    dist.barrier()
    root.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        OmegaConf.save(cfg, root / "config.local.yaml")
    # One rank validates shared assets, then propagates failures to every peer.
    validation = [None]
    if rank == 0:
        try:
            from .preflight import validate

            validate(cfg)
            for collector in range(dist.get_world_size()):
                ready = Path(cfg.runtime.exchange_root) / f"cosmos_{collector}" / "ready.json"
                service = json.loads(ready.read_text())
                if (
                    service["run_id"] != root.name
                    or service["rank"] != collector
                    or service["model_identity"] != cfg.assets.world_identity
                    or service["stats_sha256"] != cfg.assets.world_stats_sha256
                ):
                    raise ValueError("world service identity mismatch")
        except Exception as exc:
            validation[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(validation, src=0)
    if validation[0]:
        raise RuntimeError(validation[0])
    # Exercise the actual cross-node transport before expensive frozen weights.
    # Literal tensors use no RNG and do not alter actor initialization/sampling.
    phase = time.monotonic()
    probe = torch.tensor([rank], dtype=torch.int64, device=device)
    gathered = [torch.empty_like(probe) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, probe)
    assert [int(value.item()) for value in gathered] == list(range(dist.get_world_size()))
    dist.broadcast(probe, src=0)
    assert probe.item() == 0
    del probe, gathered
    timing_event(root, "collective_preflight", phase)
    seed_all(int(cfg.training.seed))
    phase = time.monotonic()
    decoder = WristPi05(cfg, device) if frozen_generator is None else frozen_generator
    timing_event(root, "pi05_load", phase)
    phase = time.monotonic()
    dino = Dino(cfg, device)
    timing_event(root, "dino_load", phase)
    provider = make_provider(cfg)
    reward = (
        OfficialReward(cfg.runtime.reward_urls[rank % len(cfg.runtime.reward_urls)])
        if score_prefix is None
        else score_prefix
    )
    common = dict(
        cfg=cfg,
        rank=rank,
        provider=provider,
        decoder=decoder,
        dino=dino,
        reward=reward,
        exchange=Path(cfg.runtime.exchange_root) / f"cosmos_{rank}",
        run_id=root.name,
    )
    env_factory = Environment if environment is None else environment
    eval_env = env_factory(**common, mode="eval")
    if base:
        evaluate(cfg, None, eval_env, root, 0, None, smoke)
        return
    phase = time.monotonic()
    algorithm = build_sac(cfg, device)
    actor = algorithm.actor
    timing_event(root, "sac_build", phase)
    if rank != 0:
        algorithm = None
        gc.collect()
        torch.cuda.empty_cache()
    broadcast_actor(actor)
    update_origin = 0
    if algorithm_checkpoint:
        manifest = json.loads((algorithm_checkpoint / "checkpoint_manifest.json").read_text())
        from .config import validate_algorithm_metadata

        validate_algorithm_metadata(manifest.get("metadata", {}), cfg)
        if rank == 0:
            SerialRunner.load_checkpoint(algorithm, algorithm_checkpoint, load_mode=load_mode)
            update_origin = algorithm._n_updates
        broadcast_actor(actor)
    frozen_versions = [p._version for m in (decoder.policy, dino.model) for p in m.parameters()]
    initial_actor = fingerprint(actor) if rank == 0 else None
    # Independent rollout streams do not share rank-0 replay/learner randomness.
    if rank:
        seed_all(int(cfg.dsrl.actor_seed) + rank)
    env = env_factory(**common)
    obs = env.reset()
    raw = 0
    completed = []
    tracker = EpisodeMetrics(dist.get_world_size()) if rank == 0 else None
    if resume:
        phase = time.monotonic()
        obs, raw, completed, initial_actor = restore_checkpoint(
            cfg, algorithm, actor, env, root, tracker
        )
        timing_event(root, "full_resume", phase, raw=raw)
    wandb_logger = None
    if rank == 0:
        state = rng_state()
        wandb_logger = create_logger(cfg, root, resume)
        algorithm.logger = wandb_logger
        if resume:
            update_origin = algorithm._n_updates - expected_updates(
                raw, 640 if smoke else int(cfg.online_algorithm.learning_starts)
            )
        restore_rng(state)
    if load_mode == "evaluate":
        evaluation_step = SerialRunner.checkpoint_evaluation_step(algorithm_checkpoint)
        evaluate(cfg, actor, eval_env, root, evaluation_step, wandb_logger, smoke)
        if wandb_logger:
            wandb_logger.finish()
        return
    if raw == 0:
        evaluate(cfg, actor, eval_env, root, 0, wandb_logger, smoke)
        completed.append(0)
    warmup = 640 if smoke else int(cfg.online_algorithm.learning_starts)
    target = (2000 if resume else 1960) if smoke else (target_raw or cfg.training.num_rollouts)
    if target % (5 * dist.get_world_size()) or target <= raw:
        raise ValueError("target must exceed current step and align with the collection round")
    if rank == 0:
        wandb_logger.log_hparams(
            {
                "tianji/smoke": smoke,
                "tianji/collection_budget": target,
                "tianji/warmup_physical_steps": warmup,
                "tianji/eval_horizon": 30 if smoke else cfg.env.max_episode_steps,
            }
        )
    if rank == 0:
        algorithm.learning_starts = warmup
        algorithm.config.learning_starts = warmup
    collection_started = time.monotonic()
    policy = ResidualNoisePolicy(actor)
    while raw < target:
        started = time.monotonic()
        noise, *_ = policy.sample(policy_batch(obs, device))
        z = noise.detach().cpu().numpy()[0]
        next_obs, reward, done, truncated, info = env.step(z, raw // (5 * dist.get_world_size()))
        item = dict(
            obs=obs,
            action=z,
            reward=reward,
            next_obs=next_obs,
            done=done,
            truncated=truncated,
            episode_id=env.episode_id,
            step_in_episode=info["chunk_index"],
            timestamp=time.time(),
            info=info,
        )
        items = gather(item)
        pre_raw = raw
        raw += 5 * dist.get_world_size()
        learn_start = time.monotonic()
        metrics = []
        regularization_rows = []
        if rank == 0:
            for insertion_offset, i in enumerate(items):
                data = dict(i)
                audit = data.pop("info")
                algorithm.buffer.add(**data)
                algorithm.buffer.buffer[
                    (algorithm.buffer._write_pos - 1) % algorithm.buffer.capacity
                ].info = {
                    **audit,
                    "relabeled_reward": audit["progress"],
                    "success_prob": audit["success_probability"],
                    "env_reward": audit.get("env_reward", -1.0),
                    "training_reward": i["reward"],
                    "global_insertion_index": pre_raw // 5 + insertion_offset,
                }
            updates = round_updates(pre_raw, raw, warmup)
            if updates:
                for _ in range(updates):
                    m = algorithm.train_step(
                        logging_prefix="online/policy", rollout_step=max(pre_raw, warmup)
                    )
                    if not m or not all(np.isfinite(v) for v in m.values() if np.isscalar(v)):
                        raise RuntimeError("nonfinite SAC update")
                    metrics.append(m)
                    regularization_rows.append(
                        dict(update=algorithm._n_updates, **algorithm.last_regularization)
                    )
                    log_reference_kl(wandb_logger, algorithm)
                controller_metrics = algorithm.finish_collection_round(regularization_rows)
                wandb_logger.log(
                    {k: v for k, v in controller_metrics.items() if k.startswith("reference_")},
                    step=algorithm._n_updates,
                    prefix="online/policy",
                )
                if controller_metrics["kl_controller_at_upper_bound"]:
                    print(
                        json.dumps(dict(event="kl_budget_warning", raw=raw, **controller_metrics)),
                        flush=True,
                    )
            assert algorithm._n_updates == update_origin + expected_updates(raw, warmup)
            log_continuity_penalty(wandb_logger, items, raw)
            for event in tracker.ingest(items, raw):
                wandb_logger.log(buffer_metrics(algorithm.buffer), step=raw, prefix="buffer")
                wandb_logger.log(event, step=raw, prefix="train")
        broadcast_actor(actor)
        learn_seconds = time.monotonic() - learn_start
        obs = env.reset() if done or truncated else next_obs
        seconds = time.monotonic() - started
        if rank == 0:
            timing = {
                key: float(max(i["info"][key] for i in items))
                for key in ("pi05_seconds", "cosmos_seconds", "world_seconds", "reward_seconds")
            }
            row = dict(
                raw=raw,
                transitions=len(algorithm.buffer),
                updates=algorithm._n_updates,
                round_seconds=seconds,
                update_8_seconds=learn_seconds,
                **timing,
            )
            row["regularization"] = regularization_rows
            row["kl_controller"] = algorithm.controller_state_dict()
            row["action_control"] = [
                dict(
                    rank=r,
                    **{
                        k: i["info"][k]
                        for k in (
                            "action_correction_cost",
                            "action_correction_penalty",
                            "action_corrected_fraction",
                            "action_max_step_rad",
                            "task_reward",
                            "training_reward",
                            "velocity_cost",
                            "acceleration_cost",
                            "velocity_penalty",
                            "acceleration_penalty",
                            "smoothness_penalty",
                        )
                    },
                )
                for r, i in enumerate(items)
            ]
            if "velocity_excess_penalty" in items[0]["info"]:
                for audit, item in zip(row["action_control"], items):
                    audit.update(
                        {
                            k: item["info"][k]
                            for k in (
                                "velocity_excess_cost",
                                "acceleration_excess_cost",
                                "velocity_excess_penalty",
                                "acceleration_excess_penalty",
                                "noise",
                            )
                        }
                    )
            if "success_bonus" in items[0]["info"]:
                for audit, item in zip(row["action_control"], items):
                    audit.update({k: item["info"][k] for k in ("env_reward", "success_bonus")})
            row["collectors"] = [
                dict(
                    rank=r,
                    **{
                        k: i["info"][k]
                        for k in (
                            "episode_index",
                            "chunk_index",
                            "raw_steps",
                            "pi05_seconds",
                            "cosmos_seconds",
                            "world_seconds",
                            "reward_seconds",
                            "total_seconds",
                        )
                    },
                )
                for r, i in enumerate(items)
            ]
            row["sac_update_timings"] = [
                dict(
                    update=algorithm._n_updates - len(metrics) + j + 1,
                    **{
                        k: float(v)
                        for k, v in m.items()
                        if k.startswith("time_") or k == "train_step_total_time_s"
                    },
                )
                for j, m in enumerate(metrics)
            ]
            with (root / "rounds.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps({"event": "round", **row}), flush=True)
        if pre_raw < warmup <= raw:
            timing_event(root, "warmup_complete", collection_started, raw=raw, transitions=raw // 5)
        if (
            (crossed(pre_raw, raw, cfg.eval.eval_freq) or raw == target)
            and raw not in completed
            and not smoke
        ):
            evaluate(cfg, actor, eval_env, root, raw, wandb_logger)
            completed.append(raw)
        if crossed(pre_raw, raw, cfg.training.save_interval) or raw in completed or raw == target:
            phase = time.monotonic()
            save_checkpoint(
                cfg, algorithm, actor, env, obs, raw, root, completed, initial_actor, tracker
            )
            timing_event(root, "checkpoint", phase, raw=raw)
    if frozen_versions != [
        p._version for m in (decoder.policy, dino.model) for p in m.parameters()
    ]:
        raise RuntimeError("frozen backbone changed")
    if smoke and not resume:
        before = fingerprint(actor)
        obs, restored, completed, initial_actor = restore_checkpoint(
            cfg, algorithm, actor, env, root, tracker
        )
        assert restored == raw and fingerprint(actor) == before
    local = dict(
        rank=rank,
        valid_transitions=raw // (5 * dist.get_world_size()),
        frozen_backbone_unchanged=True,
        exchange_clean=not env.world.pending_files(),
        gpu_peak=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        gpu_total=torch.cuda.get_device_properties(device).total_memory
        if device.type == "cuda"
        else None,
    )
    states = gather(local)
    if rank == 0:
        status = dict(
            contract_id=cfg.tianji.contract_id,
            complete=True,
            smoke=smoke,
            raw_steps=raw,
            transitions=len(algorithm.buffer),
            sac_updates=algorithm._n_updates,
            actor_updated=fingerprint(actor) != initial_actor,
            finite_losses=True,
            resume_verified=bool(resume or smoke),
            ranks=states,
            completed_evals=completed,
        )
        assert all(r["exchange_clean"] for r in states)
        if algorithm._n_updates > 0:
            assert status["actor_updated"]
        atomic_json(root / "training_status.json", status)
        if not smoke:
            a = json.loads((root / "evaluations/physical_steps_000000000/report.json").read_text())[
                "summary"
            ]
            b = json.loads(
                (root / f"evaluations/physical_steps_{target:09d}/report.json").read_text()
            )["summary"]
            status["positive_performance"] = (
                b["success_rate"] - a["success_rate"] >= 0.10
                and b["mean_max_progress"] - a["mean_max_progress"] >= 0.05
            )
            atomic_json(root / "training_status.json", status)
        wandb_logger.finish()
    dist.barrier()


if __name__ == "__main__":
    from .cli import main

    main()
