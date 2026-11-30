"""Full evaluation/long-rollout native generation, initial real image only."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .cache import atomic_json, sha
from .contracts import validate_initial_history, validate_manifest


def decoded_frame_count(padded):
    if padded < 33 or padded % 33:
        raise ValueError("positive multiple of33 required")
    return (padded - 1) // 4 * 4 + 1


def padded_control_length(length):
    if length < 1:
        raise ValueError("empty episode")
    padded = (length + 32) // 33 * 33
    while decoded_frame_count(padded) < length:
        padded += 33
    return padded


def assigned_rows(tasks, worker, workers=8, split_name=None):
    if not 0 <= worker < workers:
        raise ValueError("worker outside declared worker pool")
    all_rows = []
    for task in tasks:
        for split, count in [("evaluation", 20), ("long_rollout", 5)]:
            if split_name and split != split_name:
                continue
            rows = task["splits"][split]
            if len(rows) != count:
                raise ValueError("exactly20evaluation+5long_rollout per task required")
            all_rows.extend((task, split, row) for row in rows)
    if len({(t["task_id"], str(r["source_id"])) for t, _, r in all_rows}) != len(all_rows):
        raise ValueError("duplicate held-out source identity")
    # Deterministic length-balanced assignment, independent of invocation order.
    loads = [0] * workers
    selected = []
    for item in sorted(
        all_rows, key=lambda x: (-x[2]["frames"], x[0]["task_id"], str(x[2]["source_id"]))
    ):
        target = min(range(workers), key=lambda index: (loads[index], index))
        loads[target] += padded_control_length(item[2]["frames"])
        if target == worker:
            selected.append(item)
    return selected


def write_mp4(path, frames, fps):
    import av

    temp = path.with_name(path.stem + ".partial.mp4")
    height, width = frames.shape[1:3]
    with av.open(str(temp), "w") as container:
        stream = container.add_stream("libx264", rate=int(fps))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast", "threads": "1"}
        for image in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(temp)) as container:
        stream = container.streams.video[0]
        if float(stream.average_rate) != fps:
            raise ValueError("encoded video FPS differs from canonical timeline")
        count = 0
        for frame in container.decode(video=0):
            if (frame.height, frame.width) != (height, width):
                raise ValueError("encoded video shape mismatch")
            count += 1
        if count != len(frames):
            raise ValueError("encoded video frame count mismatch")
    temp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--platform",
        choices=["ALOHA", "Tianji", "Flexiv", "Finger", "Gripper", "Astribot", "UMI", "Simulator"],
    )
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--split", choices=["evaluation", "long_rollout"])
    args = parser.parse_args(argv)
    data = json.loads(args.manifest.read_text())
    tasks = validate_manifest(data, args.platform)
    if len({t["platform"] for t in tasks}) != 1:
        raise ValueError("one device per trained model required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    assigned = assigned_rows(tasks, args.worker, args.workers, args.split)
    digest = sha(args.manifest)
    weights = args.checkpoint / "weights.pt" if args.checkpoint.is_dir() else args.checkpoint
    record_path = weights.parent / "checkpoint.json"
    checkpoint = json.loads(record_path.read_text())
    weight_sha = sha(weights)
    if checkpoint["weights_sha256"] != weight_sha or checkpoint["manifest_sha256"] != digest:
        raise ValueError("checkpoint checksum or canonical manifest mismatch")
    training_root = next((p for p in weights.parents if (p / "control_stats.json").exists()), None)
    if training_root is None:
        raise ValueError("complete exported training package with control statistics required")
    statistics = json.loads((training_root / "control_stats.json").read_text())
    contract = json.loads((training_root / "training_contract.json").read_text())
    if sha(training_root / "control_stats.json") != contract["control_stats_sha256"]:
        raise ValueError("training control statistics changed")
    if statistics["manifest_sha256"] != digest:
        raise ValueError("control statistics come from a different canonical manifest")
    generation_runtime_sha = sha(__file__)
    import numpy as np
    import torch
    from PIL import Image

    from .control_adapter import ControlRenderer
    from .data import video_window
    from .native import configuration, make_model, make_pipe

    torch.set_grad_enabled(False)
    torch.cuda.set_device(args.worker if torch.cuda.device_count() > 1 else 0)
    # Render held-out rows through the same frozen adapter, never fitting stats.
    renderer_tasks = []
    row_indices = {}
    for task in tasks:
        held = task["splits"]["evaluation"] + task["splits"]["long_rollout"]
        renderer_tasks.append(dict(task, splits={"training": held}))
        row_indices.update(
            {(task["task_id"], str(row["source_id"])): index for index, row in enumerate(held)}
        )
    renderer = ControlRenderer(renderer_tasks, statistics)
    model, audit = make_model(torch.bfloat16, weights)
    model.eval()
    pipe = make_pipe(model)
    config = configuration()
    atomic_json(
        output / "_metadata" / f"load_audit_worker{args.worker}.json",
        dict(audit, manifest_sha256=digest, gpu=torch.cuda.get_device_name()),
    )
    original = pipe.stage1_sample
    state = {}

    def traced_sample(**kwargs):
        h, w = state["resolution"]
        if kwargs["control_latents"].shape != (1, 16, 9, h // 8, w // 8):
            raise ValueError("wrong full-rollout control geometry")
        if state["sections"] == 0:
            validate_initial_history(kwargs)
        else:
            if not torch.equal(
                kwargs["latents_history_short"][:, :, 1:], state["previous"][:, :, -1:]
            ):
                raise ValueError("history is not previous generated latent")
            state["generated_history_checks"] += 1
        result = original(**kwargs)
        if result.shape != (1, 16, 9, h // 8, w // 8) or not torch.isfinite(result).all():
            raise ValueError("invalid generated section")
        state["previous"] = result.detach()
        state["sections"] += 1
        if state["sections"] == 1 or state["sections"] % 5 == 0:
            print("GIGA_ROLLOUT_SECTION", state["name"], state["sections"], flush=True)
        return result

    pipe.stage1_sample = traced_sample
    pairs = []
    for task, split, row in assigned:
        name = (
            task["task_id"] + "_" + hashlib.sha256(str(row["source_id"]).encode()).hexdigest()[:20]
        )
        folder = output / task["task_id"] / split
        folder.mkdir(parents=True, exist_ok=True)
        raw_path = folder / (name + ".npz")
        gt_mp4 = folder / (name + "_gt.mp4")
        pred_mp4 = folder / (name + "_pred.mp4")
        receipt_path = output / "_metadata" / "receipts" / (name + ".json")
        pair = dict(
            task_id=task["task_id"],
            split=split,
            episode_id=row["episode_id"],
            source_id=row["source_id"],
            prompt=task["prompt"],
            raw_npz=str(raw_path),
            gt_mp4=str(gt_mp4),
            pred_mp4=str(pred_mp4),
            frames=row["frames"],
            fps=task["fps"],
            source_episode_path=row["episode_path"],
            model="giga",
            platform=args.platform,
            **({"stored_shape": row["stored_shape"]} if "stored_shape" in row else {}),
            checkpoint_sha256=weight_sha,
            checkpoint_sha256_or_receipt=weight_sha,
            seed=42,
        )
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["manifest_sha256"] != digest or receipt["checkpoint_sha256"] != weight_sha:
                raise ValueError("existing rollout provenance mismatch")
            if receipt["generation_runtime_sha256"] != generation_runtime_sha:
                raise ValueError("existing rollout used a different generation implementation")
            for path in (raw_path, gt_mp4, pred_mp4):
                if sha(path) != receipt["file_sha256"][str(path)]:
                    raise ValueError("rollout checksum mismatch")
            pairs.append(pair)
            continue
        h, w = task["resolution"]
        gt = video_window(row, task, 0, row["frames"])
        controls = renderer.frames(
            task["task_id"], row_indices[(task["task_id"], str(row["source_id"]))], 0, row["frames"]
        )
        padded = padded_control_length(row["frames"])
        control_images = [Image.fromarray(frame) for frame in controls]
        control_images.extend([control_images[-1]] * (padded - len(control_images)))
        del controls
        state.clear()
        state.update(
            name=name,
            resolution=[h, w],
            sections=0,
            generated_history_checks=0,
            started=time.time(),
        )
        generated = pipe(
            prompt=task["prompt"],
            negative_prompt=config.data_config.negative_prompt,
            image=Image.fromarray(gt[0]),
            control_video=control_images,
            num_frames=padded,
            height=h,
            width=w,
            num_inference_steps=20,
            guidance_scale=5.0,
            use_dynamic_shifting=True,
            time_shift_type="exponential",
            history_sizes=[16, 2, 1],
            latent_window_size=9,
            is_keep_x0=True,
            use_kv_cache=False,
            use_dmd=False,
            vae_decode_type="default",
            generator=torch.Generator(device="cuda").manual_seed(42),
            output_type="np",
        ).frames[0]
        if (
            generated.shape != (decoded_frame_count(padded), h, w, 3)
            or not np.isfinite(generated).all()
        ):
            raise ValueError("native generated frame coverage mismatch")
        if (
            state["sections"] != padded // 33
            or state["generated_history_checks"] != state["sections"] - 1
        ):
            raise ValueError("full generated-history audit incomplete")
        np.multiply(generated, 255, out=generated)
        np.rint(generated, out=generated)
        np.clip(generated, 0, 255, out=generated)
        pred = generated[: row["frames"]].astype(np.uint8)
        del generated, control_images
        if pred.shape != gt.shape:
            raise ValueError("GT/Pred alignment mismatch")
        gt_sha = hashlib.sha256(memoryview(np.ascontiguousarray(gt))).hexdigest()
        pred_sha = hashlib.sha256(memoryview(np.ascontiguousarray(pred))).hexdigest()
        temp = raw_path.with_suffix(".partial.npz")
        with temp.open("wb") as stream:
            np.savez_compressed(stream, gt=gt, pred=pred, fps=np.asarray(task["fps"]))
        with np.load(temp, allow_pickle=False) as stored:
            for key, expected in [("gt", gt_sha), ("pred", pred_sha)]:
                array = stored[key]
                if (
                    array.dtype != np.uint8
                    or array.shape != gt.shape
                    or hashlib.sha256(memoryview(np.ascontiguousarray(array))).hexdigest()
                    != expected
                ):
                    raise ValueError("raw NPZ readback differs from generated arrays")
        del array
        temp.replace(raw_path)
        write_mp4(gt_mp4, gt, task["fps"])
        write_mp4(pred_mp4, pred, task["fps"])
        receipt = dict(
            pair,
            passed=True,
            model="giga",
            device=task["platform"],
            manifest_sha256=digest,
            generation_runtime_sha256=generation_runtime_sha,
            resolution=[h, w],
            gt_frames_sha256=gt_sha,
            pred_frames_sha256=pred_sha,
            sections=state["sections"],
            generated_history_checks=state["generated_history_checks"],
            no_real_history=True,
            file_sha256={str(path): sha(path) for path in (raw_path, gt_mp4, pred_mp4)},
            elapsed_seconds=time.time() - state["started"],
            seed_policy="one_cuda_generator_seed42_per_source_native_draw_order",
        )
        atomic_json(receipt_path, receipt)
        pairs.append(pair)
        print("GIGA_ROLLOUT_COMPLETE", name, row["frames"], flush=True)
        state.clear()
        del gt, pred
        torch.cuda.empty_cache()
    atomic_json(
        output / f"pairs.{args.split or 'all'}.worker{args.worker}.json",
        dict(
            pairs=pairs,
            passed=True,
            worker=args.worker,
            manifest_sha256=digest,
            checkpoint_sha256=weight_sha,
        ),
    )


if __name__ == "__main__":
    main()
