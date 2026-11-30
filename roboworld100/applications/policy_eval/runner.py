"""Run a frozen policy against one simulator with a shared, checksum-bound evaluation cohort."""

import json
import os
import socket
import subprocess
import sys
from contextlib import contextmanager
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from roboworld100.models.base import ROOT, write_json

from .adapter import validate_actions
from .bridge import frame_hash, horizons, observation_hashes
from .validation import load_cohort, load_initial, verify_paired_initials


def rollout(initial, policy, env, prompt, *, seed=42, total_steps=300):
    frame, state = env.reset(*initial)
    policy.reset(seed)
    frames, states, commands, segments = [frame], [state], [], []
    for i, horizon in enumerate(horizons(total_steps)):
        fingerprint = observation_hashes(frame, state)
        actions = validate_actions(policy.act(frame.copy(), state.copy(), prompt, horizon), horizon)
        generated, state = env.step(actions, seed + i)
        frame = generated[-1]
        segments.append(
            dict(
                input=fingerprint,
                output=observation_hashes(frame, state),
                actions_sha256=frame_hash(actions),
                world_seed=seed + i,
                horizon=horizon,
            )
        )
        commands.extend(actions)
        frames.extend(generated)
        states.extend(actions)
    return np.stack(frames), np.stack(states), np.stack(commands), segments


class RemotePolicy:
    def __init__(self, channel):
        self.channel = channel

    def request(self, message):
        self.channel.send(message)
        if not self.channel.poll(900):
            raise TimeoutError("Timed out waiting for pi0.5")
        return self.channel.recv()

    def reset(self, seed):
        self.request(dict(reset_seed=seed))

    def act(self, frame, state, prompt, horizon):
        digest, actions = self.request(
            dict(frame=frame, state=state, prompt=prompt, horizon=horizon)
        )
        if digest != observation_hashes(frame, state):
            raise ValueError("Policy reply refers to another observation")
        return actions


@contextmanager
def policy_process(plan):
    parent, child = socket.socketpair()
    with Connection(parent.detach()) as channel, child:
        cmd = [
            plan.get("policy_python") or sys.executable,
            "-m",
            "roboworld100.applications.policy_eval.policy_worker",
            "--fd",
            str(child.fileno()),
            "--checkpoint",
            plan["policy_checkpoint"],
            "--device",
            plan["policy_device"],
        ]
        if plan.get("policy_tokenizer"):
            cmd.extend(["--tokenizer", plan["policy_tokenizer"]])
        with subprocess.Popen(cmd, pass_fds=(child.fileno(),)) as process:
            child.close()
            try:
                yield RemotePolicy(channel)
                channel.send(None)
                if process.wait(timeout=60):
                    raise RuntimeError("Policy worker exited unsuccessfully")
            finally:
                if process.poll() is None:
                    process.kill()


def export_episode(directory, initial, policy, env, prompt, row, plan):
    video, states, actions, segments = rollout(
        initial, policy, env, prompt, total_steps=plan["total_steps"], seed=plan["seed"]
    )
    directory.mkdir()
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "640x352",
            "-framerate",
            "10",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(directory / "rollout.mp4"),
        ],
        input=memoryview(video),
        check=True,
    )
    np.save(directory / "actions.npy", actions)
    np.save(directory / "states.npy", states)
    write_json(
        directory / "rollout.json",
        dict(
            source_id=row["source_id"],
            frame_index=row["frame_index"],
            initial=observation_hashes(*initial),
            segments=segments,
            policy_checkpoint=plan["policy_checkpoint"],
            world_checkpoint=plan["world_checkpoint"],
            policy_prompt=prompt,
            world_prompt=plan["world_prompt"],
        ),
    )


def run_pair(plan, play_checkpoint, play_stats, output):
    """Evaluate both checkpoints against one cohort and compare actual initial receipts."""
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty paired rollout directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "paired"
        run(plan, stage / "task_centered")
        run(dict(plan, world_checkpoint=play_checkpoint, world_stats=play_stats), stage / "play")
        receipts = {}
        for arm in ("task_centered", "play"):
            receipts[arm] = [
                json.loads(p.read_text()) for p in sorted((stage / arm).glob("*/rollout.json"))
            ]
        sources = verify_paired_initials(receipts["task_centered"], receipts["play"])
        write_json(stage / "paired_initials.json", dict(task=plan["task"], sources=sources))
        stage.replace(output)


def worker(plan):
    import torch.distributed as dist

    from .world_worker import load_world

    output = Path(plan["stage"])
    rows = load_cohort(plan["cohort"], plan["task"])
    work = output / "cosmos"
    work.mkdir()
    try:
        with policy_process(plan) as policy:
            env = load_world(
                plan["world_checkpoint"],
                plan["world_stats"],
                plan["world_prompt"],
                plan["cosmos_assets"],
                work,
            )
            for row in rows:
                directory = output / f"episode_{row['source_episode_index']:03d}"
                export_episode(
                    directory, load_initial(row), policy, env, plan["policy_prompt"], row, plan
                )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(plan, output):
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Choose a new or empty rollout directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "rollouts"
        stage.mkdir()
        file = Path(tmp) / "plan.json"
        write_json(file, dict(plan, stage=str(stage)))
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=1",
                "-m",
                __name__,
                str(file),
            ],
            env=env,
            check=True,
        )
        stage.replace(output)


if __name__ == "__main__":
    worker(json.loads(Path(sys.argv[1]).read_text()))
