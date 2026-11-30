"""Frozen action-only device renderers with training-only task statistics."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .cache import atomic_json
from .data import actions

FROZEN = Path(__file__).resolve().parent / "kinematics"
from .kinematics import astribot_codec, flexiv_control, legacy_codec
from .kinematics.controls import (
    CandidateControl,
    fit_aloha_stats,
    fit_simulator_stats,
    fit_umi_stats,
)
from .kinematics.flexiv_relative_action import absolute_to_relative_action
from .kinematics.tianji_adapter import control_frame, to_eepose

VERSIONS = dict(
    ALOHA="aloha_arx_candidate_custom_control_v2",
    Finger="finger_optical_ds_custom_control_v2",
    Gripper="das_relative_ee_control_v1",
    Tianji="tianji_urdf_command16_ee_v1",
    Flexiv="flexiv_virtual_rays_position_gripper_v1",
    Astribot="astribot_fullbody_ee_control_v1",
    UMI="umi_single_relative_custom_control_v1",
    Simulator="simulator_robodojo_x5_custom_control_v1",
)


def calibration(row):
    value = row.get("calibration")
    if value is None and row.get("calibration_path"):
        value = json.loads(Path(row["calibration_path"]).read_text())
    if isinstance(value, dict):
        value = value["cameras"]
    if value is None:
        raise ValueError("Finger requires recorded per-episode calibration/calibration_path")
    # CandidateControl also validates topics, dimensions, model and rays.
    return value


def flexiv_absolute(task, row, relative):
    import pyarrow.parquet as pq

    if "source_path" not in row or "source_episode_index" not in row:
        raise ValueError(
            "Flexiv control requires source_path and source_episode_index from the original parquet"
        )
    path = Path(row["source_path"])
    source_id = int(row["source_episode_index"])
    if not path.is_absolute():
        path = Path(task["source_root"]) / path
    if path.suffix != ".parquet":
        raise ValueError("Flexiv source_path must identify original parquet")
    columns = ["episode_index", "frame_index", "action", "observation.state", "action_is_valid"]
    rows = pq.read_table(
        path, columns=columns, filters=[("episode_index", "=", source_id)]
    ).to_pylist()
    rows.sort(key=lambda r: r["frame_index"])
    if len(rows) != row["frames"] or [r["frame_index"] for r in rows] != list(range(row["frames"])):
        raise ValueError("Flexiv original episode/frame identities do not match canonical RGB")
    if any(not r["action_is_valid"] for r in rows):
        raise ValueError("invalid Flexiv source action")
    raw = np.asarray([r["action"] for r in rows], dtype=np.float64)
    state = np.asarray([r["observation.state"] for r in rows], dtype=np.float64)
    reconstructed = absolute_to_relative_action(state, raw)[:-1].astype(np.float32)
    if relative.shape != reconstructed.shape or not np.allclose(
        relative, reconstructed, atol=2e-6, rtol=1e-5
    ):
        raise ValueError(
            "Flexiv canonical actions differ from original absolute-command conversion"
        )
    return raw[:-1]


def sequence(task, row):
    raw = actions(row, task)
    platform = task["platform"]
    if platform == "Astribot":
        return astribot_codec.integrate_actions("astribot", raw)
    if platform == "Tianji":
        return to_eepose("tianji", raw, FROZEN / "vendor/tianji_wujihand.urdf")
    if platform == "Flexiv":
        return flexiv_absolute(task, row, raw)
    if platform == "Gripper":
        return legacy_codec.integrate_actions("gripper", raw)
    return raw


def source_provenance(task, row):
    raw = actions(row, task)
    result = dict(
        action_array_sha256=hashlib.sha256(memoryview(np.ascontiguousarray(raw))).hexdigest()
    )
    if task["platform"] == "Finger":
        result["calibration_sha256"] = hashlib.sha256(
            json.dumps(calibration(row), sort_keys=True).encode()
        ).hexdigest()
    return result


def prepare_statistics(tasks, output, manifest_sha, runtime_sha):
    path = Path(output) / "control_stats.json"
    if path.exists():
        existing = json.loads(path.read_text())
        if (
            existing.get("manifest_sha256") != manifest_sha
            or existing.get("runtime_sha256") != runtime_sha
        ):
            raise ValueError("refusing changed statistics inputs in an existing run")
        for task in tasks:
            recorded = existing["tasks"][task["task_id"]]["source_provenance"]
            for row in task["splits"]["training"]:
                if recorded[str(row["source_id"])] != source_provenance(task, row):
                    raise ValueError("canonical action array or recorded calibration changed")
        return existing
    result = dict(manifest_sha256=manifest_sha, runtime_sha256=runtime_sha, tasks={})
    for task in tasks:
        platform = task["platform"]
        rows = task["splits"]["training"]
        seqs = [sequence(task, row) for row in rows]
        if platform == "ALOHA":
            stats = fit_aloha_stats([dict(role="training", actions=a) for a in seqs])
        elif platform in ("UMI", "Simulator"):
            fit = fit_umi_stats if platform == "UMI" else fit_simulator_stats
            stats = fit([dict(role="training", actions=a) for a in seqs])
        elif platform == "Astribot":
            stats = astribot_codec.fit_stats(seqs)
        elif platform in ("Tianji", "Flexiv"):
            stats = flexiv_control.fit_stats(seqs)
        elif platform == "Finger":
            stats = legacy_codec.fit_stats(
                [legacy_codec.integrate_actions("finger", a) for a in seqs]
            )
            for row, raw in zip(rows, seqs):
                CandidateControl("finger", raw, stats, calibration(row))
        else:
            stats = legacy_codec.fit_stats(seqs)
        result["tasks"][task["task_id"]] = dict(
            adapter=VERSIONS[platform],
            stats=stats,
            fit_source="selected100trainingepisodes_only",
            source_ids=[r["source_id"] for r in rows],
            source_provenance={str(r["source_id"]): source_provenance(task, r) for r in rows},
        )
        print("GIGA_CONTROL_STATS_READY", task["task_id"], platform, flush=True)
    atomic_json(path, result)
    return result


class ControlRenderer:
    def __init__(self, tasks, statistics):
        self.tasks = {t["task_id"]: t for t in tasks}
        self.statistics = statistics["tasks"]

    @lru_cache(maxsize=64)
    def episode(self, task_id, episode_index):
        task = self.tasks[task_id]
        row = task["splits"]["training"][episode_index]
        seq = sequence(task, row)
        stats = self.statistics[task_id]["stats"]
        if task["platform"] in ("ALOHA", "Finger", "UMI", "Simulator"):
            return CandidateControl(
                task["platform"].lower(),
                seq,
                stats,
                calibration(row) if task["platform"] == "Finger" else None,
            )
        return seq

    def frames(self, task_id, episode_index, start, count=33):
        task = self.tasks[task_id]
        row = task["splits"]["training"][episode_index]
        indices = legacy_codec.transition_indices(row["frames"] - 1, start, count)
        seq = self.episode(task_id, episode_index)
        if task["platform"] in ("ALOHA", "Finger", "UMI", "Simulator"):
            result = np.stack(list(seq.frames(start, count)))
        else:
            stats = self.statistics[task_id]["stats"]
            h, w = task["resolution"]
            if task["platform"] == "Gripper":
                result = np.stack(
                    [legacy_codec.render_frame(seq, int(i), stats, h, w) for i in indices]
                )
            elif task["platform"] == "Astribot":
                result = np.stack(
                    [astribot_codec.render_frame(seq, int(i), stats, h, w) for i in indices]
                )
            else:
                result = np.stack([control_frame(seq[i], stats, h, w) for i in indices])
        if result.shape != (count, *task["resolution"], 3):
            raise ValueError("control renderer differs from canonical model canvas")
        return result
