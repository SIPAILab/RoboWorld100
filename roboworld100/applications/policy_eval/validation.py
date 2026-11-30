"""Verify the common held-out cohort and allow only the initial RGB/state boundary."""

import json
from pathlib import Path

import numpy as np

from .adapter import initialized, validate_frame
from .bridge import observation_hashes

EVAL_INDICES = (
    120,
    122,
    124,
    126,
    128,
    130,
    132,
    134,
    136,
    138,
    141,
    143,
    145,
    147,
    149,
    151,
    153,
    155,
    157,
    159,
)


def load_initial(row):
    with np.load(row["initial_npz"], allow_pickle=False) as archive:
        if set(archive.files) != {"frame", "state"}:
            raise ValueError("Initial archive may contain only frame and state")
        frame = validate_frame(archive["frame"])
        state = archive["state"].astype(np.float32)
    if state.shape != (16,) or not np.isfinite(state).all() or not initialized(state):
        raise ValueError("Invalid initial proprioception")
    if row["frame_index"] not in (0, 1):
        raise ValueError("Expected initial frame 0 or 1")
    if any(row[k] != v for k, v in observation_hashes(frame, state).items()):
        raise ValueError("Initial observation differs from the shared cohort")
    return frame, state


def load_cohort(path, task):
    path = Path(path)
    cohort = json.loads(path.read_text())
    rows = cohort["evaluation"]
    if cohort["task"] != task or sorted(r["source_episode_index"] for r in rows) != list(
        EVAL_INDICES
    ):
        raise ValueError("Expected the task's canonical 20 evaluation episodes")
    ids = {r["source_id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("Duplicate evaluation source")
    for arm in ("policy", "task_centered", "play"):
        if ids.intersection(cohort["training_source_ids"][arm]):
            raise ValueError("Held-out initialization overlaps training")
    for row in rows:
        row["initial_npz"] = str((path.parent / row["initial_npz"]).resolve())
        expected = int(task == "wipe_whiteboard" and row["source_episode_index"] == 138)
        if row["frame_index"] != expected:
            raise ValueError("Incorrect first-valid frame for evaluation episode")
        load_initial(row)
    return rows


def verify_paired_initials(task_centered, play):
    """Verify actual initial pixels, state and policy inputs before comparing trials."""

    def fingerprints(rows):
        result = {}
        for row in rows:
            source = row["source_id"]
            if source in result:
                raise ValueError("Duplicate paired source")
            result[source] = (
                row["frame_index"],
                row["initial"]["rgb_sha256"],
                row["initial"]["state_sha256"],
                row["policy_checkpoint"],
                row["policy_prompt"],
                row["world_prompt"],
            )
        return result

    first = fingerprints(task_centered)
    if not first or first != fingerprints(play):
        raise ValueError("Different paired initial observations or policy conditions")
    return sorted(first)
