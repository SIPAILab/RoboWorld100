"""Verify the common held-out cohort and allow only the initial RGB/state boundary."""

import json
from pathlib import Path

import numpy as np

from .adapter import initial_state, observation_hashes, validate_frame

EVAL_INDICES = (*range(120, 140, 2), *range(141, 161, 2))


def load_initial(row):
    with np.load(row["initial_npz"], allow_pickle=False) as archive:
        if set(archive.files) != {"frame", "state"}:
            raise ValueError("Initial archive may contain only frame and state")
        frame = validate_frame(archive["frame"])
        state = initial_state(archive["state"])
    if row["frame_index"] not in (0, 1):
        raise ValueError("Expected initial frame 0 or 1")
    if any(row[k] != v for k, v in observation_hashes(frame, state).items()):
        raise ValueError("Initial observation differs from the shared cohort")
    return frame, state


def load_cohort(path, task, *, strict_paper=False):
    """Validate held-out observations, optionally requiring the published cohort."""
    path = Path(path)
    cohort = json.loads(path.read_text())
    rows = cohort["evaluation"]
    if cohort["task"] != task or not rows:
        raise ValueError("Expected a nonempty evaluation split for this task")
    ids = {str(r["source_id"]) for r in rows}
    indices = {r["source_episode_index"] for r in rows}
    if len(ids) != len(rows) or len(indices) != len(rows) or ids & {"", "None"}:
        raise ValueError("Expected unique evaluation sources and indices")
    if strict_paper:
        expected = {i: int(task == "wipe_whiteboard" and i == 138) for i in EVAL_INDICES}
        if {r["source_episode_index"]: r["frame_index"] for r in rows} != expected:
            raise ValueError("Expected the published evaluation cohort and first-valid frames")
    for arm in ("policy", "task_centered", "play"):
        if ids.intersection(map(str, cohort["training_source_ids"][arm])):
            raise ValueError("Held-out initialization overlaps training")
    for row in rows:
        row["initial_npz"] = str((path.parent / row["initial_npz"]).resolve())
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
