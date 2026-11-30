"""Index actual source windows and verify full-batch, exact epoch exposure."""

from collections import Counter

from roboworld100.models.cosmos3.contracts import permutation

from .protocol import Protocol


def dense_windows(crops, transitions=32):
    return [
        (crop["source_id"], crop["crop_start"] + offset)
        for crop in crops
        for offset in range(crop["frames"] - transitions)
    ]


def epoch_batches(windows, protocol=Protocol()):
    size = protocol.global_batch
    if not windows or len(windows) % size:
        raise ValueError("Dense window count must fill complete global batches")
    for epoch in range(protocol.epochs):
        order = permutation(len(windows), epoch, protocol.training_seed)
        for i in range(0, len(order), size):
            yield [windows[j] for j in order[i : i + size]]


def verify_exposure(windows, completed_batches, protocol=Protocol()):
    """Pass the post-update window IDs from each completed optimizer batch to audit a run."""
    expected = set(windows)
    size = protocol.global_batch
    if len(expected) != len(windows) or not expected or len(expected) % size:
        raise ValueError("Expected unique windows in full global batches")
    seen = Counter()
    updates = 0
    for batch in completed_batches:
        if len(batch) != size:
            raise ValueError("Incomplete global batch")
        seen.update(map(tuple, batch))
        updates += 1
        if updates % (len(expected) // size) == 0:
            if seen.keys() != expected or any(n != 1 for n in seen.values()):
                raise ValueError("Missing or repeated window within epoch")
            seen.clear()
    if updates * size != protocol.epochs * len(expected) or seen:
        raise ValueError("Incorrect number of completed optimizer steps")
    samples = updates * size
    frames = len(expected) + protocol.window_transitions * len({ep for ep, _ in expected})
    return dict(
        unique_windows=len(expected),
        distinct_frames=frames,
        distinct_transitions=frames - len({ep for ep, _ in expected}),
        updates=updates,
        sample_exposures=samples,
        frame_exposures=samples * (protocol.window_transitions + 1),
        transition_exposures=samples * protocol.window_transitions,
        padded_slots=0,
    )
