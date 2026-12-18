"""Index actual source windows and verify full-batch, exact epoch exposure."""

from roboworld100.models.sampling import dense_starts, permutation

from .protocol import Protocol


def dense_windows(crops, transitions=32):
    return [
        (crop["source_id"], crop["crop_start"] + offset)
        for crop in crops
        for offset in dense_starts(crop["frames"], transitions)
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
    # Full batches fix the epoch length, so a duplicate necessarily displaces a window.
    seen = set()
    updates = 0
    for batch in completed_batches:
        if len(batch) != size:
            raise ValueError("Incomplete global batch")
        seen.update(map(tuple, batch))
        updates += 1
        if updates % (len(expected) // size) == 0:
            if seen != expected:
                raise ValueError("Missing or repeated window within epoch")
            seen.clear()
    if updates * size != protocol.epochs * len(expected) or seen:
        raise ValueError("Incorrect number of completed optimizer steps")
    samples = updates * size
    episodes = len({ep for ep, _ in expected})
    frames = len(expected) + protocol.window_transitions * episodes
    return dict(
        unique_windows=len(expected),
        distinct_frames=frames,
        distinct_transitions=frames - episodes,
        updates=updates,
        sample_exposures=samples,
        frame_exposures=samples * (protocol.window_transitions + 1),
        transition_exposures=samples * protocol.window_transitions,
        padded_slots=0,
    )
