"""Deterministic dense windows and one-based distributed optimizer steps."""

import bisect
import random
from functools import lru_cache
from itertools import accumulate

SEED = 20260920
CHUNK_LENGTH = 32


def dense_starts(frames, transitions=CHUNK_LENGTH):
    if not isinstance(frames, int) or transitions < 1 or frames <= transitions:
        raise ValueError("episode shorter than one complete window")
    return range(frames - transitions)


class DenseWindowIndex:
    """Prefix sums support both contiguous and segmented starts without flattening."""

    def __init__(self, lengths=(), transitions=CHUNK_LENGTH, *, starts=None):
        self.transitions = transitions
        self.starts = (
            list(starts) if starts is not None else [dense_starts(n, transitions) for n in lengths]
        )
        self.ends = list(accumulate(map(len, self.starts)))
        if not self.ends or not self.ends[-1]:
            raise ValueError("empty training windows")

    def __len__(self):
        return self.ends[-1]

    def lookup(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect.bisect_right(self.ends, index)
        offset = index - (self.ends[episode - 1] if episode else 0)
        start = self.starts[episode][offset]
        return episode, start, start + self.transitions + 1


def steps_per_epoch(count, world):
    if count <= 0 or world <= 0:
        raise ValueError("positive count and world required")
    return (count + world - 1) // world


@lru_cache(maxsize=2)
def permutation(count, epoch, seed=SEED):
    order = list(range(count))
    random.Random(seed + epoch).shuffle(order)
    return order


def epoch_sample(count, step, rank, world, seed=SEED):
    if step < 1 or not 0 <= rank < world:
        raise ValueError("invalid step or rank")
    epoch, batch = divmod(step - 1, steps_per_epoch(count, world))
    position = batch * world + rank
    valid = min(world, count - batch * world)
    return permutation(count, epoch, seed)[position % count], (
        world / valid if position < count else 0.0
    )


def examples_seen(count, step, world):
    epoch, batch = divmod(step, steps_per_epoch(count, world))
    return epoch * count + min(batch * world, count)


def segments_for(episode):
    segments = episode.get("segments")
    if not segments:
        raise ValueError("Ego episode requires explicit reconstruction segments")
    cursor = 0
    for segment in segments:
        start, end = int(segment["start"]), int(segment["end_exclusive"])
        if start != cursor or end <= start or int(segment["frames"]) != end - start:
            raise ValueError(
                "Ego segments must exactly cover concatenated exported frames in order"
            )
        for key in ("source_indices", "source_timestamps_ns"):
            if len(segment[key]) != end - start:
                raise ValueError(f"Ego segment {key} length mismatch")
        cursor = end
    if cursor != int(episode["frames"]):
        raise ValueError("Ego segments do not cover all exported frames")
    return segments


def valid_starts(episode):
    expected = [
        start
        for segment in segments_for(episode)
        for start in range(int(segment["start"]), int(segment["end_exclusive"]) - CHUNK_LENGTH)
    ]
    actual = list(map(int, episode["valid_start_indices32"]))
    if actual != expected or int(episode["valid_windows32"]) != len(expected):
        raise ValueError(
            "Ego valid_start_indices32 must enumerate every and only within-segment dense window"
        )
    return actual


def resolution_pair(resolution):
    if isinstance(resolution, str):
        import re

        match = re.fullmatch(r"h([0-9]+)w([0-9]+)", resolution)
        if not match:
            raise ValueError(f"invalid resolution {resolution}")
        resolution = tuple(map(int, match.groups()))
    if (
        not isinstance(resolution, (list, tuple))
        or len(resolution) != 2
        or any(not isinstance(n, int) or n <= 0 or n % 16 for n in resolution)
    ):
        raise ValueError("resolution must be positive height and width multiples of 16")
    return tuple(resolution)
