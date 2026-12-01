"""Physical steps, replay transitions and updates are separate clocks."""


def expected_updates(raw, warmup=25000):
    if raw < 0 or raw % 5 or warmup < 0 or warmup % 5:
        raise ValueError("invalid physical-step clock")
    return max(0, (raw - warmup) // 5)


def round_updates(before, after, warmup):
    if after < before:
        raise ValueError("physical clock moved backwards")
    return expected_updates(after, warmup) - expected_updates(before, warmup)


def crossed(before, after, interval):
    if interval <= 0:
        raise ValueError("invalid interval")
    return before // interval < after // interval


def rank_episodes(episodes, rank, world_size):
    if not 0 <= rank < world_size:
        raise ValueError("invalid rank")
    return list(episodes)[rank::world_size]
