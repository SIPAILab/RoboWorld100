"""Logical ranks are independent of cluster names and GPU models."""

import os


def rank_route(rank):
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if not 0 <= rank < size:
        raise ValueError("invalid rank")
    return {"rank": rank, "world_size": size}


def policy_identity(global_rank, local_rank):
    if local_rank < 0:
        raise ValueError("invalid local rank")
    return rank_route(global_rank)
