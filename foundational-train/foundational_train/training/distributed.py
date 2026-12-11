"""Distributed training helpers (Phase 09).

Minimal DDP wrapper: init process group, shard window indices by rank,
all-reduce validation loss. Actual multi-node runs go to GitHub Actions;
this module is exercised on CPU/gloo in tests.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def init_distributed(backend: str | None = None) -> tuple[int, int, int]:
    """Return (rank, world_size, local_rank). No-op -> (0,1,0) if not launched."""
    if "RANK" not in os.environ:
        return 0, 1, 0
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)
    rank = dist.get_rank()
    return rank, dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))


def shard(indices: list, world_size: int, rank: int) -> list:
    """Deterministic round-robin shard of an index list."""
    return indices[rank::world_size]


def all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    if not dist.is_initialized():
        return t
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t / dist.get_world_size()


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()
