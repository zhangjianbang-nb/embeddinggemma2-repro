"""Distributed-training helpers.

Contrastive training benefits from a large global batch: in-batch negatives
from other ranks are free.  This module initialises the process group, wraps
the model in DDP and gathers embeddings (with gradients) plus duplicate keys
across ranks.
"""

from __future__ import annotations

import datetime
import os
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn


def distributed_available() -> bool:
    return dist.is_available() and dist.is_initialized()


def world_size() -> int:
    return dist.get_world_size() if distributed_available() else 1


def global_rank() -> int:
    return dist.get_rank() if distributed_available() else 0


def is_main_process() -> bool:
    return global_rank() == 0


def setup_distributed(
    backend: Optional[str] = None,
    timeout_minutes: int = 30,
) -> Tuple[int, int, int]:
    """Initialise the default process group from ``torchrun`` env vars.

    Returns ``(rank, world_size, local_rank)``.  Safe to call when the process
    was not launched with ``torchrun`` (returns zeros/ones).
    """

    if not dist.is_available():
        return 0, 1, 0
    if not dist.is_initialized():
        rank = int(os.environ.get("RANK", "0"))
        world = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if world <= 1:
            return rank, world, local_rank
        if backend is None:
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(
            backend=backend,
            timeout=datetime.timedelta(minutes=timeout_minutes),
        )
    return dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", "0"))


def cleanup_distributed() -> None:
    if distributed_available():
        dist.destroy_process_group()


def wrap_ddp(
    model: nn.Module,
    device: torch.device,
    find_unused_parameters: bool = False,
) -> nn.Module:
    """Wrap a model in ``DistributedDataParallel`` when a group is active.

    ``find_unused_parameters`` must stay enabled for this model family: a
    text-only batch skips the vision and audio towers, so DDP would otherwise
    abort on parameters that never received a gradient in that iteration.
    """

    if not distributed_available() or dist.get_world_size() == 1:
        return model
    kwargs = {"find_unused_parameters": bool(find_unused_parameters)}
    if device.type == "cuda":
        kwargs["device_ids"] = [device.index if device.index is not None else torch.cuda.current_device()]
        kwargs["output_device"] = kwargs["device_ids"][0]
    return nn.parallel.DistributedDataParallel(model, **kwargs)


class _AllGatherWithGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        world = dist.get_world_size()
        tensors = [torch.zeros_like(tensor) for _ in range(world)]
        dist.all_gather(tensors, tensor.contiguous())
        ctx.world = world
        ctx.rank = dist.get_rank()
        ctx.local_size = tensor.shape[0]
        return torch.cat(tensors, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        # Every rank computes the same global loss, so summing the gathered
        # gradient over ranks yields ``world_size * dL/d(local slice)``.  DDP's
        # gradient averaging divides by ``world_size`` afterwards, which makes
        # the two factors cancel exactly.
        grad = grad_output.contiguous().clone()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        start = ctx.rank * ctx.local_size
        return grad[start : start + ctx.local_size]


def all_gather_with_grad(tensor: torch.Tensor) -> torch.Tensor:
    """Concatenate ``tensor`` from every rank, preserving autograd."""

    if not distributed_available() or dist.get_world_size() == 1:
        return tensor
    return _AllGatherWithGrad.apply(tensor)


def all_gather_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Concatenate a tensor from every rank without tracking gradients.

    NCCL does not support boolean collectives, so masks are transported as
    ``uint8`` and converted back on arrival.
    """

    if not distributed_available() or dist.get_world_size() == 1:
        return tensor
    was_bool = tensor.dtype == torch.bool
    wire = tensor.to(torch.uint8) if was_bool else tensor
    tensors = [torch.zeros_like(wire) for _ in range(dist.get_world_size())]
    dist.all_gather(tensors, wire.contiguous())
    out = torch.cat(tensors, dim=0)
    return out.to(torch.bool) if was_bool else out


def all_gather_objects(values: Sequence[Any]) -> List[Any]:
    """Gather arbitrary picklable objects from every rank (rank-major order)."""

    if not distributed_available() or dist.get_world_size() == 1:
        return list(values)
    world = dist.get_world_size()
    buckets: List[Optional[List[Any]]] = [None] * world
    dist.all_gather_object(buckets, list(values))
    flat: List[Any] = []
    for bucket in buckets:
        flat.extend(bucket or [])
    return flat


def gather_contrastive_batch(
    query: torch.Tensor,
    positive: torch.Tensor,
    hard_negatives: Optional[torch.Tensor],
    query_keys: Sequence[Any],
    positive_keys: Sequence[Any],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], List[Any], List[Any]]:
    """Gather embeddings and duplicate keys across ranks.

    The returned tensors are rank-major, matching :func:`all_gather_with_grad`.
    Hard negatives are padded to the global maximum count with a zero mask;
    callers must also gather the mask.
    """

    q = all_gather_with_grad(query)
    p = all_gather_with_grad(positive)
    if hard_negatives is not None:
        local_n = hard_negatives.shape[1]
        counts = [local_n] * world_size()
        max_n = max(counts) if counts else 0
        if local_n < max_n:
            pad = hard_negatives.new_zeros(
                (hard_negatives.shape[0], max_n - local_n, hard_negatives.shape[2])
            )
            hard_negatives = torch.cat([hard_negatives, pad], dim=1)
        hn = all_gather_with_grad(hard_negatives)
    else:
        hn = None
    q_keys = all_gather_objects(query_keys)
    p_keys = all_gather_objects(positive_keys)
    return q, p, hn, q_keys, p_keys


__all__ = [
    "all_gather_objects",
    "all_gather_tensor",
    "all_gather_with_grad",
    "cleanup_distributed",
    "distributed_available",
    "gather_contrastive_batch",
    "global_rank",
    "is_main_process",
    "setup_distributed",
    "world_size",
    "wrap_ddp",
]
