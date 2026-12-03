"""Unweighted checkpoint merging (paper Section 2.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch


def merge_state_dicts(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Average several state dicts; integer buffers come from the first one."""

    if not state_dicts:
        raise ValueError("need at least one state dict")
    keys = set(state_dicts[0])
    for sd in state_dicts[1:]:
        if set(sd) != keys:
            missing = keys - set(sd)
            extra = set(sd) - keys
            raise KeyError(f"state dict mismatch: missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")

    if weights is None:
        weights = [1.0] * len(state_dicts)
    if len(weights) != len(state_dicts):
        raise ValueError("weights must match the number of state dicts")
    total = sum(weights)
    if total <= 0:
        raise ValueError("weights must sum to a positive value")

    merged: Dict[str, torch.Tensor] = {}
    for key in keys:
        first = state_dicts[0][key]
        if not first.is_floating_point():
            merged[key] = first.clone()
            continue
        acc = torch.zeros_like(first, dtype=torch.float32)
        for sd, weight in zip(state_dicts, weights):
            acc += sd[key].float() * weight
        merged[key] = (acc / total).to(first.dtype)
    return merged


def merge_checkpoints(
    paths: Sequence[str],
    output: str,
    weights: Optional[Sequence[float]] = None,
    metadata: Optional[Dict[str, str]] = None,
) -> str:
    """Load safetensors checkpoints, merge them and write a new one."""

    from safetensors.torch import load_file, save_file

    state_dicts = [load_file(path, device="cpu") for path in paths]
    merged = merge_state_dicts(state_dicts, weights)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in merged.items()}, output, metadata=metadata or {})
    return output


__all__ = ["merge_checkpoints", "merge_state_dicts"]
