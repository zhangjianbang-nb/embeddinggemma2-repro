"""Checkpoint save/load helpers."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def save_training_state(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    step: int,
    config: Any,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a resumable training checkpoint (weights + optimizer + step)."""

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "config": asdict(config) if hasattr(config, "__dataclass_fields__") else dict(config),
        "extra": extra or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_training_state(
    path: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(payload["model"], strict=strict)
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload


def save_weights(model: nn.Module, path: str, metadata: Optional[Dict[str, str]] = None) -> None:
    """Save only model weights in safetensors format."""

    from safetensors.torch import save_file

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    save_file(state, path, metadata=metadata or {})


def load_weights(model: nn.Module, path: str, strict: bool = True, device: str = "cpu"):
    from safetensors.torch import load_file

    state = load_file(path, device=device)
    return model.load_state_dict(state, strict=strict)


__all__ = [
    "load_training_state",
    "load_weights",
    "save_training_state",
    "save_weights",
]
