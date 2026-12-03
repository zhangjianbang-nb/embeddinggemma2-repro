"""Checkpoint save/load helpers."""

from __future__ import annotations

import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def _rng_state() -> Dict[str, Any]:
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_training_state(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    step: int,
    config: Any,
    extra: Optional[Dict[str, Any]] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    rng_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a resumable training checkpoint atomically.

    The checkpoint includes model/optimizer/scheduler/scaler state, the global
    step, the training config and RNG state.  Writing to a temporary file and
    renaming it prevents a crash mid-write from leaving a truncated checkpoint
    that ``resume`` would silently treat as step 0.
    """

    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None and hasattr(scheduler, "state_dict") else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "config": asdict(config) if hasattr(config, "__dataclass_fields__") else dict(config),
        "extra": extra or {},
        "rng": rng_state or _rng_state(),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, target)


def load_training_state(
    path: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str = "cpu",
    strict: bool = True,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    restore_rng: bool = True,
) -> Dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(payload["model"], strict=strict)
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    if restore_rng:
        _restore_rng(payload.get("rng"))
    return payload


def save_weights(model: nn.Module, path: str, metadata: Optional[Dict[str, str]] = None) -> None:
    """Save only model weights in safetensors format."""

    from safetensors.torch import save_file

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    state = {k: v.detach().contiguous().cpu() for k, v in model.state_dict().items()}
    # ``torch.compile`` wraps the module and prefixes every key; strip it so
    # compiled and uncompiled checkpoints stay interchangeable.
    prefix = "_orig_mod."
    if state and all(k.startswith(prefix) for k in state):
        state = {k[len(prefix):]: v for k, v in state.items()}
    save_file(state, temporary, metadata=metadata or {})
    os.replace(temporary, target)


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
