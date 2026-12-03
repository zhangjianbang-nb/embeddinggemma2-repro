"""Optimizer and learning-rate schedule."""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

import torch
import torch.nn as nn


def create_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.Optimizer:
    """AdamW with decay on matrices and no decay on norms, biases and embeddings."""

    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and "embed_tokens" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)


class CosineWithWarmup:
    """Linear warmup followed by cosine decay to ``min_lr_ratio``."""

    def __init__(self, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        self.warmup_steps = max(0, warmup_steps)
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio

    def __call__(self, step: int) -> float:
        """Return the multiplier for ``step`` (0-based, completed steps)."""

        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def state_dict(self) -> dict:
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr_ratio": self.min_lr_ratio,
        }

    def load_state_dict(self, state: dict) -> None:
        self.warmup_steps = int(state.get("warmup_steps", self.warmup_steps))
        self.total_steps = int(state.get("total_steps", self.total_steps))
        self.min_lr_ratio = float(state.get("min_lr_ratio", self.min_lr_ratio))


def clip_grad_norm(model: nn.Module, max_norm: float) -> float:
    """Clip gradients and return the pre-clip total norm."""

    params: Iterable[torch.Tensor] = [p for p in model.parameters() if p.grad is not None]
    return float(torch.nn.utils.clip_grad_norm_(list(params), max_norm))


def set_lr(optimizer: torch.optim.Optimizer, base_lr: float, factor: float) -> float:
    lr = base_lr * factor
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


__all__ = ["CosineWithWarmup", "clip_grad_norm", "create_optimizer", "set_lr"]
