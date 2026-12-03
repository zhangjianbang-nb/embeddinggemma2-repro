"""Attention backends shared by the text and vision towers.

The reference Gemma 4 / EmbeddingGemma 2 checkpoints run with PyTorch's
scaled-dot-product attention (SDPA).  Reproducing that kernel choice matters
numerically: an eager ``softmax(QK^T)V`` is mathematically equivalent but
accumulates in a different order, and the difference grows through the stack.
This module exposes a small dispatcher so the towers can use SDPA when the
device supports it and fall back to the portable eager implementation.

All tensors use the ``[batch, heads, seq, head_dim]`` layout.  Masks are
additive float tensors (``-inf``/``finfo.min`` for blocked positions) or
boolean tensors with PyTorch's SDPA convention (``True`` = keep).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from .norm import repeat_kv


def resolve_attention_backend(requested: Optional[str], device: torch.device) -> str:
    """Pick a usable attention backend for ``device``.

    ``requested`` may be ``None``/``"auto"``, ``"sdpa"``, ``"eager"`` or
    ``"flash"``.  Flash attention is only selected on CUDA when the installed
    PyTorch build exposes it; otherwise the request degrades to SDPA/eager.
    """

    if requested in (None, "", "auto"):
        if device.type == "cuda":
            return "sdpa"
        if device.type == "mps":
            return "sdpa"
        return "sdpa" if hasattr(F, "scaled_dot_product_attention") else "eager"
    requested = requested.lower()
    if requested == "flash":
        if device.type != "cuda":
            return "sdpa"
        return "flash"
    if requested == "sdpa":
        return "sdpa" if hasattr(F, "scaled_dot_product_attention") else "eager"
    if requested == "eager":
        return "eager"
    raise ValueError(f"unknown attention backend: {requested!r}")


def _sdpa_supports_enable_gqa() -> bool:
    try:
        import inspect

        return "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
    except (TypeError, ValueError):
        return False


_HAS_ENABLE_GQA = _sdpa_supports_enable_gqa()


def sdpa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    num_key_value_groups: int = 1,
) -> torch.Tensor:
    """SDPA with optional grouped-query attention.

    ``num_key_value_groups`` is used only when the installed PyTorch does not
    support ``enable_gqa``; otherwise the KV heads are broadcast by SDPA.
    """

    if _HAS_ENABLE_GQA and num_key_value_groups > 1:
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=True,
        )
    else:
        key = repeat_kv(key, num_key_value_groups)
        value = repeat_kv(value, num_key_value_groups)
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
        )
    return output


def eager_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    num_key_value_groups: int = 1,
    training: bool = False,
) -> torch.Tensor:
    """Portable ``softmax(QK^T / sqrt(d)) V`` implementation."""

    key = repeat_kv(key, num_key_value_groups)
    value = repeat_kv(value, num_key_value_groups)
    if scale is None:
        scale = query.shape[-1] ** -0.5
    logits = torch.matmul(query, key.transpose(2, 3)) * scale
    if is_causal:
        seq_q, seq_k = logits.shape[-2:]
        causal = torch.ones(seq_q, seq_k, dtype=torch.bool, device=logits.device).tril()
        logits = logits.masked_fill(~causal, torch.finfo(logits.dtype).min)
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            logits = logits.masked_fill(~attention_mask, torch.finfo(logits.dtype).min)
        else:
            logits = logits + attention_mask
    weights = F.softmax(logits, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout_p, training=training)
    return torch.matmul(weights, value)


def attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    num_key_value_groups: int = 1,
    backend: str = "sdpa",
    training: bool = False,
) -> torch.Tensor:
    """Dispatch to the requested backend, falling back to eager on failure."""

    if backend == "sdpa":
        try:
            return sdpa_attention(
                query,
                key,
                value,
                attention_mask=attention_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                num_key_value_groups=num_key_value_groups,
            )
        except (RuntimeError, NotImplementedError):
            # Some backends (notably older MPS builds) reject additive masks
            # or grouped heads.  Eager is always available.
            return eager_attention(
                query,
                key,
                value,
                attention_mask=attention_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                num_key_value_groups=num_key_value_groups,
                training=training,
            )
    if backend == "flash":
        # Flash attention is exposed through SDPA's fused kernels in recent
        # PyTorch; the dispatcher above already selected SDPA on CUDA.
        return sdpa_attention(
            query,
            key,
            value,
            attention_mask=attention_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            num_key_value_groups=num_key_value_groups,
        )
    return eager_attention(
        query,
        key,
        value,
        attention_mask=attention_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
        scale=scale,
        num_key_value_groups=num_key_value_groups,
        training=training,
    )


__all__ = [
    "attention_forward",
    "eager_attention",
    "resolve_attention_backend",
    "sdpa_attention",
]
