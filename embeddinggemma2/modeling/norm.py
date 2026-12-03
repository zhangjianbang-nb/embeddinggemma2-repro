"""Normalisation layers and small shared building blocks."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Gemma-style RMSNorm.

    The normalisation is computed in float32 and the learned scale is applied
    afterwards (matching the reference implementation).  ``with_scale=False``
    is used for the value-path norm in attention and for the modality
    adapters, which have no learnable scale in the public checkpoint.
    """

    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if with_scale:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def _norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        mean_squared = hidden_states.pow(2).mean(-1, keepdim=True) + self.eps
        # pow(-0.5) rather than rsqrt keeps the compiler-visible form used by
        # the reference JAX/Transformers implementation.
        return hidden_states * torch.pow(mean_squared, -0.5)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = self._norm(hidden_states.float())
        if self.with_scale:
            normed = normed * self.weight.float()
        return normed.type_as(hidden_states)


def _act_fn(name: str):
    if name in ("gelu_pytorch_tanh", "gelu"):
        return lambda x: F.gelu(x, approximate="tanh")
    if name == "silu":
        return F.silu
    if name == "relu":
        return F.relu
    raise ValueError(f"unsupported activation: {name}")


ACT2FN = {
    "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "gelu": lambda x: F.gelu(x, approximate="tanh"),
    "silu": F.silu,
    "relu": F.relu,
}


class ClippableLinear(nn.Module):
    """Linear layer with optional input/output clamping.

    Gemma 4's vision and audio towers ship calibrated clamp ranges as scalar
    buffers (``input_min``/``input_max``/``output_min``/``output_max``).  The
    buffers are persistent so that the public checkpoint loads exactly.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        use_clipped_linears: bool = False,
    ):
        super().__init__()
        self.use_clipped_linears = use_clipped_linears
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        if use_clipped_linears:
            self.register_buffer("input_min", torch.tensor(-float("inf")))
            self.register_buffer("input_max", torch.tensor(float("inf")))
            self.register_buffer("output_min", torch.tensor(-float("inf")))
            self.register_buffer("output_max", torch.tensor(float("inf")))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.input_min, self.input_max)
        hidden_states = self.linear(hidden_states)
        if self.use_clipped_linears:
            hidden_states = torch.clamp(hidden_states, self.output_min, self.output_max)
        return hidden_states


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half of the hidden dimensions, the standard RoPE helper."""

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to ``q`` and ``k``.

    ``cos``/``sin`` have shape ``[batch, seq, head_dim]``.  ``unsqueeze_dim``
    is 1 for the usual ``[batch, heads, seq, head_dim]`` layout.
    """

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def apply_multidimensional_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
    unsqueeze_dim: int = 2,
) -> torch.Tensor:
    """Apply axial (2-D) RoPE, splitting the channel dimension per axis.

    The vision tower uses ``position_ids`` with last dimension 2 (x, y).  The
    channels are split evenly across the axes and each part is rotated with
    the corresponding frequency block.  This mirrors
    ``apply_multidimensional_rope`` in Gemma 4.
    """

    ndim = position_ids.shape[-1]
    num_channels = x.shape[-1]
    per_dim = 2 * (num_channels // (2 * ndim))
    if per_dim <= 0:
        raise ValueError(
            f"invalid axial RoPE: num_channels={num_channels}, ndim={ndim}"
        )
    split_sizes = [per_dim] * ndim
    x_parts = torch.split(x, split_sizes, dim=-1)
    cos_parts = torch.split(cos, split_sizes, dim=-1)
    sin_parts = torch.split(sin, split_sizes, dim=-1)
    out = [
        apply_rotary_pos_emb(x_parts[i], x_parts[i], cos_parts[i], sin_parts[i], unsqueeze_dim)[0]
        for i in range(ndim)
    ]
    return torch.cat(out, dim=-1)


class RotaryEmbedding(nn.Module):
    """Standard RoPE with a fixed base (theta)."""

    def __init__(self, head_dim: int, theta: float = 10_000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        # position_ids: [batch, seq]
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.to(x.device)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(x.dtype)
        sin = emb.sin().to(x.dtype)
        return cos, sin


class AxialRotaryEmbedding(nn.Module):
    """2-D axial RoPE for the vision tower (theta=100 by default).

    ``head_dim // 4`` frequencies are shared by the height and width axes.
    The recomposed layout is ``[H, H, W, W]``, matching Gemma 4.
    """

    def __init__(self, head_dim: int, theta: float = 100.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (theta ** (torch.arange(0, spatial_dim, 2).float() / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        # position_ids: [..., 2]; frequencies per axis: [..., head_dim//2]
        freqs = position_ids[..., None].float() * self.inv_freq.to(x.device)
        cos = freqs.cos()
        sin = freqs.sin()
        # Interleave the two axes as H-H-W-W, matching Gemma 4.  ``cos`` has
        # shape [..., 2, head_dim // 4]; select the axis dim, not the last one.
        cos_h, cos_w = cos[..., 0, :], cos[..., 1, :]
        sin_h, sin_w = sin[..., 0, :], sin[..., 1, :]
        cos = torch.cat([cos_h, cos_h, cos_w, cos_w], dim=-1)
        sin = torch.cat([sin_h, sin_h, sin_w, sin_w], dim=-1)
        return cos.to(x.dtype), sin.to(x.dtype)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key/value heads to match the number of query heads (GQA)."""

    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, seq_len, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


def build_bidirectional_mask(
    attention_mask: Optional[torch.Tensor],
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
    sliding_window: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Build an additive bidirectional attention mask.

    ``attention_mask`` is ``[batch, seq]`` with 1 for valid tokens.  When
    ``sliding_window`` is set, position ``q`` may attend to ``kv`` iff
    ``abs(q - kv) <= sliding_window`` (the paper's radius convention).
    """

    if attention_mask is None and sliding_window is None:
        return None

    mask = torch.zeros((seq_len, seq_len), device=device, dtype=torch.bool)
    if sliding_window is not None:
        q = torch.arange(seq_len, device=device)[:, None]
        kv = torch.arange(seq_len, device=device)[None, :]
        mask = (q - kv).abs() > sliding_window

    additive = torch.zeros((seq_len, seq_len), device=device, dtype=dtype)
    additive = additive.masked_fill(mask, torch.finfo(dtype).min)

    if attention_mask is not None:
        # padding: query positions are irrelevant, key positions are masked.
        pad = attention_mask.to(device).bool()
        additive = additive[None, None, :, :].expand(attention_mask.shape[0], 1, seq_len, seq_len).clone()
        additive = additive.masked_fill(~pad[:, None, None, :], torch.finfo(dtype).min)
        return additive
    return additive[None, None, :, :]
