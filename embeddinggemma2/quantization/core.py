"""Low-level quantization primitives.

Two backbone schemes from the paper are implemented:

* ``Q4_0`` -- int4 weights in blocks of 32 with one scale per block and a
  zero-point of 8 (llama.cpp Q4_0 convention).
* ``Q4_C`` -- int4 weights with one symmetric scale per output channel.

The modality towers use 8-bit weights/activations (vision) and mixed
2/4/8-bit weights (audio).  All fake-quantization helpers use the
straight-through estimator so they can be dropped into QAT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Straight-through estimator
# ---------------------------------------------------------------------------


def _ste(quantized: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    return original + (quantized - original).detach()


def fake_quant_symmetric(
    x: torch.Tensor,
    bits: int,
    dim: Optional[int] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Symmetric fake quantization with STE.

    ``dim=None`` uses a per-tensor scale; otherwise one scale per slice along
    ``dim`` (e.g. ``dim=0`` for per-output-channel weights).
    """

    qmax = 2 ** (bits - 1) - 1
    if dim is None:
        scale = x.abs().amax().clamp(min=eps) / qmax
    else:
        reduce_dims = tuple(d for d in range(x.ndim) if d != dim)
        scale = x.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=eps) / qmax
    q = torch.clamp(torch.round(x / scale), -qmax - 1, qmax)
    return _ste(q * scale, x)


def fake_quant_per_block(
    x: torch.Tensor,
    bits: int = 4,
    block_size: int = 32,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Per-block symmetric fake quantization along the last dimension."""

    original_shape = x.shape
    last = x.shape[-1]
    pad = (-last) % block_size
    if pad:
        x = F.pad(x, (0, pad))
    blocks = x.reshape(-1, x.shape[-1] // block_size, block_size)
    qmax = 2 ** (bits - 1) - 1
    scale = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / qmax
    q = torch.clamp(torch.round(blocks / scale), -qmax - 1, qmax)
    out = (q * scale).reshape(*original_shape[:-1], -1)
    if pad:
        out = out[..., :last]
    return _ste(out.reshape(original_shape), x)


# ---------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------


def pack_int4(values: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 values (last dim even) into uint8 nibbles.

    Values are offset by 8 so that the stored nibble is in ``[0, 15]``.
    """

    if values.shape[-1] % 2:
        raise ValueError("int4 packing requires an even last dimension")
    codes = (values.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    low = codes[..., 0::2]
    high = codes[..., 1::2]
    return low | (high << 4)


def unpack_int4(packed: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Unpack uint8 nibbles into signed int4 codes (no scaling applied)."""

    low = (packed & 0x0F).to(torch.int16) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    out = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return out.to(dtype)


# ---------------------------------------------------------------------------
# Q4_0
# ---------------------------------------------------------------------------


@dataclass
class Q4_0Tensor:
    """Packed Q4_0 weights: ``packed`` uint8 and ``scales`` float16."""

    packed: torch.Tensor  # [..., nblocks, block_size // 2]
    scales: torch.Tensor  # [..., nblocks]
    block_size: int = 32
    shape: Optional[Tuple[int, ...]] = None

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        codes = unpack_int4(self.packed, dtype=torch.float32)
        blocks = codes.reshape(*codes.shape[:-1], self.scales.shape[-1], self.block_size)
        values = blocks * self.scales.to(torch.float32)[..., None]
        flat = values.reshape(*values.shape[:-2], -1)
        if self.shape is not None:
            flat = flat[..., : self.shape[-1]].reshape(self.shape)
        return flat.to(dtype)


def q4_0_quantize(weight: torch.Tensor, block_size: int = 32) -> Q4_0Tensor:
    """Quantize a 2-D weight with per-block int4 (Q4_0)."""

    if weight.ndim != 2:
        raise ValueError("Q4_0 expects a 2-D weight")
    out_features, in_features = weight.shape
    pad = (-in_features) % block_size
    w = F.pad(weight.float(), (0, pad)) if pad else weight.float()
    blocks = w.reshape(out_features, -1, block_size)
    # llama.cpp Q4_0 keeps the signed element with the largest magnitude and
    # stores ``d = max / -8`` (so the extreme maps exactly onto code -8), with
    # codes in [-8, 7] and dequantisation ``code * d``.
    index = blocks.abs().argmax(dim=-1, keepdim=True)
    signed_max = blocks.gather(-1, index)
    scales = signed_max / -8.0
    scales = torch.where(scales.abs() < 1e-8, torch.full_like(scales, -1e-8), scales)
    codes = torch.clamp(torch.round(blocks / scales), -8, 7)
    packed = pack_int4(codes.reshape(out_features, -1))
    return Q4_0Tensor(
        packed=packed,
        scales=scales.squeeze(-1).to(torch.float16),
        block_size=block_size,
        shape=(out_features, in_features),
    )


# ---------------------------------------------------------------------------
# Q4_C
# ---------------------------------------------------------------------------


@dataclass
class Q4_CTensor:
    """Per-channel int4 weights: ``codes`` int8 and ``scales`` float16."""

    codes: torch.Tensor  # [out_features, in_features]
    scales: torch.Tensor  # [out_features]
    shape: Optional[Tuple[int, ...]] = None

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        values = self.codes.to(torch.float32) * self.scales.to(torch.float32)[:, None]
        return values.to(dtype)


def q4_c_quantize(weight: torch.Tensor) -> Q4_CTensor:
    """Quantize a 2-D weight with one symmetric scale per output channel."""

    if weight.ndim != 2:
        raise ValueError("Q4_C expects a 2-D weight")
    amax = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scales = amax / 7.0
    codes = torch.clamp(torch.round(weight / scales), -8, 7).to(torch.int8)
    return Q4_CTensor(codes=codes, scales=scales.squeeze(1).to(torch.float16), shape=weight.shape)


# ---------------------------------------------------------------------------
# int8
# ---------------------------------------------------------------------------


@dataclass
class Int8Tensor:
    codes: torch.Tensor
    scales: torch.Tensor
    per_channel: bool = True
    shape: Optional[Tuple[int, ...]] = None

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.per_channel:
            values = self.codes.to(torch.float32) * self.scales.to(torch.float32)[:, None]
        else:
            values = self.codes.to(torch.float32) * self.scales.to(torch.float32)
        return values.to(dtype)


def int8_quantize(weight: torch.Tensor, per_channel: bool = True) -> Int8Tensor:
    if per_channel and weight.ndim == 2:
        scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        codes = torch.clamp(torch.round(weight / scale), -127, 127).to(torch.int8)
        return Int8Tensor(
            codes=codes,
            scales=scale.squeeze(1).to(torch.float16),
            per_channel=True,
            shape=weight.shape,
        )
    scale = weight.abs().amax().clamp(min=1e-8) / 127.0
    codes = torch.clamp(torch.round(weight / scale), -127, 127).to(torch.int8)
    return Int8Tensor(
        codes=codes,
        scales=scale.to(torch.float16),
        per_channel=False,
        shape=weight.shape,
    )


def fake_quant_activation_int8(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token int8 activation fake-quantization (W8A8)."""

    qmax = 127
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    q = torch.clamp(torch.round(x / scale), -qmax - 1, qmax)
    return _ste(q * scale, x)


__all__ = [
    "Int8Tensor",
    "Q4_0Tensor",
    "Q4_CTensor",
    "fake_quant_activation_int8",
    "fake_quant_per_block",
    "fake_quant_symmetric",
    "int8_quantize",
    "pack_int4",
    "q4_0_quantize",
    "q4_c_quantize",
    "unpack_int4",
]
