"""Quantized linear layers used for QAT and packed inference.

``QATLinear`` keeps the original float weights and applies fake quantization
with a straight-through estimator during training.  ``QuantizedLinear`` stores
packed low-bit weights for inference and dequantizes on the fly.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import (
    fake_quant_activation_int8,
    fake_quant_per_block,
    fake_quant_symmetric,
    int8_quantize,
    q4_0_quantize,
    q4_c_quantize,
)


class QATLinear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` with fake-quantized weights."""

    def __init__(
        self,
        linear: nn.Linear,
        weight_bits: int = 4,
        weight_mode: str = "q4_0",
        act_bits: int = 0,
        block_size: int = 32,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight_bits = weight_bits
        self.weight_mode = weight_mode
        self.act_bits = act_bits
        self.block_size = block_size
        self.weight = linear.weight
        if linear.bias is not None:
            self.bias = linear.bias
        else:
            self.register_parameter("bias", None)

    def quantized_weight(self) -> torch.Tensor:
        if self.weight_mode == "q4_0":
            return fake_quant_per_block(self.weight, bits=4, block_size=self.block_size)
        if self.weight_mode == "q4_c":
            return fake_quant_symmetric(self.weight, bits=4, dim=0)
        return fake_quant_symmetric(self.weight, bits=self.weight_bits, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits:
            x = fake_quant_activation_int8(x)
        return F.linear(x, self.quantized_weight(), self.bias)


class QuantizedLinear(nn.Module):
    """Packed low-bit linear layer for inference.

    Supported schemes: ``q4_0`` (per-block int4), ``q4_c`` (per-channel int4),
    ``int8`` (per-channel int8) and ``w8a8`` (int8 weights + dynamic int8
    activations).

    Two execution paths keep peak memory bounded:

    * by default the weight is dequantized one row-chunk at a time, so the
      full float weight is never materialised;
    * for int8 weights with int8 activations the layer uses the integer GEMM
      ``torch._int_mm`` (CPU/CUDA/MPS), which is both faster and exact in the
      integer accumulation.

    ``cache_dequantized=True`` restores the old "dequantize once, reuse"
    behaviour when latency matters more than memory.
    """

    def __init__(
        self,
        linear: nn.Linear,
        scheme: str = "q4_c",
        block_size: int = 32,
        act_bits: int = 0,
        chunk_bytes: int = 16 * 1024 * 1024,
        cache_dequantized: bool = False,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.scheme = scheme
        self.block_size = block_size
        self.act_bits = act_bits
        self.chunk_bytes = int(chunk_bytes)
        self.cache_dequantized = bool(cache_dequantized)
        self.bias = linear.bias
        self._dequantized: Optional[torch.Tensor] = None
        self._codes_t: Optional[torch.Tensor] = None

        weight = linear.weight.detach().float()
        if scheme == "q4_0":
            packed = q4_0_quantize(weight, block_size)
            self.register_buffer("packed", packed.packed)
            self.register_buffer("scales", packed.scales)
            self.weight_shape = packed.shape
        elif scheme == "q4_c":
            packed = q4_c_quantize(weight)
            self.register_buffer("codes", packed.codes)
            self.register_buffer("scales", packed.scales)
            self.weight_shape = packed.shape
            self.bits = 4
        elif scheme == "int8" or scheme == "w8a8":
            packed = int8_quantize(weight, per_channel=True)
            self.register_buffer("codes", packed.codes)
            self.register_buffer("scales", packed.scales)
            self.weight_shape = packed.shape
            self.bits = 8
        elif scheme.startswith("int"):
            self.bits = int(scheme[3:])
            if not 2 <= self.bits <= 8:
                raise ValueError(f"unsupported bit width: {self.bits}")
            qmax = 2 ** (self.bits - 1) - 1
            scale = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
            codes = torch.clamp(torch.round(weight / scale), -qmax - 1, qmax).to(torch.int8)
            self.register_buffer("codes", codes)
            self.register_buffer("scales", scale.squeeze(1).to(torch.float16))
            self.weight_shape = tuple(weight.shape)
        else:
            raise ValueError(f"unknown quantization scheme: {scheme}")

    def _apply(self, fn, recurse=True):
        # Invalidate caches when the module moves devices/dtypes.
        self._dequantized = None
        self._codes_t = None
        return super()._apply(fn, recurse)

    def dequantized_weight(self) -> torch.Tensor:
        if self._dequantized is not None:
            return self._dequantized
        if self.scheme == "q4_0":
            from .core import Q4_0Tensor

            tensor = Q4_0Tensor(
                packed=self.packed,
                scales=self.scales,
                block_size=self.block_size,
                shape=self.weight_shape,
            )
            weight = tensor.dequantize(torch.float32)
        elif self.scheme == "q4_c":
            from .core import Q4_CTensor

            weight = Q4_CTensor(self.codes, self.scales, self.weight_shape).dequantize()
        else:
            weight = self.codes.float() * self.scales.float()[:, None]
        self._dequantized = weight
        return weight

    def _dequantize_rows(self, start: int, stop: int) -> torch.Tensor:
        """Dequantize rows ``[start, stop)`` of the weight matrix."""

        rows = stop - start
        if self.scheme == "q4_0":
            from .core import unpack_int4

            codes = unpack_int4(self.packed[start:stop], torch.float32)
            nblocks = int(self.scales.shape[-1])
            blocks = codes.reshape(rows, nblocks, self.block_size)
            values = blocks * self.scales[start:stop].float().unsqueeze(-1)
            return values.reshape(rows, -1)[:, : self.in_features]
        return self.codes[start:stop].float() * self.scales[start:stop].float()[:, None]

    def _chunk_rows(self) -> int:
        # One float32 row costs ``in_features * 4`` bytes; keep each chunk
        # within ``chunk_bytes`` and always make progress.
        row_bytes = max(1, self.in_features * 4)
        return max(1, min(self.out_features, self.chunk_bytes // row_bytes))

    def _forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        rows = self._chunk_rows()
        pieces = []
        for start in range(0, self.out_features, rows):
            stop = min(start + rows, self.out_features)
            weight = self._dequantize_rows(start, stop).to(x.dtype)
            pieces.append(F.linear(x, weight, None))
        return torch.cat(pieces, dim=-1) if len(pieces) > 1 else pieces[0]

    def _int8_fastpath_available(self, x: torch.Tensor) -> bool:
        if self.scheme not in ("int8", "w8a8") or self.act_bits != 8:
            return False
        if not hasattr(torch, "_int_mm"):
            return False
        if x.device.type not in ("cpu", "cuda", "mps"):
            return False
        if self.in_features % 8 != 0:
            return False
        return x.dtype in (torch.float32, torch.float16, torch.bfloat16)

    def _forward_int8(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, self.in_features)
        scale = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        codes = torch.clamp(torch.round(flat / scale), -127, 127).to(torch.int8)
        if self._codes_t is None or self._codes_t.device != self.codes.device:
            self._codes_t = self.codes.t().contiguous()
        # Integer GEMM: int32 accumulation is exact, then the two per-token /
        # per-channel scales are applied in float.
        accum = torch._int_mm(codes, self._codes_t)
        out = accum.float() * scale * self.scales.float()[None, :]
        out = out.to(x.dtype)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out.reshape(*shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._int8_fastpath_available(x):
            try:
                return self._forward_int8(x)
            except (RuntimeError, NotImplementedError):
                pass  # fall through to the portable path
        if self.act_bits:
            x = fake_quant_activation_int8(x)
        if self.cache_dequantized:
            weight = self.dequantized_weight().to(x.dtype)
            return F.linear(x, weight, self.bias)
        out = self._forward_chunked(x)
        if self.bias is not None:
            out = out + self.bias.to(out.dtype)
        return out

    def packed_bytes(self) -> int:
        total = 0
        for name, buffer in self._buffers.items():
            if buffer is None or name == "codes_t":
                continue
            total += buffer.numel() * buffer.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total


def _iter_named_linears(module: nn.Module, prefix: str = ""):
    for name, child in module.named_children():
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            yield full, child
        else:
            yield from _iter_named_linears(child, full)


def replace_linears(
    module: nn.Module,
    predicate: Callable[[str, nn.Linear], bool],
    factory: Callable[[nn.Linear], nn.Module],
) -> int:
    """Replace matching ``nn.Linear`` leaves in-place; returns replacement count."""

    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and predicate(name, child):
            setattr(module, name, factory(child))
            count += 1
        else:
            count += replace_linears(child, predicate, factory)
    return count


def prepare_qat(
    model: nn.Module,
    backbone_scheme: str = "q4_0",
    vision_w8a8: bool = True,
    audio_bits: Optional[dict] = None,
    freeze_audio: bool = True,
) -> dict:
    """Wrap backbone/vision/audio linears for quantization-aware training.

    Args:
        backbone_scheme: ``q4_0`` or ``q4_c`` for the text backbone.
        vision_w8a8: use int8 weights + int8 activations for the vision tower.
        audio_bits: optional mapping ``layer_index -> bits`` for the audio tower.
        freeze_audio: freeze the audio tower (the paper keeps it frozen).
    """

    from ..quantization.audio import audio_layer_bits

    stats = {"backbone": 0, "vision": 0, "audio": 0}

    if hasattr(model, "language_model"):
        stats["backbone"] = replace_linears(
            model.language_model,
            lambda name, _: True,
            lambda linear: QATLinear(
                linear,
                weight_bits=4,
                weight_mode=backbone_scheme,
                act_bits=0,
            ),
        )

    if getattr(model, "vision_tower", None) is not None:
        stats["vision"] = replace_linears(
            model.vision_tower,
            lambda name, _: True,
            lambda linear: QATLinear(
                linear,
                weight_bits=8,
                weight_mode="int8",
                act_bits=8 if vision_w8a8 else 0,
            ),
        )

    if getattr(model, "audio_tower", None) is not None:
        bits_map = audio_bits or audio_layer_bits(model.audio_tower.config)
        # Replace each layer's linears with the cluster's bit width.
        for idx, layer in enumerate(model.audio_tower.layers):
            bits = bits_map.get(idx, 8)
            stats["audio"] += replace_linears(
                layer,
                lambda name, _: True,
                lambda linear, b=bits: QATLinear(
                    linear,
                    weight_bits=b,
                    weight_mode="int8",
                    act_bits=8,
                ),
            )
        if freeze_audio:
            for param in model.audio_tower.parameters():
                param.requires_grad_(False)

    return stats


def convert_to_quantized(
    model: nn.Module,
    backbone_scheme: str = "q4_0",
    vision_w8a8: bool = True,
    audio_bits: Optional[dict] = None,
) -> dict:
    """Replace float linears with packed ``QuantizedLinear`` modules (PTQ)."""

    from ..quantization.audio import audio_layer_bits

    stats = {"backbone": 0, "vision": 0, "audio": 0}

    if hasattr(model, "language_model"):
        stats["backbone"] = replace_linears(
            model.language_model,
            lambda name, _: True,
            lambda linear: QuantizedLinear(
                linear,
                scheme=backbone_scheme,
                act_bits=8 if backbone_scheme == "w8a8" else 0,
            ),
        )

    if getattr(model, "vision_tower", None) is not None:
        stats["vision"] = replace_linears(
            model.vision_tower,
            lambda name, _: True,
            lambda linear: QuantizedLinear(
                linear, scheme="w8a8" if vision_w8a8 else "int8", act_bits=8 if vision_w8a8 else 0
            ),
        )

    if getattr(model, "audio_tower", None) is not None:
        bits_map = audio_bits or audio_layer_bits(model.audio_tower.config)
        for idx, layer in enumerate(model.audio_tower.layers):
            bits = bits_map.get(idx, 8)
            scheme = "int8" if bits == 8 else f"int{bits}"
            stats["audio"] += replace_linears(
                layer,
                lambda name, _: True,
                lambda linear, b=bits: QuantizedLinear(
                    linear, scheme=f"int{b}", act_bits=8
                ),
            )

    return stats


__all__ = [
    "QATLinear",
    "QuantizedLinear",
    "convert_to_quantized",
    "prepare_qat",
    "replace_linears",
]
