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
    """

    def __init__(
        self,
        linear: nn.Linear,
        scheme: str = "q4_c",
        block_size: int = 32,
        act_bits: int = 0,
    ):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.scheme = scheme
        self.block_size = block_size
        self.act_bits = act_bits
        self.bias = linear.bias
        self._dequantized: Optional[torch.Tensor] = None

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
        # Invalidate the float cache when the module moves devices/dtypes.
        self._dequantized = None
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits:
            x = fake_quant_activation_int8(x)
        return F.linear(x, self.dequantized_weight().to(x.dtype), self.bias)

    def packed_bytes(self) -> int:
        total = sum(b.numel() * b.element_size() for b in self.buffers())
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
            lambda linear: QuantizedLinear(linear, scheme=backbone_scheme),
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
