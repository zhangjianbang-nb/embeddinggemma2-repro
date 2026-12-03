"""Quantization API: QAT preparation, PTQ conversion, export and memory estimation."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .audio import audio_layer_bits
from .modules import QATLinear, QuantizedLinear, convert_to_quantized, prepare_qat


def qat_prepare(
    model: nn.Module,
    backbone_scheme: str = "q4_0",
    vision_w8a8: bool = True,
    audio_bits: Optional[Dict[int, int]] = None,
    freeze_audio: bool = True,
) -> Dict[str, int]:
    """Prepare a float model for quantization-aware training."""

    return prepare_qat(
        model,
        backbone_scheme=backbone_scheme,
        vision_w8a8=vision_w8a8,
        audio_bits=audio_bits,
        freeze_audio=freeze_audio,
    )


def ptq_convert(
    model: nn.Module,
    backbone_scheme: str = "q4_c",
    vision_w8a8: bool = True,
    audio_bits: Optional[Dict[int, int]] = None,
) -> Dict[str, int]:
    """Post-training quantization: replace linears with packed weights."""

    return convert_to_quantized(
        model,
        backbone_scheme=backbone_scheme,
        vision_w8a8=vision_w8a8,
        audio_bits=audio_bits,
    )


def _linear_weight_bits(name: str, module: nn.Module, backbone_scheme: str, vision_w8a8: bool, audio_bits: Dict[int, int]) -> Optional[float]:
    """Return bits-per-weight for a Linear/Conv module, or None to keep bf16."""

    if name == "language_model.embed_tokens.weight":
        # The 262k x 512 embedding table dominates text-only memory; mobile
        # Gemma deployments quantize it alongside the backbone.
        if backbone_scheme == "q4_0":
            return 4.0 + 16.0 / 32.0
        return 4.0 + 16.0 / 512.0
    if name == "vision_tower.patch_embedder.position_embedding_table":
        return 8.0 + 16.0 / 768.0 if vision_w8a8 else 16.0
    if name.startswith("language_model."):
        if not isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            return None
        if backbone_scheme == "q4_0":
            return 4.0 + 16.0 / 32.0  # fp16 scale per 32 weights
        # Q4_C: one fp16 scale per output channel.
        if isinstance(module, nn.Linear):
            return 4.0 + 16.0 / module.in_features
        return 4.0
    if name.startswith("vision_tower."):
        if not isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            return None
        if isinstance(module, nn.Linear):
            return (8.0 + 16.0 / module.in_features) if vision_w8a8 else 16.0
        return 8.0 if vision_w8a8 else 16.0
    if name.startswith("audio_tower.layers."):
        try:
            layer_idx = int(name.split(".")[2])
        except (IndexError, ValueError):
            return None
        if not isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            return None
        bits = audio_bits.get(layer_idx, 8)
        if isinstance(module, nn.Linear):
            return float(bits) + 16.0 / module.in_features
        return float(bits)
    if name.startswith("audio_tower.subsample_conv_projection.") or name == "audio_tower.output_proj.weight":
        return 8.0
    if module is None:
        return None
    return None


def estimate_memory(
    model: nn.Module,
    backbone_scheme: str = "q4_c",
    vision_w8a8: bool = True,
    audio_bits: Optional[Dict[int, int]] = None,
    non_quantized_bytes: int = 2,
) -> Dict[str, float]:
    """Estimate packed weight memory in MiB per component.

    Quantized linear/conv weights use the paper's schemes; embeddings, norms,
    biases and adapters stay at ``non_quantized_bytes`` per element (bf16 by
    default).  This is a weights-only estimate; the paper's on-device figures
    also include runtime compilation overhead.
    """

    if audio_bits is None and getattr(model, "audio_tower", None) is not None:
        audio_bits = audio_layer_bits(model.audio_tower.config)

    totals = {
        "text_backbone": 0.0,
        "vision_tower": 0.0,
        "audio_tower": 0.0,
        "vision_adapter": 0.0,
        "audio_adapter": 0.0,
    }
    modules = dict(model.named_modules())
    packed_owners = {
        name: module
        for name, module in modules.items()
        if isinstance(module, QuantizedLinear)
    }

    def _component(name: str) -> Optional[str]:
        if name.startswith("language_model."):
            return "text_backbone"
        if name.startswith("vision_tower."):
            return "vision_tower"
        if name.startswith("audio_tower."):
            return "audio_tower"
        if name.startswith("embed_vision."):
            return "vision_adapter"
        if name.startswith("embed_audio."):
            return "audio_adapter"
        return None

    for name, param in model.named_parameters():
        owner_name = name.rsplit(".", 1)[0]
        if owner_name in packed_owners:
            # Packed weights (and the bias) are accounted for below.
            continue
        owner = modules.get(owner_name)
        bits = _linear_weight_bits(name, owner, backbone_scheme, vision_w8a8, audio_bits)
        if bits is None:
            size = param.numel() * non_quantized_bytes
        else:
            size = param.numel() * bits / 8.0

        component = _component(name)
        if component is not None:
            totals[component] += size

    for owner_name, module in packed_owners.items():
        component = _component(owner_name)
        if component is not None:
            totals[component] += module.packed_bytes()

    totals = {k: v / (1024**2) for k, v in totals.items()}
    totals["text_only"] = totals["text_backbone"]
    totals["text_plus_vision"] = totals["text_backbone"] + totals["vision_tower"] + totals["vision_adapter"]
    totals["full"] = sum(
        totals[k]
        for k in ("text_backbone", "vision_tower", "audio_tower", "vision_adapter", "audio_adapter")
    )
    totals["total"] = totals["full"]
    return totals


def quantized_state_dict_size(model: nn.Module) -> int:
    """Bytes occupied by the current (possibly packed) state dict."""

    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


def save_quantized(model: nn.Module, path: str, metadata: Optional[Dict[str, str]] = None) -> None:
    """Save a converted model's packed state dict."""

    from safetensors.torch import save_file

    state_dict = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, path, metadata=metadata or {})


def load_quantized(model: nn.Module, path: str) -> Dict[str, list]:
    """Load a packed state dict into an already-converted model."""

    from safetensors.torch import load_file

    state_dict = load_file(path)
    result = model.load_state_dict(state_dict, strict=False)
    return {"missing_keys": list(result.missing_keys), "unexpected_keys": list(result.unexpected_keys)}


__all__ = [
    "estimate_memory",
    "load_quantized",
    "ptq_convert",
    "qat_prepare",
    "quantized_state_dict_size",
    "save_quantized",
]
