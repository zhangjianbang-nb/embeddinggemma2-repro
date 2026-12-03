"""Quantization-aware training (QAT) tail-patch stage.

Section 2.5: after the float model is trained, the backbone and vision tower
are wrapped with fake-quantization modules and fine-tuned for a short tail
stage while distilling from the frozen float checkpoint.  Audio keeps its
mixed-precision PTQ assignment.
"""

from __future__ import annotations

import copy
from typing import Optional

from ..distill import LocalModelTeacher
from ..quantization import audio_layer_bits, convert_to_quantized, prepare_qat
from .config import TrainingConfig
from .trainer import EmbeddingTrainer


def run_qat_tail(
    model,
    tokenizer,
    dataset,
    collator,
    config: TrainingConfig,
    teacher=None,
    steps: Optional[int] = None,
    output_dir: Optional[str] = None,
    backbone_scheme: str = "q4_0",
    vision_w8a8: bool = True,
    freeze_audio: bool = True,
):
    """Run QAT then convert the model to packed quantized linears in place."""

    if teacher is None:
        frozen = copy.deepcopy(model).eval()
        teacher = LocalModelTeacher(
            frozen,
            tokenizer,
            device=config.device,
            max_length=config.max_length,
        )

    audio_bits = audio_layer_bits(model.config.audio_config)
    qat_stats = prepare_qat(
        model,
        backbone_scheme=backbone_scheme,
        vision_w8a8=vision_w8a8,
        audio_bits=audio_bits,
        freeze_audio=freeze_audio,
    )

    if config.weights.get("distill", 0.0) <= 0:
        config.weights = dict(config.weights)
        config.weights["distill"] = 1.0
    config.use_teacher = True

    trainer = EmbeddingTrainer(model, tokenizer, config, collator, teacher)
    trainer.train(dataset, max_steps=steps, output_dir=output_dir)

    convert_stats = convert_to_quantized(
        model,
        backbone_scheme=backbone_scheme,
        vision_w8a8=vision_w8a8,
        audio_bits=audio_bits,
    )
    return {
        "qat": qat_stats,
        "converted": convert_stats,
        "teacher": type(teacher).__name__,
        "steps": trainer.global_step,
    }


__all__ = ["run_qat_tail"]
