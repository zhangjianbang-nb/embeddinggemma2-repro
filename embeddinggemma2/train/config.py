"""Training configuration and the paper's three-stage curriculum."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass
class TrainingConfig:
    """Hyper-parameters for one training stage.

    Defaults follow the paper where published; batch size, learning rate and
    step counts are reproduction-scale defaults because the paper reports token
    budgets rather than optimizer details.
    """

    stage: str = "text_pretrain"
    output_dir: str = "runs/text_pretrain"
    batch_size: int = 8
    grad_accum: int = 1
    lr: float = 1e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    warmup_steps: int = 100
    max_steps: int = 1000
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    dtype: str = "float32"  # "float32", "bf16" or "fp16"
    dims: Tuple[int, ...] = (768, 512, 256, 128)
    weights: Dict[str, float] = field(default_factory=lambda: {"nce": 1.0})
    temperature: float = 0.05
    positive_margin: float = 0.9
    negative_margin: float = 0.1
    log_every: int = 10
    save_every: int = 200
    seed: int = 0
    device: Optional[str] = None
    freeze_vision: bool = False
    freeze_audio: bool = True
    use_teacher: bool = False
    max_length: int = 512
    # Engineering options (not paper hyper-parameters).
    distributed: bool = True
    gradient_checkpointing: bool = False
    compile: bool = False
    eval_every: int = 0
    save_optimizer: bool = True


# Token budgets reported in Section 2.4.  Steps are derived from an assumed
# packed sequence length of 512 tokens and a batch size of 1024, which keeps
# the curriculum reproducible at small scale.
STAGES: Dict[str, Dict[str, object]] = {
    "text_pretrain": {
        "tokens": 300_000_000_000,
        "weights": {"distill": 1.0, "nce": 0.1},
        "multimodal": False,
        "use_hard_negatives": True,
        "description": "Text pre-finetuning: mostly distillation plus a small contrastive term.",
    },
    "multimodal_pretrain": {
        "tokens": 2_000_000_000_000,
        "weights": {"distill": 1.0},
        "multimodal": True,
        "use_hard_negatives": False,
        "description": "Multimodal pre-finetuning: distillation only on interleaved text/image/audio/video.",
    },
    "multimodal_finetune": {
        "tokens": 600_000_000_000,
        "weights": {"nce": 1.0, "hinge": 0.1, "spread": 0.01},
        "multimodal": True,
        "use_hard_negatives": True,
        "description": "Multimodal finetuning: contrastive, hinge calibration and spread-out, with MRL.",
    },
}


def stage_config(stage: str, **overrides) -> TrainingConfig:
    """Build a :class:`TrainingConfig` preset for a curriculum stage."""

    if stage not in STAGES:
        raise KeyError(f"unknown stage {stage!r}; choose from {sorted(STAGES)}")
    spec = STAGES[stage]
    config = TrainingConfig(
        stage=stage,
        output_dir=f"runs/{stage}",
        weights=dict(spec["weights"]),
        use_teacher=spec["weights"].get("distill", 0.0) > 0,
        max_length=8192 if spec["multimodal"] else 512,
    )
    for key, value in overrides.items():
        if not hasattr(config, key):
            raise AttributeError(f"unknown TrainingConfig field {key!r}")
        setattr(config, key, value)
    return config


def estimate_steps(tokens: int, batch_size: int, seq_len: int = 512) -> int:
    """Convert a token budget into optimizer steps."""

    return max(1, tokens // (batch_size * seq_len))


__all__ = ["STAGES", "TrainingConfig", "estimate_steps", "stage_config"]
