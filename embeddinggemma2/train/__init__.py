"""Training: curriculum, optimizer, trainer, checkpoint merging and QAT."""

from .checkpoint import load_training_state, load_weights, save_training_state, save_weights
from .config import STAGES, TrainingConfig, estimate_steps, stage_config
from .merge import merge_checkpoints, merge_state_dicts
from .optim import CosineWithWarmup, clip_grad_norm, create_optimizer, set_lr
from .qat import run_qat_tail
from .trainer import EmbeddingTrainer

__all__ = [
    "CosineWithWarmup",
    "EmbeddingTrainer",
    "STAGES",
    "TrainingConfig",
    "clip_grad_norm",
    "create_optimizer",
    "estimate_steps",
    "load_training_state",
    "load_weights",
    "merge_checkpoints",
    "merge_state_dicts",
    "run_qat_tail",
    "save_training_state",
    "save_weights",
    "set_lr",
    "stage_config",
]
