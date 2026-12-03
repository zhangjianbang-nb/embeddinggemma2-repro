"""Training loop for the three-stage curriculum.

The trainer encodes queries, positives and hard negatives separately, builds
the duplicate mask ``1_TN`` from token ids, optionally queries a distillation
teacher, and composes the losses with :func:`combined_loss`.
"""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from ..losses import combined_loss, duplicate_mask_from_pairs
from ..prompts import format_query, format_target
from .checkpoint import load_training_state, save_training_state, save_weights
from .config import TrainingConfig
from .optim import CosineWithWarmup, clip_grad_norm, create_optimizer, set_lr

MEDIA_KEYS = (
    "pixel_values",
    "image_position_ids",
    "num_soft_tokens_per_image",
    "input_features",
    "input_features_mask",
    "num_soft_tokens_per_audio",
    "pixel_values_videos",
    "video_position_ids",
    "num_frames_per_video",
    "num_soft_tokens_per_video_frame",
)


def _auto_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class EmbeddingTrainer:
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        config: TrainingConfig,
        collator=None,
        teacher=None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.collator = collator
        self.teacher = teacher
        self.device = torch.device(config.device) if config.device else _auto_device()
        self.model.to(self.device)

        if config.freeze_vision and getattr(model, "vision_tower", None) is not None:
            for param in model.vision_tower.parameters():
                param.requires_grad = False
            for param in model.embed_vision.parameters():
                param.requires_grad = False
        if config.freeze_audio and getattr(model, "audio_tower", None) is not None:
            for param in model.audio_tower.parameters():
                param.requires_grad = False
            for param in model.embed_audio.parameters():
                param.requires_grad = False

        self.optimizer = create_optimizer(
            model,
            lr=config.lr,
            weight_decay=config.weight_decay,
            betas=config.betas,
            eps=config.eps,
        )
        self.scheduler = CosineWithWarmup(
            config.warmup_steps, config.max_steps, config.min_lr_ratio
        )
        self.global_step = 0
        self._micro_step = 0

        native_dim = getattr(model.config.text_config, "embedding_dim", None) or model.config.text_config.hidden_size
        dims = tuple(d for d in config.dims if d <= native_dim)
        if not dims:
            dims = (native_dim,)
        self.dims = dims

        self._autocast_dtype = (
            torch.bfloat16
            if config.dtype == "bf16" and self.device.type in ("cuda", "cpu")
            else None
        )

    def _autocast(self):
        if self._autocast_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self._autocast_dtype)

    # ------------------------------------------------------------------
    # Forward helpers
    # ------------------------------------------------------------------

    def _forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prefix: Optional[str] = None,
        batch: Optional[Dict[str, torch.Tensor]] = None,
        normalize: bool = False,
    ) -> torch.Tensor:
        kwargs = {}
        if prefix and batch is not None:
            for key in MEDIA_KEYS:
                value = batch.get(prefix + key)
                if value is None:
                    continue
                if torch.is_tensor(value):
                    value = value.to(self.device)
                kwargs[key] = value
        with self._autocast():
            output = self.model(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask.to(self.device),
                normalize=normalize,
                **kwargs,
            )
        return output["embeddings"].float()

    @staticmethod
    def _row_keys(ids: torch.Tensor, mask: torch.Tensor) -> List[tuple]:
        keys = []
        for i in range(ids.shape[0]):
            n = int(mask[i].sum())
            keys.append(tuple(ids[i, :n].tolist()))
        return keys

    def _teacher_texts(self, samples: Sequence) -> Dict[str, List]:
        query_task = getattr(self.collator, "query_task", None)
        positive_task = getattr(self.collator, "positive_task", None)
        queries, positives, hard_negatives = [], [], []
        for sample in samples:
            q_task = getattr(sample, "query_task", None) or query_task
            p_task = getattr(sample, "positive_task", None) or positive_task
            title = getattr(sample, "title", None)
            queries.append(
                format_query(sample.query, q_task) if q_task else sample.query
            )
            positives.append(
                format_target(sample.positive, p_task, title) if p_task else sample.positive
            )
            hard_negatives.append(
                [
                    format_target(text, p_task, title) if p_task else text
                    for text in sample.hard_negatives
                ]
            )
        return {
            "query": queries,
            "positive": positives,
            "hard_negatives": hard_negatives,
        }

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        texts: Optional[Dict[str, List]] = None,
    ) -> Dict[str, torch.Tensor]:
        q = self._forward(
            batch["query_input_ids"], batch["query_attention_mask"], "query_", batch
        )
        p = self._forward(
            batch["positive_input_ids"], batch["positive_attention_mask"], "positive_", batch
        )

        hard_negatives = None
        hard_negative_mask = None
        if "hard_negative_input_ids" in batch:
            ids = batch["hard_negative_input_ids"]
            mask = batch["hard_negative_attention_mask"]
            b, n, length = ids.shape
            hn = self._forward(
                ids.reshape(b * n, length), mask.reshape(b * n, length), normalize=False
            )
            hard_negatives = hn.view(b, n, -1)
            counts = batch["hard_negative_counts"].to(self.device)
            hard_negative_mask = (
                torch.arange(n, device=self.device)[None, :] < counts[:, None]
            )

        tn_mask = duplicate_mask_from_pairs(
            self._row_keys(batch["query_input_ids"], batch["query_attention_mask"]),
            self._row_keys(batch["positive_input_ids"], batch["positive_attention_mask"]),
        ).to(self.device)

        teacher_targets = None
        if self.teacher is not None and self.config.weights.get("distill", 0.0) > 0:
            if texts is None:
                raise ValueError("texts are required when distillation is enabled")
            from ..distill import teacher_targets as build_teacher_targets

            teacher_targets = build_teacher_targets(
                self.teacher,
                texts["query"],
                texts["positive"],
                texts.get("hard_negatives"),
            )
            teacher_targets = {
                key: value.to(self.device) for key, value in teacher_targets.items()
            }

        return combined_loss(
            q,
            p,
            hard_negatives=hard_negatives,
            hard_negative_mask=hard_negative_mask,
            tn_mask=tn_mask,
            teacher=teacher_targets,
            dims=self.dims,
            weights=self.config.weights,
            temperature=self.config.temperature,
            positive_margin=self.config.positive_margin,
            negative_margin=self.config.negative_margin,
        )

    # ------------------------------------------------------------------
    # Optimization
    # ------------------------------------------------------------------

    def train_step(
        self,
        batch: Dict[str, torch.Tensor],
        texts: Optional[Dict[str, List]] = None,
    ) -> Dict[str, float]:
        losses = self.compute_loss(batch, texts)
        loss = losses["total"] / max(1, self.config.grad_accum)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {self.global_step}: {loss.item()}")
        loss.backward()
        self._micro_step += 1
        return {key: float(value.detach()) for key, value in losses.items()}

    def optimizer_step(self) -> Dict[str, float]:
        grad_norm = clip_grad_norm(self.model, self.config.grad_clip)
        factor = self.scheduler(self.global_step)
        lr = set_lr(self.optimizer, self.config.lr, factor)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        return {"grad_norm": grad_norm, "lr": lr}

    # ------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------

    def _save(self, directory: str) -> None:
        directory = str(directory)
        save_training_state(
            f"{directory}/training_state.pt",
            self.model,
            self.optimizer,
            self.global_step,
            self.config,
        )
        save_weights(self.model, f"{directory}/model.safetensors")

    def train(
        self,
        dataset,
        max_steps: Optional[int] = None,
        resume: Optional[str] = None,
        output_dir: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, float]:
        if self.collator is None:
            raise ValueError("a collator is required for training")
        if resume:
            payload = load_training_state(resume, self.model, self.optimizer)
            self.global_step = int(payload.get("step", 0))

        total_steps = max_steps or self.config.max_steps
        if total_steps != self.config.max_steps:
            self.scheduler = CosineWithWarmup(
                self.config.warmup_steps, total_steps, self.config.min_lr_ratio
            )
        out_dir = output_dir or self.config.output_dir
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        rng = random.Random(self.config.seed + self.global_step)
        indices = list(range(len(dataset)))
        last = {"total": float("nan")}

        while self.global_step < total_steps:
            rng.shuffle(indices)
            for start in range(0, len(indices), self.config.batch_size):
                if self.global_step >= total_steps:
                    break
                chunk = indices[start : start + self.config.batch_size]
                samples = [dataset[i] for i in chunk]
                batch = self.collator(samples)
                texts = self._teacher_texts(samples)
                last = self.train_step(batch, texts)

                if self._micro_step % max(1, self.config.grad_accum) == 0:
                    stats = self.optimizer_step()
                    if verbose and self.global_step % max(1, self.config.log_every) == 0:
                        print(
                            json.dumps(
                                {
                                    "step": self.global_step,
                                    "loss": last.get("total"),
                                    **{k: v for k, v in last.items() if k != "total"},
                                    **stats,
                                }
                            ),
                            flush=True,
                        )
                    if self.config.save_every and self.global_step % self.config.save_every == 0:
                        self._save(out_dir)

        self._save(out_dir)
        return last


__all__ = ["EmbeddingTrainer"]
