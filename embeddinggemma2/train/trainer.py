"""Training loop for the three-stage curriculum.

The trainer encodes queries, positives and hard negatives separately, builds
the duplicate mask ``1_TN`` from token ids, optionally queries a distillation
teacher, and composes the losses with :func:`combined_loss`.

Engineering features beyond the paper's recipe:

* gradient accumulation with a correct final partial flush;
* DDP with global in-batch negatives (embeddings are gathered with gradients);
* bf16/fp16 autocast and a CUDA gradient scaler;
* atomic checkpoints containing optimizer/scheduler/scaler/RNG state;
* optional gradient checkpointing and ``torch.compile``.

Training batches are shuffled rather than length-sorted: in-batch negatives
are the learning signal, and sorting would bias which negatives co-occur.
The inference encoder still length-sorts text batches to reduce padding.
"""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from ..losses import combined_loss, duplicate_mask_from_pairs
from ..prompts import format_query, format_target
from .checkpoint import load_training_state, save_training_state, save_weights
from .config import TrainingConfig
from .distributed import (
    all_gather_objects,
    all_gather_tensor,
    all_gather_with_grad,
    distributed_available,
    is_main_process,
    setup_distributed,
    world_size,
    wrap_ddp,
)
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
        self.module = model
        self.tokenizer = tokenizer
        self.config = config
        self.collator = collator
        self.teacher = teacher

        rank, world, local_rank = (
            setup_distributed() if config.distributed else (0, 1, 0)
        )
        self.rank = rank
        self.world_size = world
        if config.device:
            self.device = torch.device(config.device)
        elif torch.cuda.is_available() and world > 1:
            self.device = torch.device("cuda", local_rank)
        else:
            self.device = _auto_device()
        self.module.to(self.device)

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
        if config.gradient_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
            model.enable_gradient_checkpointing(True)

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
        self._accum_steps = 0

        native_dim = (
            getattr(model.config.text_config, "embedding_dim", None)
            or model.config.text_config.hidden_size
        )
        dims = tuple(d for d in config.dims if d <= native_dim)
        if not dims:
            dims = (native_dim,)
        self.dims = dims

        self._autocast_dtype = None
        if config.dtype == "bf16" and self.device.type in ("cuda", "cpu"):
            self._autocast_dtype = torch.bfloat16
        elif config.dtype == "fp16" and self.device.type == "cuda":
            self._autocast_dtype = torch.float16

        self.scaler = None
        if self._autocast_dtype == torch.float16:
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)

        if config.compile and hasattr(torch, "compile"):
            try:
                self.module = torch.compile(self.module)
            except Exception as error:  # pragma: no cover - backend dependent
                print(f"[trainer] torch.compile unavailable: {error}", flush=True)

        self.model = (
            wrap_ddp(self.module, self.device, find_unused_parameters=True)
            if world > 1
            else self.module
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
                return_last_hidden_state=False,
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

    def _distributed_hard_negatives(self, hn, mask, batch_size: int, width: int):
        """Pad hard negatives to a global width and gather them across ranks.

        Ranks may disagree on the local hard-negative count (for example a
        batch whose samples have 0, 1 and 3 negatives).  Every rank must enter
        the same collectives, so a rank without hard negatives materialises a
        zero block of the global width instead of skipping the gather.
        """

        local_n = hn.shape[1] if hn is not None else 0
        widths = all_gather_objects([local_n])
        global_n = max(widths) if widths else 0
        if global_n == 0:
            return None, None
        if hn is None:
            hn = torch.zeros(
                (batch_size, global_n, width),
                dtype=torch.float32,
                device=self.device,
            )
            mask = torch.zeros(
                (batch_size, global_n), dtype=torch.bool, device=self.device
            )
        elif local_n < global_n:
            pad = hn.new_zeros((hn.shape[0], global_n - local_n, hn.shape[2]))
            hn = torch.cat([hn, pad], dim=1)
            pad_mask = mask.new_zeros((mask.shape[0], global_n - local_n))
            mask = torch.cat([mask, pad_mask], dim=1)
        return hn, mask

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

        query_keys = self._row_keys(
            batch["query_input_ids"], batch["query_attention_mask"]
        )
        positive_keys = self._row_keys(
            batch["positive_input_ids"], batch["positive_attention_mask"]
        )

        if distributed_available() and world_size() > 1:
            hard_negatives, hard_negative_mask = self._distributed_hard_negatives(
                hard_negatives, hard_negative_mask, q.shape[0], q.shape[1]
            )
            q = all_gather_with_grad(q)
            p = all_gather_with_grad(p)
            if hard_negatives is not None:
                hard_negatives = all_gather_with_grad(hard_negatives)
                hard_negative_mask = all_gather_tensor(hard_negative_mask)
            query_keys = all_gather_objects(query_keys)
            positive_keys = all_gather_objects(positive_keys)

        tn_mask = duplicate_mask_from_pairs(query_keys, positive_keys).to(self.device)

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

        sync_context = nullcontext()
        if (
            distributed_available()
            and world_size() > 1
            and hasattr(self.model, "no_sync")
            and (self._accum_steps + 1) % max(1, self.config.grad_accum) != 0
        ):
            sync_context = self.model.no_sync()
        with sync_context:
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

        self._micro_step += 1
        self._accum_steps += 1
        return {key: float(value.detach()) for key, value in losses.items()}

    def optimizer_step(self) -> Dict[str, float]:
        # A partial accumulation window is rescaled so it carries the same
        # weight as a full window instead of silently under-weighting the tail.
        target = max(1, self.config.grad_accum)
        if self._accum_steps and self._accum_steps < target:
            scale = target / self._accum_steps
            for param in self.module.parameters():
                if param.grad is not None:
                    param.grad.mul_(scale)

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        grad_norm = clip_grad_norm(self.module, self.config.grad_clip)
        if not torch.isfinite(torch.tensor(grad_norm)):
            # A non-finite gradient would poison every weight; drop the window.
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1
            self._accum_steps = 0
            return {"grad_norm": float("inf"), "lr": float("nan"), "skipped": 1.0}
        factor = self.scheduler(self.global_step)
        lr = set_lr(self.optimizer, self.config.lr, factor)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.global_step += 1
        self._accum_steps = 0
        return {"grad_norm": grad_norm, "lr": lr}

    def flush_gradients(self) -> Optional[Dict[str, float]]:
        """Step the optimizer when the final accumulation window is partial."""

        if self._accum_steps > 0:
            return self.optimizer_step()
        return None

    # ------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------

    def _save(self, directory: str) -> None:
        if not is_main_process():
            return
        directory = str(directory)
        Path(directory).mkdir(parents=True, exist_ok=True)
        optimizer = self.optimizer if self.config.save_optimizer else None
        save_training_state(
            f"{directory}/training_state.pt",
            self.module,
            optimizer,
            self.global_step,
            self.config,
            scheduler=self.scheduler,
            scaler=self.scaler,
        )
        save_weights(self.module, f"{directory}/model.safetensors")

    def _log(self, losses: Dict[str, float], stats: Dict[str, float]) -> None:
        if not is_main_process():
            return
        print(
            json.dumps(
                {
                    "step": self.global_step,
                    "loss": losses.get("total"),
                    **{k: v for k, v in losses.items() if k != "total"},
                    **stats,
                }
            ),
            flush=True,
        )

    def _global_indices(self, indices: List[int], start: int):
        """Return this rank's slice of one global batch.

        Every rank must contribute the same number of rows because embeddings
        are concatenated with ``all_gather``.  A short tail is padded by
        wrapping around the epoch; the repeated samples are deduplicated by the
        ``1_TN`` mask, so they do not act as false negatives.
        """

        global_batch = self.config.batch_size * self.world_size
        block = indices[start : start + global_batch]
        if self.world_size == 1:
            return block
        if len(block) < global_batch:
            block = block + indices[: global_batch - len(block)]
        per_rank = self.config.batch_size
        return block[self.rank * per_rank : (self.rank + 1) * per_rank]

    def train(
        self,
        dataset,
        max_steps: Optional[int] = None,
        resume: Optional[str] = None,
        output_dir: Optional[str] = None,
        verbose: bool = True,
        eval_fn: Optional[Callable[[nn.Module], Dict[str, float]]] = None,
    ) -> Dict[str, float]:
        if self.collator is None:
            raise ValueError("a collator is required for training")
        if len(dataset) == 0:
            raise ValueError("dataset is empty")

        total_steps = max_steps or self.config.max_steps
        if resume:
            path = Path(resume)
            if path.is_dir():
                path = path / "training_state.pt"
            payload = load_training_state(
                str(path),
                self.module,
                self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
            )
            self.global_step = int(payload.get("step", 0))
            self._micro_step = 0
            self._accum_steps = 0
        if self.scheduler.total_steps != total_steps:
            self.scheduler = CosineWithWarmup(
                self.config.warmup_steps, total_steps, self.config.min_lr_ratio
            )

        out_dir = output_dir or self.config.output_dir
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        indices = list(range(len(dataset)))
        last: Dict[str, float] = {"total": float("nan")}
        epoch = 0
        distill = self.teacher is not None and self.config.weights.get("distill", 0.0) > 0
        global_batch = self.config.batch_size * self.world_size

        while self.global_step < total_steps:
            # Every rank shuffles with the same seed and then takes a disjoint
            # slice, so the global batch contains distinct samples.
            rng = random.Random(self.config.seed + epoch)
            rng.shuffle(indices)
            epoch += 1
            for start in range(0, len(indices), global_batch):
                if self.global_step >= total_steps:
                    break
                chunk = self._global_indices(indices, start)
                samples = [dataset[i] for i in chunk]
                batch = self.collator(samples)
                texts = self._teacher_texts(samples) if distill else None
                last = self.train_step(batch, texts)

                if self._accum_steps >= max(1, self.config.grad_accum):
                    stats = self.optimizer_step()
                    if verbose and self.global_step % max(1, self.config.log_every) == 0:
                        self._log(last, stats)
                    if (
                        self.config.save_every
                        and self.global_step % self.config.save_every == 0
                    ):
                        self._save(out_dir)
                    if (
                        eval_fn is not None
                        and self.config.eval_every
                        and self.global_step % self.config.eval_every == 0
                        and is_main_process()
                    ):
                        metrics = eval_fn(self.module)
                        print(json.dumps({"step": self.global_step, "eval": metrics}), flush=True)

            # Do not carry a partial accumulation window into the next epoch.
            flushed = self.flush_gradients()
            if flushed is not None and verbose and self.global_step % max(1, self.config.log_every) == 0:
                self._log(last, flushed)
            if self.config.save_every and self.global_step % self.config.save_every == 0:
                self._save(out_dir)

        self.flush_gradients()
        self._save(out_dir)
        return last


__all__ = ["EmbeddingTrainer"]
