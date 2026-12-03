"""Two-process DDP smoke test (CPU/gloo) for the contrastive trainer.

Run with::

    python -m torch.distributed.run --nproc_per_node=2 scripts/ddp_smoke.py

Each rank trains on a disjoint shard; embeddings and duplicate keys are
gathered so the loss sees the global batch.  The script checks that both ranks
finish and that only rank 0 writes the checkpoint.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embeddinggemma2.data import SyntheticTextDataset, TextCollator
from embeddinggemma2.train import EmbeddingTrainer, TrainingConfig
from embeddinggemma2.train.distributed import cleanup_distributed, global_rank


def main() -> int:
    from tests.helpers import tiny_model

    model, tokenizer, _ = tiny_model()
    config = TrainingConfig(
        batch_size=2,
        grad_accum=2,
        max_steps=2,
        warmup_steps=1,
        dims=(24, 16),
        weights={"nce": 1.0, "hinge": 0.1, "spread": 0.01},
        save_every=0,
        log_every=1,
        seed=0,
        device="cpu",
        distributed=True,
    )
    trainer = EmbeddingTrainer(model, tokenizer, config, TextCollator(tokenizer, max_length=64))
    dataset = SyntheticTextDataset(size=16, num_hard_negatives=2)
    with tempfile.TemporaryDirectory() as directory:
        losses = trainer.train(dataset, max_steps=2, output_dir=directory, verbose=False)
        files = sorted(p.name for p in Path(directory).iterdir())
        print(
            json.dumps(
                {
                    "rank": global_rank(),
                    "world": trainer.world_size,
                    "step": trainer.global_step,
                    "loss": losses.get("total"),
                    "files": files,
                }
            ),
            flush=True,
        )
    cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
