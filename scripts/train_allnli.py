"""Short real-data training run on the all-nli pair sample.

The script trains the text backbone on ``data/allnli/pairs.jsonl`` (512
entailment pairs converted from ``sentence-transformers/all-nli``) and reports
Recall@1/MRR before and after training on a held-out 128-pair split.

Usage (official checkpoint, MPS)::

    python scripts/train_allnli.py --steps 40 --batch-size 4 --grad-accum 2

Use ``--tiny`` for a randomly initialised small model, which exercises the same
code path in a few seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embeddinggemma2.config import EmbeddingGemma2Config
from embeddinggemma2.data import PairedTextDataset, TextCollator
from embeddinggemma2.eval.retrieval import evaluate_retrieval
from embeddinggemma2.modeling.model import EmbeddingGemma2Model
from embeddinggemma2.prompts import format_query
from embeddinggemma2.train import EmbeddingTrainer, TrainingConfig


def build_model(args, tokenizer):
    if args.tiny:
        from tests.helpers import tiny_model

        model, tokenizer, config = tiny_model()
        return model, tokenizer, config
    config = EmbeddingGemma2Config.from_json(Path(args.model_dir) / "config.json")
    model = EmbeddingGemma2Model(config)
    result = model.load_checkpoint(str(Path(args.model_dir) / "model.safetensors"))
    if result["missing_keys"] or result["unexpected_keys"]:
        raise RuntimeError(f"checkpoint mismatch: {result}")
    return model, tokenizer, config


@torch.no_grad()
def evaluate(model, tokenizer, path: str, task: str, max_length: int):
    dataset = PairedTextDataset(path, split="test")
    queries = [format_query(item.query, task) for item in dataset]
    positives = [format_query(item.positive, task) for item in dataset]
    model.eval()
    device = next(model.parameters()).device

    def encode(texts):
        batch = tokenizer(
            texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        return model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            normalize=True,
            return_last_hidden_state=False,
        )["embeddings"].float().cpu()

    q = encode(queries)
    p = encode(positives)
    labels = [{i} for i in range(len(dataset))]
    metrics = evaluate_retrieval(q, p, labels, ks=(1, 5, 10))
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/Users/whu/workspace/models/embeddinggemma-2")
    parser.add_argument("--pairs", default=str(ROOT / "data/allnli/pairs.jsonl"))
    parser.add_argument("--output-dir", default=str(ROOT / "runs/allnli-text"))
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--task", default="sentence similarity")
    parser.add_argument("--device", default=None)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = args.device or (
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    from transformers import AutoTokenizer

    if args.tiny:
        model, tokenizer, _ = build_model(args, None)
        max_length = min(args.max_length, 48)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        model, tokenizer, _ = build_model(args, tokenizer)
        max_length = args.max_length

    before = evaluate(model, tokenizer, args.pairs, args.task, max_length)
    print(json.dumps({"before": before}), flush=True)

    config = TrainingConfig(
        stage="multimodal_finetune",
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_steps=args.steps,
        warmup_steps=max(1, args.steps // 10),
        dims=(768, 256) if not args.tiny else (24, 16),
        weights={"nce": 1.0, "hinge": 0.1, "spread": 0.01},
        max_length=max_length,
        save_every=0,
        log_every=max(1, args.steps // 10),
        seed=args.seed,
        device=device,
        freeze_vision=True,
        freeze_audio=True,
    )
    collator = TextCollator(
        tokenizer,
        max_length=max_length,
        query_task=args.task,
        positive_task=args.task,
    )
    dataset = PairedTextDataset(args.pairs, split="train", num_hard_negatives=1, seed=args.seed)
    trainer = EmbeddingTrainer(model, tokenizer, config, collator)

    def eval_fn(module):
        return evaluate(module, tokenizer, args.pairs, args.task, max_length)

    last = trainer.train(dataset, max_steps=args.steps, output_dir=args.output_dir, eval_fn=eval_fn)
    after = evaluate(trainer.module, tokenizer, args.pairs, args.task, max_length)
    print(json.dumps({"after": after, "last_loss": last}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
