"""Encoder-level benchmark: float vs fused vs quantized text embeddings.

Runs the official checkpoint on a small real pair sample and reports latency,
peak memory and embedding fidelity (mean cosine to the float baseline plus
Recall@1 on the held-out pairs).

Usage::

    python scripts/bench_encoder.py --device mps --limit 64 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embeddinggemma2.data import PairedTextDataset
from embeddinggemma2.eval.retrieval import evaluate_retrieval
from embeddinggemma2.inference.encoder import EmbeddingEncoder
from embeddinggemma2.quantization import convert_to_quantized


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def _peak(device: str) -> float:
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    return 0.0


def _timed(fn, device: str) -> float:
    _sync(device)
    start = time.perf_counter()
    result = fn()
    _sync(device)
    return time.perf_counter() - start, result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/Users/whu/workspace/models/embeddinggemma-2")
    parser.add_argument("--pairs", default=str(ROOT / "data/allnli/pairs.jsonl"))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--scheme", default="q4_0")
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args()

    dataset = PairedTextDataset(args.pairs, split="test", max_pairs=args.limit)
    queries = [item.query for item in dataset]
    positives = [item.positive for item in dataset]
    labels = [{i} for i in range(len(dataset))]

    encoder = EmbeddingEncoder.from_pretrained(args.model_dir, device=args.device, max_length=args.max_length)
    baseline_time, baseline_q = _timed(
        lambda: encoder.encode_texts(queries, batch_size=args.batch_size), args.device
    )
    _, baseline_p = _timed(
        lambda: encoder.encode_texts(positives, as_query=False, batch_size=args.batch_size), args.device
    )
    baseline_metrics = evaluate_retrieval(baseline_q, baseline_p, labels, ks=(1,))
    baseline_peak = _peak(args.device)
    print(
        json.dumps(
            {
                "variant": "float32",
                "seconds": round(baseline_time, 3),
                "peak_mb": round(baseline_peak, 1),
                "recall@1": baseline_metrics["recall@1"],
            }
        ),
        flush=True,
    )

    encoder.model.enable_inference_fusion(True)
    fused_time, fused_q = _timed(
        lambda: encoder.encode_texts(queries, batch_size=args.batch_size), args.device
    )
    _, fused_p = _timed(
        lambda: encoder.encode_texts(positives, as_query=False, batch_size=args.batch_size), args.device
    )
    fused_metrics = evaluate_retrieval(fused_q, fused_p, labels, ks=(1,))
    cosine = torch.nn.functional.cosine_similarity(baseline_q.float(), fused_q.float(), dim=-1).mean().item()
    print(
        json.dumps(
            {
                "variant": "fused",
                "seconds": round(fused_time, 3),
                "speedup": round(baseline_time / max(fused_time, 1e-9), 3),
                "mean_cosine_to_float": round(cosine, 6),
                "recall@1": fused_metrics["recall@1"],
            }
        ),
        flush=True,
    )
    encoder.model.enable_inference_fusion(False)

    stats = convert_to_quantized(encoder.model, backbone_scheme=args.scheme)
    quant_time, quant_q = _timed(
        lambda: encoder.encode_texts(queries, batch_size=args.batch_size), args.device
    )
    _, quant_p = _timed(
        lambda: encoder.encode_texts(positives, as_query=False, batch_size=args.batch_size), args.device
    )
    quant_metrics = evaluate_retrieval(quant_q, quant_p, labels, ks=(1,))
    cosine = torch.nn.functional.cosine_similarity(baseline_q.float(), quant_q.float(), dim=-1).mean().item()
    print(
        json.dumps(
            {
                "variant": args.scheme,
                "seconds": round(quant_time, 3),
                "speedup": round(baseline_time / max(quant_time, 1e-9), 3),
                "mean_cosine_to_float": round(cosine, 6),
                "recall@1": quant_metrics["recall@1"],
                "replaced_linears": stats,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
