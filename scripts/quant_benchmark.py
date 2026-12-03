"""Latency / memory / error benchmark for the quantization schemes.

Compares float32 ``nn.Linear`` against ``QuantizedLinear`` for Q4_0, Q4_C,
int8 and W8A8 on realistic EmbeddingGemma 2 projection shapes.  The chunked
dequantize path is the default; ``--cached`` measures the old "materialise the
full float weight once" behaviour for reference.

Usage::

    python scripts/quant_benchmark.py --device mps --repeats 50
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embeddinggemma2.quantization import QuantizedLinear

SHAPES = [(2048, 512), (512, 2048), (1024, 512)]


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _time(fn, device, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    _sync(device)
    return (time.perf_counter() - start) / repeats * 1000.0


def _peak_memory(device) -> int:
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def bench_shape(out_features: int, in_features: int, args) -> list:
    device = torch.device(args.device)
    torch.manual_seed(0)
    linear = nn.Linear(in_features, out_features, bias=True).to(device)
    x = torch.randn(args.batch, in_features, device=device)
    with torch.no_grad():
        reference = linear(x)

    rows = []
    for scheme in ("q4_0", "q4_c", "int8", "w8a8"):
        act_bits = 8 if scheme == "w8a8" else 0
        module = QuantizedLinear(
            linear,
            scheme=scheme,
            act_bits=act_bits,
            chunk_bytes=args.chunk_bytes,
            cache_dequantized=args.cached,
        ).to(device)
        with torch.no_grad():
            actual = module(x)
            rel = ((actual - reference).norm() / reference.norm()).item()
            mae = (actual - reference).abs().max().item()
            latency = _time(lambda: module(x), device, args.warmup, args.repeats)
            peak = _peak_memory(device)
        packed_bytes = module.packed_bytes()
        float_bytes = linear.weight.numel() * linear.weight.element_size()
        rows.append(
            {
                "shape": f"{out_features}x{in_features}",
                "scheme": scheme,
                "act_bits": act_bits,
                "rel_error": rel,
                "max_abs_error": mae,
                "latency_ms": latency,
                "packed_mb": packed_bytes / 2**20,
                "compression": float_bytes / max(1, packed_bytes),
                "peak_mb": peak / 2**20,
            }
        )
    with torch.no_grad():
        float_latency = _time(lambda: linear(x), device, args.warmup, args.repeats)
    rows.append(
        {
            "shape": f"{out_features}x{in_features}",
            "scheme": "float32",
            "act_bits": 0,
            "rel_error": 0.0,
            "max_abs_error": 0.0,
            "latency_ms": float_latency,
            "packed_mb": linear.weight.numel() * 4 / 2**20,
            "compression": 1.0,
            "peak_mb": _peak_memory(device) / 2**20,
        }
    )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--chunk-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    rows = []
    for out_features, in_features in SHAPES:
        rows.extend(bench_shape(out_features, in_features, args))

    header = (
        f"{'shape':>12} {'scheme':>8} {'act':>4} {'rel_err':>9} "
        f"{'max_err':>9} {'ms':>8} {'packedMB':>9} {'x':>5} {'peakMB':>8}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['shape']:>12} {row['scheme']:>8} {row['act_bits']:>4} "
            f"{row['rel_error']:>9.4f} {row['max_abs_error']:>9.4f} "
            f"{row['latency_ms']:>8.2f} {row['packed_mb']:>9.2f} "
            f"{row['compression']:>5.2f} {row['peak_mb']:>8.1f}"
        )
    if args.output:
        Path(args.output).write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
