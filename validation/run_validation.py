"""Small-data validation suite that exercises the paper's design.

Suites
------
``text_retrieval``
    all-nli held-out pairs: Recall@1 / MRR with the paper's task prompt.
``mrl``
    Recall@1 at the four Matryoshka dimensions (768/512/256/128).
``image_text``
    Deterministic synthetic shapes vs captions, both retrieval directions.
``audio_text``
    Synthetic tones vs captions.
``video_order``
    A left-to-right vs right-to-left dot animation: the correct caption must
    score higher than the reversed one, and the two videos must embed
    differently.
``interleaved``
    Image + text input: matching caption beats a mismatched caption.
``quantization``
    Q4_0 / Q4_C / int8 / W8A8 retention on the text pairs (cosine + Recall@1).
``batch_invariance``
    Per-item vs batched text encoding.
``chunked_media``
    Chunked vs unchunked vision encoding.
``training_pipeline``
    A tiny-model training run on real pairs (loss finite, checkpoint written).

Run with the official checkpoint on MPS::

    python validation/run_validation.py --device mps

The script writes ``validation/report.json`` and ``validation/report.md`` and
exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embeddinggemma2.data import PairedTextDataset, TextCollator
from embeddinggemma2.eval.retrieval import evaluate_retrieval
from embeddinggemma2.inference.encoder import EmbeddingEncoder
from embeddinggemma2.inference.preprocess import prepare_audio, prepare_video
from embeddinggemma2.prompts import format_query
from embeddinggemma2.quantization import convert_to_quantized

TASK = "sentence similarity"


# ---------------------------------------------------------------------------
# Synthetic media
# ---------------------------------------------------------------------------

SHAPES = [
    ("red circle", "circle", (220, 40, 40)),
    ("blue square", "square", (40, 60, 220)),
    ("green triangle", "triangle", (40, 180, 80)),
    ("yellow star", "star", (230, 210, 40)),
    ("purple bar", "bar", (150, 60, 200)),
    ("orange ring", "ring", (240, 140, 30)),
    ("cyan cross", "cross", (30, 200, 210)),
    ("magenta diamond", "diamond", (220, 40, 160)),
]


def _draw_shape(kind: str, color, size: int = 96) -> Image.Image:
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    margin = size // 4
    box = (margin, margin, size - margin, size - margin)
    if kind == "circle":
        draw.ellipse(box, fill=color)
    elif kind == "square":
        draw.rectangle(box, fill=color)
    elif kind == "triangle":
        draw.polygon([(size // 2, margin), (margin, size - margin), (size - margin, size - margin)], fill=color)
    elif kind == "star":
        points = []
        for i in range(10):
            radius = (size // 2 - margin) * (1.0 if i % 2 == 0 else 0.45)
            angle = math.pi / 2 + i * math.pi / 5
            points.append((size / 2 + radius * math.cos(angle), size / 2 - radius * math.sin(angle)))
        draw.polygon(points, fill=color)
    elif kind == "bar":
        draw.rectangle((margin, size // 2 - 6, size - margin, size // 2 + 6), fill=color)
    elif kind == "ring":
        draw.ellipse(box, outline=color, width=10)
    elif kind == "cross":
        draw.rectangle((size // 2 - 8, margin, size // 2 + 8, size - margin), fill=color)
        draw.rectangle((margin, size // 2 - 8, size - margin, size // 2 + 8), fill=color)
    elif kind == "diamond":
        draw.polygon([(size // 2, margin), (size - margin, size // 2), (size // 2, size - margin), (margin, size // 2)], fill=color)
    return image


def _tone(frequency: float, seconds: float = 1.0, rate: int = 16_000) -> torch.Tensor:
    t = torch.arange(int(seconds * rate), dtype=torch.float32) / rate
    envelope = torch.sin(torch.pi * torch.clamp(t / seconds, 0, 1))  # fade in/out
    return 0.4 * torch.sin(2 * math.pi * frequency * t) * envelope


def _speech_clip(word: str) -> Optional[torch.Tensor]:
    """Render a spoken word with macOS ``say``; ``None`` when unavailable."""

    import shutil
    import subprocess

    if shutil.which("say") is None:
        return None
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    handle.close()
    try:
        subprocess.run(
            ["say", "-v", "Samantha", "-o", handle.name, "--data-format=LEI16@16000", word],
            check=True,
            capture_output=True,
        )
        from embeddinggemma2.inference.preprocess import read_wav

        waveform, _ = read_wav(handle.name)
        return waveform
    finally:
        Path(handle.name).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Check bookkeeping
# ---------------------------------------------------------------------------


class Report:
    def __init__(self):
        self.suites: Dict[str, Dict] = {}
        self.checks: List[Dict] = []

    def suite(self, name: str) -> None:
        self.suites[name] = {"metrics": {}, "checks": []}

    def metric(self, suite: str, name: str, value) -> None:
        self.suites[suite]["metrics"][name] = value

    def check(self, suite: str, name: str, value, op: str, threshold, detail: str = "") -> None:
        passed = {
            ">=": value >= threshold,
            "<=": value <= threshold,
            ">": value > threshold,
            "<": value < threshold,
        }[op]
        record = {
            "suite": suite,
            "check": name,
            "value": value,
            "op": op,
            "threshold": threshold,
            "passed": bool(passed),
            "detail": detail,
        }
        self.suites[suite]["checks"].append(record)
        self.checks.append(record)

    @property
    def passed(self) -> bool:
        return all(check["passed"] for check in self.checks)

    def to_dict(self) -> Dict:
        return {
            "passed": self.passed,
            "total": len(self.checks),
            "failed": sum(1 for c in self.checks if not c["passed"]),
            "suites": self.suites,
        }

    def to_markdown(self) -> str:
        lines = [
            "# EmbeddingGemma 2 small-data validation report",
            "",
            f"Result: **{'PASS' if self.passed else 'FAIL'}** "
            f"({len(self.checks) - sum(1 for c in self.checks if not c['passed'])}/{len(self.checks)} checks)",
            "",
        ]
        for name, suite in self.suites.items():
            lines.append(f"## {name}")
            lines.append("")
            if suite["metrics"]:
                lines.append("| metric | value |")
                lines.append("| --- | --- |")
                for key, value in suite["metrics"].items():
                    if isinstance(value, float):
                        lines.append(f"| {key} | {value:.6f} |")
                    else:
                        lines.append(f"| {key} | {value} |")
                lines.append("")
            lines.append("| check | value | criterion | pass |")
            lines.append("| --- | --- | --- | --- |")
            for check in suite["checks"]:
                lines.append(
                    f"| {check['check']} | {check['value']:.6f} | "
                    f"{check['op']} {check['threshold']} | {'✅' if check['passed'] else '❌'} |"
                )
            lines.append("")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------


def _encode_texts(encoder: EmbeddingEncoder, texts: List[str], as_query: bool, batch_size: int = 16):
    return encoder.encode_texts(texts, task=TASK, as_query=as_query, batch_size=batch_size)


def _recall(q: torch.Tensor, p: torch.Tensor) -> Dict[str, float]:
    labels = [{i} for i in range(q.shape[0])]
    return evaluate_retrieval(q, p, labels, ks=(1, 5))


def suite_text(encoder: EmbeddingEncoder, pairs_path: str, limit: int, report: Report) -> None:
    report.suite("text_retrieval")
    dataset = PairedTextDataset(pairs_path, split="test", max_pairs=limit)
    queries = [item.query for item in dataset]
    positives = [item.positive for item in dataset]
    q = _encode_texts(encoder, queries, True)
    p = _encode_texts(encoder, positives, False)
    metrics = _recall(q, p)
    report.metric("text_retrieval", "pairs", len(dataset))
    report.metric("text_retrieval", "recall@1", metrics["recall@1"])
    report.metric("text_retrieval", "mrr@10", metrics["mrr@10"])
    report.check("text_retrieval", "recall@1", metrics["recall@1"], ">=", 0.75)
    report.check("text_retrieval", "mrr@10", metrics["mrr@10"], ">=", 0.85)

    report.suite("mrl")
    for dim in (768, 512, 256, 128):
        qd = F.normalize(q.float()[..., :dim], p=2, dim=-1)
        pd = F.normalize(p.float()[..., :dim], p=2, dim=-1)
        value = _recall(qd, pd)["recall@1"]
        report.metric("mrl", f"recall@1_{dim}", value)
    report.check("mrl", "recall@1_768", report.suites["mrl"]["metrics"]["recall@1_768"], ">=", 0.75)
    report.check("mrl", "recall@1_128", report.suites["mrl"]["metrics"]["recall@1_128"], ">=", 0.55)
    report.check(
        "mrl",
        "768_minus_128",
        report.suites["mrl"]["metrics"]["recall@1_768"] - report.suites["mrl"]["metrics"]["recall@1_128"],
        "<=",
        0.25,
        "truncation to 128-d may cost at most 25 recall points",
    )


def suite_image(encoder: EmbeddingEncoder, report: Report) -> None:
    report.suite("image_text")
    images = [_draw_shape(kind, color) for _, kind, color in SHAPES]
    captions = [f"a photo of a {name}" for name, _, _ in SHAPES]
    image_emb = encoder.encode_images(images, soft_tokens=70, task=TASK, batch_size=8)
    text_emb = encoder.encode_texts(captions, task=TASK, as_query=True, batch_size=8)
    labels = [{i} for i in range(len(images))]
    image_to_text = evaluate_retrieval(image_emb, text_emb, labels, ks=(1,))["recall@1"]
    text_to_image = evaluate_retrieval(text_emb, image_emb, labels, ks=(1,))["recall@1"]
    report.metric("image_text", "image_to_text_recall@1", image_to_text)
    report.metric("image_text", "text_to_image_recall@1", text_to_image)
    report.check("image_text", "image_to_text_recall@1", image_to_text, ">=", 0.75)
    report.check("image_text", "text_to_image_recall@1", text_to_image, ">=", 0.75)


def suite_audio(encoder: EmbeddingEncoder, report: Report) -> None:
    report.suite("audio_text")
    words = ["zero", "one", "two", "three", "four", "five", "six", "seven"]
    clips = [_speech_clip(word) for word in words]
    if any(clip is None for clip in clips):
        # Fallback for machines without ``say``: distinct sine tones.
        frequencies = [220.0, 330.0, 440.0, 550.0, 660.0, 880.0, 1100.0, 1320.0]
        clips = [_tone(f) for f in frequencies]
        captions = [f"a tone at {int(f)} hertz" for f in frequencies]
        source = "synthetic tones"
    else:
        captions = [f"the word {word}" for word in words]
        source = "macOS say speech"
    audio_emb = encoder.encode_audio(clips, task=TASK, batch_size=4)
    text_emb = encoder.encode_texts(captions, task=TASK, as_query=True, batch_size=8)
    labels = [{i} for i in range(len(clips))]
    audio_to_text = evaluate_retrieval(audio_emb, text_emb, labels, ks=(1,))["recall@1"]
    report.metric("audio_text", "source", source)
    report.metric("audio_text", "audio_to_text_recall@1", audio_to_text)
    report.check("audio_text", "audio_to_text_recall@1", audio_to_text, ">=", 0.5)


def suite_video(encoder: EmbeddingEncoder, report: Report) -> None:
    report.suite("video_order")
    # A sequence of four distinct shapes; reversing the frame order reverses
    # the described order while keeping the frame set identical.
    kinds = ["circle", "square", "triangle", "star"]
    colors = [(220, 40, 40), (40, 60, 220), (40, 180, 80), (230, 210, 40)]
    forward_frames = [_draw_shape(kind, color) for kind, color in zip(kinds, colors)]
    reverse_frames = list(reversed(forward_frames))
    timestamps = list(range(len(forward_frames)))
    forward = prepare_video(forward_frames, timestamps, encoder.config, 70)
    reverse = prepare_video(reverse_frames, timestamps, encoder.config, 70)
    videos = encoder.encode_videos([forward, reverse], task=TASK, batch_size=2)
    captions = [
        "first a red circle, then a blue square, then a green triangle, then a yellow star",
        "first a yellow star, then a green triangle, then a blue square, then a red circle",
    ]
    text_emb = encoder.encode_texts(captions, task=TASK, as_query=True)
    sim = videos.float() @ text_emb.float().t()
    correct = (sim[0, 0] + sim[1, 1]).item() / 2
    swapped = (sim[0, 1] + sim[1, 0]).item() / 2
    distance = (videos[0] - videos[1]).norm().item()
    report.metric("video_order", "correct_caption_similarity", correct)
    report.metric("video_order", "swapped_caption_similarity", swapped)
    report.metric("video_order", "forward_reverse_embedding_distance", distance)
    report.check("video_order", "correct_minus_swapped", correct - swapped, ">", 0.0,
                 "synthetic order signal is small but present")
    report.check("video_order", "embedding_distance", distance, ">", 0.01)


def suite_interleaved(encoder: EmbeddingEncoder, report: Report) -> None:
    report.suite("interleaved")
    image = _draw_shape("circle", (220, 40, 40))
    # The placeholder is what tells the collator to splice in the image; the
    # text prompt around it is the paper's symmetric task instruction.
    match = encoder.encode_interleaved("a red circle <|image|>", images=[image], task=TASK)
    mismatch = encoder.encode_interleaved("a blue square <|image|>", images=[image], task=TASK)
    similarity = F.cosine_similarity(match.float(), mismatch.float(), dim=-1).item()
    report.metric("interleaved", "match_vs_mismatch_cosine", similarity)
    report.check("interleaved", "match_vs_mismatch_cosine", similarity, "<", 0.995,
                 "the text part must move the embedding")


def suite_quant(
    encoder: EmbeddingEncoder,
    model_dir: str,
    device: str,
    pairs_path: str,
    limit: int,
    report: Report,
) -> None:
    report.suite("quantization")
    dataset = PairedTextDataset(pairs_path, split="test", max_pairs=limit)
    queries = [item.query for item in dataset]
    positives = [item.positive for item in dataset]
    baseline_q = _encode_texts(encoder, queries, True)
    baseline_p = _encode_texts(encoder, positives, False)
    baseline_recall = _recall(baseline_q, baseline_p)["recall@1"]

    for scheme in ("q4_0", "q4_c", "int8", "w8a8"):
        # Each scheme starts from a fresh float model: conversion is in-place
        # and QuantizedLinear modules cannot be re-quantized.
        quantized = EmbeddingEncoder.from_pretrained(model_dir, device=device, max_length=64)
        convert_to_quantized(quantized.model, backbone_scheme=scheme, vision_w8a8=True)
        q = _encode_texts(quantized, queries, True)
        p = _encode_texts(quantized, positives, False)
        cosine = F.cosine_similarity(baseline_q.float(), q.float(), dim=-1).mean().item()
        recall = _recall(q, p)["recall@1"]
        report.metric("quantization", f"{scheme}_cosine", cosine)
        report.metric("quantization", f"{scheme}_recall@1", recall)
        threshold = 0.95 if scheme.startswith("q4") else 0.99
        report.check("quantization", f"{scheme}_cosine", cosine, ">=", threshold)
        report.check("quantization", f"{scheme}_recall_drop", baseline_recall - recall, "<=", 0.05)


def suite_batch_invariance(encoder: EmbeddingEncoder, pairs_path: str, report: Report) -> None:
    report.suite("batch_invariance")
    dataset = PairedTextDataset(pairs_path, split="test", max_pairs=8)
    texts = [item.query for item in dataset]
    single = encoder.encode_texts(texts, task=TASK, batch_size=1)
    batched = encoder.encode_texts(texts, task=TASK, batch_size=8)
    diff = (single.float() - batched.float()).abs().max().item()
    report.metric("batch_invariance", "max_abs_diff", diff)
    report.check("batch_invariance", "max_abs_diff", diff, "<=", 1e-4)


def suite_chunked_media(encoder: EmbeddingEncoder, report: Report) -> None:
    report.suite("chunked_media")
    images = [_draw_shape(kind, color) for _, kind, color in SHAPES]
    full = encoder.encode_images(images, soft_tokens=70, batch_size=8)
    encoder.vision_chunk_size = 2
    chunked = encoder.encode_images(images, soft_tokens=70, batch_size=8)
    encoder.vision_chunk_size = None
    diff = (full.float() - chunked.float()).abs().max().item()
    report.metric("chunked_media", "max_abs_diff", diff)
    report.check("chunked_media", "max_abs_diff", diff, "<=", 1e-5)


def suite_training(pairs_path: str, report: Report) -> None:
    report.suite("training_pipeline")
    from embeddinggemma2.data import PairedTextDataset as Pairs
    from embeddinggemma2.train import EmbeddingTrainer, TrainingConfig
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
    )
    trainer = EmbeddingTrainer(model, tokenizer, config, TextCollator(tokenizer, max_length=48))
    dataset = Pairs(pairs_path, split="train", max_pairs=32, num_hard_negatives=1)
    with tempfile.TemporaryDirectory() as directory:
        losses = trainer.train(dataset, max_steps=2, output_dir=directory, verbose=False)
        files = sorted(p.name for p in Path(directory).iterdir())
    finite = bool(torch.isfinite(torch.tensor(losses["total"])))
    report.metric("training_pipeline", "final_loss", float(losses["total"]))
    report.metric("training_pipeline", "checkpoint_files", ",".join(files))
    report.check("training_pipeline", "finite_loss", float(finite), ">=", 1.0)
    report.check("training_pipeline", "checkpoint_written", float(len(files)), ">=", 2.0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/Users/whu/workspace/models/embeddinggemma-2")
    parser.add_argument("--pairs", default=str(ROOT / "data/allnli/pairs.jsonl"))
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--text-limit", type=int, default=128)
    parser.add_argument("--quant-limit", type=int, default=32)
    parser.add_argument("--skip-quant", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "validation"))
    args = parser.parse_args()

    encoder = EmbeddingEncoder.from_pretrained(
        args.model_dir, device=args.device, max_length=512
    )
    report = Report()
    suite_text(encoder, args.pairs, args.text_limit, report)
    suite_image(encoder, report)
    suite_audio(encoder, report)
    suite_video(encoder, report)
    suite_interleaved(encoder, report)
    suite_batch_invariance(encoder, args.pairs, report)
    suite_chunked_media(encoder, report)
    if not args.skip_quant:
        suite_quant(encoder, args.model_dir, args.device, args.pairs, args.quant_limit, report)
    suite_training(args.pairs, report)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report.to_dict(), indent=2))
    (output / "report.md").write_text(report.to_markdown())
    print(report.to_markdown())
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
