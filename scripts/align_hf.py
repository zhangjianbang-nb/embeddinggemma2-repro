#!/usr/bin/env python3
"""Numerical alignment against the official ``transformers`` implementation.

The public ``google/embeddinggemma-2`` checkpoint is loaded twice:

* once through ``transformers.AutoModel`` (the reference implementation), and
* once through this repository's ``EmbeddingGemma2Model``.

Both models run in float32 on the same inputs.  The script compares the final
outputs **and every transformer layer** for the text backbone, vision tower and
audio tower, plus the multimodal image-in-text path.  Results are written to
``docs/hf_parity.json`` and ``docs/hf_parity.md``.

Usage::

    python scripts/align_hf.py --model-dir /path/to/embeddinggemma-2
    python scripts/align_hf.py --device mps --skip-audio
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embeddinggemma2.config import EmbeddingGemma2Config
from embeddinggemma2.modeling.audio import log_mel_spectrogram
from embeddinggemma2.modeling.model import EmbeddingGemma2Model


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------


def _first_tensor(value: Any) -> Optional[torch.Tensor]:
    """Extract the main tensor from a layer output (tensor/tuple/dict)."""

    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    if isinstance(value, dict):
        for key in ("last_hidden_state", "hidden_states"):
            if key in value:
                return _first_tensor(value[key])
    return None


def tensor_stats(reference: torch.Tensor, candidate: torch.Tensor) -> Dict[str, Any]:
    """Max/mean absolute error and cosine similarity between two tensors."""

    reference = reference.detach().float()
    candidate = candidate.detach().float()
    if reference.shape != candidate.shape:
        return {
            "shape_reference": list(reference.shape),
            "shape_candidate": list(candidate.shape),
            "max_abs": float("inf"),
            "mean_abs": float("inf"),
            "cosine": 0.0,
        }
    diff = (reference - candidate).abs()
    cosine = F.cosine_similarity(
        reference.reshape(1, -1), candidate.reshape(1, -1), dim=-1, eps=1e-12
    ).item()
    return {
        "shape": list(reference.shape),
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "cosine": cosine,
    }


def run_capture(
    layers: Sequence[torch.nn.Module], fn: Callable[[], Any]
) -> tuple[Any, List[torch.Tensor]]:
    """Run ``fn`` while recording the output of every layer in ``layers``."""

    captured: List[torch.Tensor] = []
    handles = []
    for layer in layers:
        handles.append(
            layer.register_forward_hook(
                lambda _module, _inputs, output: captured.append(_first_tensor(output))
            )
        )
    try:
        result = fn()
    finally:
        for handle in handles:
            handle.remove()
    return result, captured


def compare_layers(
    reference: Sequence[torch.Tensor], candidate: Sequence[torch.Tensor]
) -> Dict[str, Any]:
    if len(reference) != len(candidate):
        return {
            "num_layers": len(reference),
            "num_layers_candidate": len(candidate),
            "max_abs": float("inf"),
            "mean_abs": float("inf"),
            "cosine": 0.0,
        }
    rows = [tensor_stats(a, b) for a, b in zip(reference, candidate)]
    worst = max(rows, key=lambda row: row["max_abs"])
    return {
        "num_layers": len(rows),
        "max_abs": worst["max_abs"],
        "mean_abs": max(row["mean_abs"] for row in rows),
        "cosine": min(row["cosine"] for row in rows),
        "worst_layer": int(rows.index(worst)),
        "per_layer": rows,
    }


def mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def _record(
    report: Dict[str, Any],
    name: str,
    reference: torch.Tensor,
    candidate: torch.Tensor,
    tolerance: float,
    layers: Optional[Dict[str, Any]] = None,
) -> None:
    stats = tensor_stats(reference, candidate)
    passed = stats["max_abs"] <= tolerance and stats["cosine"] >= 0.99999
    entry: Dict[str, Any] = {
        "reference": "transformers",
        "tolerance_max_abs": tolerance,
        "passed": bool(passed),
        **stats,
    }
    if layers is not None:
        entry["layers"] = layers
        entry["passed"] = bool(
            entry["passed"]
            and layers["max_abs"] <= tolerance
            and layers["cosine"] >= 0.99999
        )
    report["cases"][name] = entry


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        default="/Users/whu/workspace/models/embeddinggemma-2",
        help="directory containing config.json and model.safetensors",
    )
    parser.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    parser.add_argument(
        "--output-dir", default=str(ROOT / "docs"), help="where to write reports"
    )
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument(
        "--include-video",
        action="store_true",
        help="also align the video-in-text path (slower)",
    )
    parser.add_argument("--max-text-length", type=int, default=96)
    args = parser.parse_args()

    device = torch.device(args.device)
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading reference model from {model_dir} ({device})", flush=True)
    from transformers import AutoFeatureExtractor, AutoModel, AutoProcessor, AutoTokenizer

    reference = AutoModel.from_pretrained(
        str(model_dir), dtype=torch.float32, low_cpu_mem_usage=True
    ).to(device)
    reference.eval()

    print("loading repository model", flush=True)
    config = EmbeddingGemma2Config.from_json(model_dir / "config.json")
    candidate = EmbeddingGemma2Model(config)
    load_info = candidate.load_checkpoint(
        str(model_dir / "model.safetensors"),
        strict=True,
        dtype=torch.float32,
        device=device,
    )
    candidate.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    report: Dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_dir": str(model_dir),
        "device": str(device),
        "dtype": "float32",
        "checkpoint_load": load_info,
        "cases": {},
    }

    # ------------------------------------------------------------------
    # Text backbone
    # ------------------------------------------------------------------
    texts = [
        "What is the capital of France?",
        "A photo of a cat sleeping on a sofa.",
        "Embedding models map sentences to dense vectors.",
    ]
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=args.max_text_length,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    print("aligning text backbone (24 layers)", flush=True)
    hf_text, hf_text_layers = run_capture(
        reference.language_model.layers,
        lambda: reference.language_model(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        ),
    )
    our_text, our_text_layers = run_capture(
        candidate.language_model.layers,
        lambda: candidate.language_model(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True
        ),
    )
    hf_hidden = hf_text.last_hidden_state
    our_hidden = our_text["last_hidden_state"]
    _record(
        report,
        "text_last_hidden_state",
        hf_hidden,
        our_hidden,
        1e-5,
        compare_layers(hf_text_layers, our_text_layers),
    )

    hf_pooled = mean_pool(hf_hidden, attention_mask)
    our_pooled = candidate.language_model.pool(
        our_hidden, attention_mask, normalize=False
    )
    _record(report, "text_mean_pooled", hf_pooled, our_pooled, 1e-5)
    _record(
        report,
        "text_normalized_embedding",
        F.normalize(hf_pooled, dim=-1),
        F.normalize(our_pooled, dim=-1),
        1e-5,
    )

    # Top-level forward, including pooling, must agree as well.
    hf_top = reference(
        input_ids=input_ids, attention_mask=attention_mask, return_dict=True
    ).last_hidden_state
    our_top = candidate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_last_hidden_state=True,
    )["last_hidden_state"]
    _record(report, "text_top_level_hidden_state", hf_top, our_top, 1e-5)

    processor = AutoProcessor.from_pretrained(str(model_dir))

    # ------------------------------------------------------------------
    # Vision tower and image-in-text
    # ------------------------------------------------------------------
    if not args.skip_vision:
        from PIL import Image

        # A deterministic 96x96 pattern; the processor resizes/pads it to the
        # model's 280-soft-token budget.
        yy, xx = np.meshgrid(np.arange(96), np.arange(96), indexing="ij")
        pixels = np.stack(
            [
                (xx % 16) / 15.0,
                (yy % 16) / 15.0,
                ((xx // 8 + yy // 8) % 2).astype(np.float32),
            ],
            axis=-1,
        )
        image = Image.fromarray((pixels * 255).astype(np.uint8))
        vision_batch = processor(
            text=["<|image|>a synthetic checkerboard"],
            images=[image],
            return_tensors="pt",
        )
        pixel_values = vision_batch["pixel_values"].to(device)
        image_position_ids = vision_batch["image_position_ids"].to(device)

        print(
            f"aligning vision tower ({pixel_values.shape[0]} image, "
            f"{pixel_values.shape[1]} patches, 16 layers)",
            flush=True,
        )
        hf_vision_out, hf_vision_layers = run_capture(
            reference.vision_tower.encoder.layers,
            lambda: reference.get_image_features(
                pixel_values, image_position_ids, return_dict=True
            ),
        )
        our_vision_out, our_vision_layers = run_capture(
            candidate.vision_tower.encoder.layers,
            lambda: candidate._vision_features(pixel_values, image_position_ids),
        )
        hf_vision = torch.cat(hf_vision_out.pooler_output, dim=0)
        _record(
            report,
            "vision_soft_tokens",
            hf_vision,
            our_vision_out,
            1e-5,
            compare_layers(hf_vision_layers, our_vision_layers),
        )

        print("aligning image-in-text multimodal forward", flush=True)
        mm_ids = vision_batch["input_ids"].to(device)
        mm_mask = vision_batch["attention_mask"].to(device)
        hf_mm, hf_mm_layers = run_capture(
            reference.language_model.layers,
            lambda: reference(
                input_ids=mm_ids,
                attention_mask=mm_mask,
                pixel_values=pixel_values,
                image_position_ids=image_position_ids,
                return_dict=True,
            ),
        )
        our_mm, our_mm_layers = run_capture(
            candidate.language_model.layers,
            lambda: candidate(
                input_ids=mm_ids,
                attention_mask=mm_mask,
                pixel_values=pixel_values,
                image_position_ids=image_position_ids,
                return_dict=True,
            ),
        )
        _record(
            report,
            "image_in_text_hidden_state",
            hf_mm.last_hidden_state,
            our_mm["last_hidden_state"],
            1e-5,
            compare_layers(hf_mm_layers, our_mm_layers),
        )
        hf_mm_pooled = mean_pool(hf_mm.last_hidden_state, mm_mask)
        _record(
            report,
            "image_in_text_mean_pooled",
            hf_mm_pooled,
            candidate.language_model.pool(
                our_mm["last_hidden_state"], mm_mask, normalize=False
            ),
            1e-5,
        )

        if args.include_video:
            print("aligning video-in-text multimodal forward", flush=True)
            # Two identical frames, each contributing 280 soft tokens.
            frames = pixel_values.repeat(2, 1, 1)
            frame_positions = image_position_ids.repeat(2, 1, 1)
            video_token = int(config.video_token_id)
            bos = tokenizer.bos_token_id
            eos = tokenizer.eos_token_id
            video_ids = torch.tensor(
                [[bos] + [video_token] * 560 + [eos]], device=device
            )
            video_mask = torch.ones_like(video_ids)
            num_frames = torch.tensor([2], device=device)
            hf_video = reference(
                input_ids=video_ids,
                attention_mask=video_mask,
                pixel_values_videos=frames,
                video_position_ids=frame_positions,
                num_frames_per_video=num_frames,
                return_dict=True,
            )
            our_video = candidate(
                input_ids=video_ids,
                attention_mask=video_mask,
                pixel_values_videos=frames,
                video_position_ids=frame_positions,
                num_frames_per_video=num_frames,
                return_dict=True,
            )
            _record(
                report,
                "video_in_text_hidden_state",
                hf_video.last_hidden_state,
                our_video["last_hidden_state"],
                1e-5,
            )

    # ------------------------------------------------------------------
    # Audio tower and log-mel front-end
    # ------------------------------------------------------------------
    if not args.skip_audio:
        feature_extractor = AutoFeatureExtractor.from_pretrained(str(model_dir))
        sample_rate = 16_000
        time = np.arange(sample_rate, dtype=np.float32) / sample_rate
        waveform = (0.2 * np.sin(2 * math.pi * 440 * time)).astype(np.float32)
        features = feature_extractor(
            [waveform], sampling_rate=sample_rate, return_tensors="pt"
        )
        input_features = features["input_features"].to(device)
        input_features_mask = features["input_features_mask"].to(device)

        print(
            f"aligning audio tower ({input_features.shape[1]} frames, 12 layers)",
            flush=True,
        )
        hf_audio, hf_audio_layers = run_capture(
            reference.audio_tower.layers,
            lambda: reference.audio_tower(
                input_features, input_features_mask, return_dict=True
            ),
        )
        our_audio, our_audio_layers = run_capture(
            candidate.audio_tower.layers,
            lambda: candidate.audio_tower(input_features, input_features_mask),
        )
        our_audio_hidden, our_audio_mask = our_audio
        _record(
            report,
            "audio_last_hidden_state",
            hf_audio.last_hidden_state,
            our_audio_hidden,
            1e-5,
            compare_layers(hf_audio_layers, our_audio_layers),
        )
        _record(
            report,
            "audio_output_mask",
            hf_audio.attention_mask.float(),
            our_audio_mask.float(),
            0.0,
        )

        hf_audio_proj = reference.get_audio_features(
            input_features, input_features_mask, return_dict=True
        )
        hf_audio_tokens = hf_audio_proj.pooler_output[hf_audio_proj.attention_mask]
        our_audio_tokens = candidate._audio_features(
            input_features, input_features_mask
        )
        _record(
            report,
            "audio_projected_soft_tokens",
            hf_audio_tokens,
            our_audio_tokens,
            1e-5,
        )

        # The front-end is an independent implementation; compare it with the
        # official feature extractor on the same waveform.
        our_mel = log_mel_spectrogram(torch.from_numpy(waveform), config.audio_config)
        _record(
            report,
            "audio_log_mel_frontend",
            features["input_features"][0],
            our_mel,
            1e-3,
        )

    # ------------------------------------------------------------------
    # Summary and reports
    # ------------------------------------------------------------------
    cases = report["cases"]
    failures = [name for name, entry in cases.items() if not entry["passed"]]
    worst = max(cases.items(), key=lambda item: item[1]["max_abs"])
    report["summary"] = {
        "num_cases": len(cases),
        "num_passed": len(cases) - len(failures),
        "num_failed": len(failures),
        "failed_cases": failures,
        "worst_case": worst[0],
        "worst_max_abs": worst[1]["max_abs"],
        "all_passed": not failures,
    }

    json_path = output_dir / "hf_parity.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# Numerical alignment with the official `transformers` implementation",
        "",
        f"- Model: `{model_dir}`",
        f"- Device / dtype: `{device}` / float32",
        f"- Created: {report['created_at']}",
        f"- Cases: **{report['summary']['num_passed']}/{report['summary']['num_cases']} passed**",
        "",
        "Both models are loaded from the same `model.safetensors`. The reference",
        "column is `transformers.AutoModel`; the candidate column is this",
        "repository's implementation. `max abs` is the largest element-wise",
        "difference; `layers` reports the worst layer of the stack.",
        "",
        "| case | shape | max abs | mean abs | cosine | worst layer | status |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, entry in cases.items():
        shape = "x".join(str(dim) for dim in entry.get("shape", []))
        layer_max = entry.get("layers", {}).get("max_abs")
        layer_text = f"{layer_max:.3e}" if layer_max is not None else "—"
        status = "PASS" if entry["passed"] else "**FAIL**"
        lines.append(
            f"| `{name}` | {shape} | {entry['max_abs']:.3e} | "
            f"{entry['mean_abs']:.3e} | {entry['cosine']:.9f} | "
            f"{layer_text} | {status} |"
        )
    lines += [
        "",
        "Layer-by-layer details (including the per-layer max-abs curves) are in",
        "`docs/hf_parity.json`.",
        "",
    ]
    md_path = output_dir / "hf_parity.md"
    md_path.write_text("\n".join(lines))

    print("\n".join(lines))
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")
    return 0 if report["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
