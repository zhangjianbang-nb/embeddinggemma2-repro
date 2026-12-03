"""High-level encoder API for text, images, audio, video and interleaved input."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch

from ..config import EmbeddingGemma2Config
from ..data.collator import MultimodalCollator
from ..data.samples import AudioItem, ImageItem, MultimodalSample, VideoItem
from ..modeling.model import EmbeddingGemma2Model
from ..prompts import format_query, format_target
from .preprocess import prepare_audio, prepare_image, prepare_video, read_wav


class EmbeddingEncoder:
    """Wraps a trained checkpoint and exposes modality-specific encode methods."""

    def __init__(
        self,
        model: EmbeddingGemma2Model,
        tokenizer,
        config: Optional[EmbeddingGemma2Config] = None,
        device: Optional[str] = None,
        max_length: int = 8192,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or model.config
        self.device = torch.device(
            device
            or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        )
        self.model.to(self.device).eval()
        self.max_length = max_length
        self.collator = MultimodalCollator(
            tokenizer, self.config, max_length=max_length
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Union[str, Path],
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        max_length: int = 8192,
        strict: bool = True,
    ) -> "EmbeddingEncoder":
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        config = EmbeddingGemma2Config.from_json(model_dir / "config.json")
        model = EmbeddingGemma2Model(config)
        model.load_checkpoint(
            str(model_dir / "model.safetensors"),
            strict=strict,
            dtype=dtype,
            device="cpu",
        )
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        return cls(model, tokenizer, config, device=device, max_length=max_length)

    # ------------------------------------------------------------------
    # Text
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_texts(
        self,
        texts: Sequence[str],
        task: Optional[str] = None,
        as_query: bool = True,
        title: Optional[str] = None,
        truncate_dim: Optional[int] = None,
        batch_size: int = 32,
        normalize: bool = True,
    ) -> torch.Tensor:
        if task:
            texts = [
                format_query(text, task)
                if as_query
                else format_target(text, task, title)
                for text in texts
            ]
        outputs = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                list(texts[start : start + batch_size]),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            embeddings = self.model(
                input_ids=batch["input_ids"].to(self.device),
                attention_mask=batch["attention_mask"].to(self.device),
                truncate_dim=truncate_dim,
                normalize=normalize,
            )["embeddings"]
            outputs.append(embeddings.cpu())
        return torch.cat(outputs, dim=0) if outputs else torch.empty(0, 768)

    # ------------------------------------------------------------------
    # Media-only helpers
    # ------------------------------------------------------------------

    def _encode_media(
        self,
        items: Sequence,
        kind: str,
        task: Optional[str],
        as_query: bool,
        truncate_dim: Optional[int],
        normalize: bool,
        batch_size: int,
    ) -> torch.Tensor:
        placeholder = f"<|{kind}|>"
        outputs = []
        for start in range(0, len(items), batch_size):
            chunk = list(items[start : start + batch_size])
            text = " ".join([placeholder] * len(chunk))
            sample = MultimodalSample(query=text, positive="")
            if kind == "image":
                sample.images = list(chunk)
            elif kind == "audio":
                sample.audio = list(chunk)
            else:
                sample.videos = list(chunk)
            self.collator.query_task = task if as_query else None
            self.collator.positive_task = None if as_query else task
            batch = self.collator([sample])
            prefix = "query_" if as_query else "positive_"
            outputs.append(
                self._forward_side(batch, prefix, truncate_dim, normalize).cpu()
            )
        return torch.cat(outputs, dim=0) if outputs else torch.empty(0, 768)

    @torch.no_grad()
    def encode_images(
        self,
        images: Sequence,
        task: Optional[str] = None,
        as_query: bool = True,
        soft_tokens: Optional[int] = None,
        truncate_dim: Optional[int] = None,
        batch_size: int = 8,
        normalize: bool = True,
    ) -> torch.Tensor:
        items = [prepare_image(image, self.config.vision_config, soft_tokens) for image in images]
        return self._encode_media(
            items, "image", task, as_query, truncate_dim, normalize, batch_size
        )

    @torch.no_grad()
    def encode_audio(
        self,
        audio: Sequence,
        sampling_rate: int = 16_000,
        task: Optional[str] = None,
        as_query: bool = True,
        truncate_dim: Optional[int] = None,
        batch_size: int = 4,
        normalize: bool = True,
    ) -> torch.Tensor:
        items = []
        for clip in audio:
            if isinstance(clip, (str, Path, bytes)):
                waveform, rate = read_wav(clip)
                items.append(prepare_audio(waveform, rate, self.config.audio_config))
            else:
                items.append(prepare_audio(clip, sampling_rate, self.config.audio_config))
        return self._encode_media(
            items, "audio", task, as_query, truncate_dim, normalize, batch_size
        )

    @torch.no_grad()
    def encode_videos(
        self,
        videos: Sequence[VideoItem],
        task: Optional[str] = None,
        as_query: bool = True,
        truncate_dim: Optional[int] = None,
        batch_size: int = 2,
        normalize: bool = True,
    ) -> torch.Tensor:
        return self._encode_media(
            videos, "video", task, as_query, truncate_dim, normalize, batch_size
        )

    # ------------------------------------------------------------------
    # Interleaved input
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_interleaved(
        self,
        text: str,
        images: Optional[Sequence[Union[str, Path, bytes]]] = None,
        audio: Optional[Sequence] = None,
        videos: Optional[Sequence[VideoItem]] = None,
        task: Optional[str] = None,
        as_query: bool = True,
        title: Optional[str] = None,
        soft_tokens: Optional[int] = None,
        truncate_dim: Optional[int] = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        sample = MultimodalSample(
            query=text if as_query else "",
            positive="" if as_query else text,
            title=title,
        )
        sample.images = [
            prepare_image(image, self.config.vision_config, soft_tokens)
            for image in (images or [])
        ]
        sample.audio = [
            prepare_audio(clip, 16_000, self.config.audio_config) for clip in (audio or [])
        ]
        sample.videos = list(videos or [])
        self.collator.query_task = task if as_query else None
        self.collator.positive_task = None if as_query else task
        batch = self.collator([sample])
        prefix = "query_" if as_query else "positive_"
        return self._forward_side(batch, prefix, truncate_dim, normalize).cpu()

    def _forward_side(
        self,
        batch: Dict[str, torch.Tensor],
        prefix: str,
        truncate_dim: Optional[int],
        normalize: bool,
    ) -> torch.Tensor:
        kwargs = {}
        for key in (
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
        ):
            value = batch.get(prefix + key)
            if value is None:
                continue
            if torch.is_tensor(value):
                value = value.to(self.device)
            kwargs[key] = value
        return self.model(
            input_ids=batch[prefix + "input_ids"].to(self.device),
            attention_mask=batch[prefix + "attention_mask"].to(self.device),
            truncate_dim=truncate_dim,
            normalize=normalize,
            **kwargs,
        )["embeddings"]


__all__ = ["EmbeddingEncoder"]
