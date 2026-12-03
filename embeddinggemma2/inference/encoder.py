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
    """Wraps a trained checkpoint and exposes modality-specific encode methods.

    Text batches are optionally length-sorted to reduce padding; media batches
    are true batches (one sample per item) rather than one long interleaved
    sequence, which improves throughput and keeps attention matrices small.
    """

    def __init__(
        self,
        model: EmbeddingGemma2Model,
        tokenizer,
        config: Optional[EmbeddingGemma2Config] = None,
        device: Optional[str] = None,
        max_length: int = 8192,
        vision_chunk_size: Optional[int] = None,
        audio_chunk_size: Optional[int] = None,
        fuse_inference: bool = False,
        attn_implementation: Optional[str] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or model.config
        self.device = torch.device(
            device
            or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        )
        self.model.to(self.device).eval()
        if attn_implementation:
            self.model.set_attn_implementation(attn_implementation)
        if fuse_inference:
            self.model.enable_inference_fusion(True)
        self.max_length = max_length
        self.vision_chunk_size = vision_chunk_size
        self.audio_chunk_size = audio_chunk_size
        self.collator = MultimodalCollator(
            tokenizer, self.config, max_length=max_length
        )

    @property
    def embedding_dim(self) -> int:
        return int(self.config.text_config.embedding_dim)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: Union[str, Path],
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        max_length: int = 8192,
        strict: bool = True,
        **kwargs,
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
        return cls(
            model,
            tokenizer,
            config,
            device=device,
            max_length=max_length,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Text
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Sequence[str],
        task: Optional[str] = None,
        as_query: bool = True,
        title: Optional[str] = None,
        truncate_dim: Optional[int] = None,
        batch_size: int = 32,
        normalize: bool = True,
        sort_by_length: bool = True,
    ) -> torch.Tensor:
        if task:
            texts = [
                format_query(text, task)
                if as_query
                else format_target(text, task, title)
                for text in texts
            ]
        if not texts:
            return torch.empty(0, truncate_dim or self.embedding_dim)

        order = list(range(len(texts)))
        if sort_by_length and batch_size > 1:
            lengths = [
                len(ids)
                for ids in self.tokenizer(
                    list(texts), add_special_tokens=True, truncation=False
                )["input_ids"]
            ]
            order.sort(key=lambda i: lengths[i])

        outputs: List[Optional[torch.Tensor]] = [None] * len(texts)
        step = batch_size if batch_size > 0 else len(texts)
        for start in range(0, len(order), step):
            chunk = order[start : start + step]
            batch = self.tokenizer(
                [texts[i] for i in chunk],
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
                return_last_hidden_state=False,
                vision_chunk_size=self.vision_chunk_size,
                audio_chunk_size=self.audio_chunk_size,
            )["embeddings"]
            for local, original in enumerate(chunk):
                outputs[original] = embeddings[local].cpu()
        return torch.stack(outputs)  # type: ignore[arg-type]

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
        outputs: List[torch.Tensor] = []
        step = max(1, batch_size)
        for start in range(0, len(items), step):
            chunk = list(items[start : start + step])
            samples = []
            for item in chunk:
                if as_query:
                    sample = MultimodalSample(query=placeholder, positive="")
                else:
                    sample = MultimodalSample(query="", positive=placeholder)
                if kind == "image":
                    sample.images = [item]
                elif kind == "audio":
                    sample.audio = [item]
                else:
                    sample.videos = [item]
                samples.append(sample)
            batch = self.collator(
                samples,
                query_task=task if as_query else None,
                positive_task=None if as_query else task,
            )
            prefix = "query_" if as_query else "positive_"
            outputs.append(
                self._forward_side(batch, prefix, truncate_dim, normalize).cpu()
            )
        if not outputs:
            return torch.empty(0, truncate_dim or self.embedding_dim)
        return torch.cat(outputs, dim=0)

    @torch.inference_mode()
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

    @torch.inference_mode()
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

    @torch.inference_mode()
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

    @torch.inference_mode()
    def encode_video_frames(
        self,
        frames: Sequence,
        timestamps: Optional[Sequence[int]] = None,
        task: Optional[str] = None,
        as_query: bool = True,
        soft_tokens_per_frame: Optional[int] = None,
        truncate_dim: Optional[int] = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Convenience wrapper for a single video represented by frames.

        Frames are sampled at one frame per second by default; pass explicit
        ``timestamps`` when the frames come from a non-1 fps source.
        """

        if timestamps is None:
            timestamps = list(range(len(frames)))
        video = prepare_video(
            frames,
            timestamps,
            self.config,
            soft_tokens_per_frame=soft_tokens_per_frame,
        )
        return self.encode_videos(
            [video],
            task=task,
            as_query=as_query,
            truncate_dim=truncate_dim,
            normalize=normalize,
        )

    # ------------------------------------------------------------------
    # Interleaved input
    # ------------------------------------------------------------------

    @torch.inference_mode()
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
        batch = self.collator(
            [sample],
            query_task=task if as_query else None,
            positive_task=None if as_query else task,
        )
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
            return_last_hidden_state=False,
            vision_chunk_size=self.vision_chunk_size,
            audio_chunk_size=self.audio_chunk_size,
            **kwargs,
        )["embeddings"]


__all__ = ["EmbeddingEncoder"]
