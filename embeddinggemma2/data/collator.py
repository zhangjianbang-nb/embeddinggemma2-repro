"""Collators for text-only and multimodal training batches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch

from ..config import EmbeddingGemma2Config
from ..modeling.multimodal import format_timestamp
from ..prompts import format_query, format_target
from .samples import AudioItem, ImageItem, MultimodalSample, TextSample, VideoItem


def _format(text: str, task: Optional[str], target: bool, title: Optional[str]) -> str:
    if not task:
        return text
    if target:
        return format_target(text, task, title)
    return format_query(text, task)


class TextCollator:
    """Tokenize queries, positives and hard negatives with task prefixes."""

    def __init__(
        self,
        tokenizer,
        max_length: int = 512,
        query_task: Optional[str] = None,
        positive_task: Optional[str] = None,
        pad_to_multiple_of: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.query_task = query_task
        self.positive_task = positive_task
        self.pad_to_multiple_of = pad_to_multiple_of

    def _tokenize(self, texts: Sequence[str]):
        return self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

    def __call__(self, batch: Sequence[TextSample]) -> Dict[str, torch.Tensor]:
        queries = [
            _format(s.query, s.query_task or self.query_task, False, s.title) for s in batch
        ]
        positives = [
            _format(s.positive, s.positive_task or self.positive_task, True, s.title)
            for s in batch
        ]
        q = self._tokenize(queries)
        p = self._tokenize(positives)

        output = {
            "query_input_ids": q["input_ids"],
            "query_attention_mask": q["attention_mask"],
            "positive_input_ids": p["input_ids"],
            "positive_attention_mask": p["attention_mask"],
        }

        groups = [list(s.hard_negatives) for s in batch]
        counts = [len(g) for g in groups]
        if max(counts, default=0) > 0:
            flat = [text for group in groups for text in group]
            encoded = self._tokenize(flat)
            max_n = max(counts)
            length = encoded["input_ids"].shape[1]
            ids = torch.full(
                (len(batch), max_n, length),
                self.tokenizer.pad_token_id or 0,
                dtype=torch.long,
            )
            mask = torch.zeros((len(batch), max_n, length), dtype=torch.long)
            cursor = 0
            for i, group in enumerate(groups):
                if group:
                    ids[i, : len(group)] = encoded["input_ids"][cursor : cursor + len(group)]
                    mask[i, : len(group)] = encoded["attention_mask"][cursor : cursor + len(group)]
                    cursor += len(group)
            output["hard_negative_input_ids"] = ids
            output["hard_negative_attention_mask"] = mask
            output["hard_negative_counts"] = torch.tensor(counts)
        return output


# ---------------------------------------------------------------------------
# Multimodal padding helpers
# ---------------------------------------------------------------------------


def _pad_images(items: List[ImageItem], patch_dim: int) -> Dict[str, torch.Tensor]:
    if not items:
        return {}
    max_patches = max(item.pixel_values.shape[0] for item in items)
    pixels = torch.zeros((len(items), max_patches, patch_dim), dtype=torch.float32)
    positions = torch.full((len(items), max_patches, 2), -1, dtype=torch.long)
    counts = []
    for i, item in enumerate(items):
        n = item.pixel_values.shape[0]
        pixels[i, :n] = item.pixel_values.float()
        positions[i, :n] = item.position_ids
        counts.append(item.num_soft_tokens)
    return {
        "pixel_values": pixels,
        "image_position_ids": positions,
        "num_soft_tokens_per_image": counts,
    }


def _pad_videos(videos: List[VideoItem], patch_dim: int) -> Dict[str, torch.Tensor]:
    if not videos:
        return {}
    total_frames = sum(int(video.pixel_values.shape[0]) for video in videos)
    max_patches = max(int(video.pixel_values.shape[1]) for video in videos)
    pixels = torch.zeros((total_frames, max_patches, patch_dim), dtype=torch.float32)
    positions = torch.full((total_frames, max_patches, 2), -1, dtype=torch.long)
    cursor = 0
    num_frames = []
    for video in videos:
        f = int(video.pixel_values.shape[0])
        n = int(video.pixel_values.shape[1])
        pixels[cursor : cursor + f, :n] = video.pixel_values.float()
        positions[cursor : cursor + f, :n] = video.position_ids
        cursor += f
        num_frames.append(f)
    return {
        "pixel_values_videos": pixels,
        "video_position_ids": positions,
        "num_frames_per_video": num_frames,
        "num_soft_tokens_per_video_frame": [
            video.num_soft_tokens_per_frame for video in videos
        ],
    }


def _pad_audio(items: List[AudioItem], feature_size: int) -> Dict[str, torch.Tensor]:
    if not items:
        return {}
    max_frames = max(item.input_features.shape[0] for item in items)
    features = torch.zeros((len(items), max_frames, feature_size), dtype=torch.float32)
    mask = torch.zeros((len(items), max_frames), dtype=torch.bool)
    counts = []
    for i, item in enumerate(items):
        n = item.input_features.shape[0]
        features[i, :n] = item.input_features.float()
        mask[i, :n] = item.attention_mask.bool()
        counts.append(item.num_soft_tokens)
    return {
        "input_features": features,
        "input_features_mask": mask,
        "num_soft_tokens_per_audio": counts,
    }


@dataclass
class _SideMedia:
    images: List[ImageItem] = field(default_factory=list)
    audio: List[AudioItem] = field(default_factory=list)
    videos: List[VideoItem] = field(default_factory=list)


class MultimodalCollator:
    """Expand media placeholders and stack media tensors for the model.

    A sample's ``images`` / ``audio`` / ``videos`` lists are consumed in
    placeholder order across the query first and then the positive.  This lets
    a pair place the same modality on both sides (two image items) or only on
    one side (one item).  Hard negatives are text-only.

    Output keys are side-prefixed, e.g. ``query_pixel_values`` and
    ``positive_input_features``, so each side can be forwarded independently
    with :meth:`EmbeddingGemma2Model.forward`.
    """

    def __init__(
        self,
        tokenizer,
        config: EmbeddingGemma2Config,
        max_length: int = 1024,
        query_task: Optional[str] = None,
        positive_task: Optional[str] = None,
        add_timestamps: bool = True,
    ):
        self.tokenizer = tokenizer
        self.config = config
        self.max_length = max_length
        self.query_task = query_task
        self.positive_task = positive_task
        self.add_timestamps = add_timestamps
        self.patch_dim = 3 * config.vision_config.patch_size**2
        self.feature_size = config.audio_config.feature_size

    def _tokenize_one(self, text: str, add_special_tokens: bool = True) -> List[int]:
        encoded = self.tokenizer(
            [text], add_special_tokens=add_special_tokens, truncation=False, padding=False
        )
        ids = encoded["input_ids"]
        if torch.is_tensor(ids):
            ids = ids[0].tolist() if ids.ndim == 2 else ids.tolist()
        elif ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)

    def _expand_side(
        self,
        text: str,
        task: Optional[str],
        target: bool,
        title: Optional[str],
        sample: MultimodalSample,
        cursors: Dict[str, int],
    ):
        """Expand placeholders for one side and return ids plus consumed media."""

        ids = self._tokenize_one(_format(text, task, target, title))
        out: List[int] = []
        media = _SideMedia()

        for token in ids:
            if token == self.config.image_token_id:
                item = sample.images[cursors["image"]]
                cursors["image"] += 1
                media.images.append(item)
                out.append(self.config.boi_token_id)
                out.extend([self.config.image_token_id] * item.num_soft_tokens)
                out.append(self.config.eoi_token_id)
            elif token == self.config.audio_token_id:
                item = sample.audio[cursors["audio"]]
                cursors["audio"] += 1
                media.audio.append(item)
                out.append(self.config.boa_token_id)
                out.extend([self.config.audio_token_id] * item.num_soft_tokens)
                out.append(self.config.eoa_token_id)
            elif token == self.config.video_token_id:
                video = sample.videos[cursors["video"]]
                cursors["video"] += 1
                media.videos.append(video)
                if len(video.timestamps) != int(video.pixel_values.shape[0]):
                    raise ValueError(
                        "video timestamps must match the number of frames: "
                        f"{len(video.timestamps)} != {video.pixel_values.shape[0]}"
                    )
                for frame in range(len(video.timestamps)):
                    if self.add_timestamps:
                        out.extend(
                            self._tokenize_one(
                                format_timestamp(video.timestamps[frame]),
                                add_special_tokens=False,
                            )
                        )
                    out.append(self.config.boi_token_id)
                    out.extend(
                        [self.config.video_token_id] * video.num_soft_tokens_per_frame
                    )
                    out.append(self.config.eoi_token_id)
                    if frame < len(video.audio_chunks):
                        chunk = video.audio_chunks[frame]
                        media.audio.append(chunk)
                        out.append(self.config.boa_token_id)
                        out.extend([self.config.audio_token_id] * chunk.num_soft_tokens)
                        out.append(self.config.eoa_token_id)
            else:
                out.append(token)
        return out, media

    def _encode_batch_side(
        self,
        texts: List[str],
        tasks: List[Optional[str]],
        target: bool,
        samples: List[MultimodalSample],
        cursors: List[Dict[str, int]],
    ):
        sequences = []
        media = _SideMedia()
        has_media = []
        for text, task, sample, cursor in zip(texts, tasks, samples, cursors):
            ids, side = self._expand_side(text, task, target, sample.title, sample, cursor)
            sequences.append(ids)
            media.images.extend(side.images)
            media.audio.extend(side.audio)
            media.videos.extend(side.videos)
            has_media.append(bool(side.images or side.audio or side.videos))

        max_len = min(max(len(s) for s in sequences), self.max_length)
        # Truncating a media-bearing sequence would drop soft-token slots while
        # still feeding the full media tensor to the model.  Fail loudly instead
        # of letting ``masked_scatter`` report a confusing size mismatch.
        for seq, has in zip(sequences, has_media):
            if has and len(seq) > max_len:
                raise ValueError(
                    f"multimodal sequence length {len(seq)} exceeds max_length "
                    f"{max_len}; raise max_length or reduce media tokens"
                )
        ids = torch.full(
            (len(sequences), max_len), self.tokenizer.pad_token_id or 0, dtype=torch.long
        )
        mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
        for i, seq in enumerate(sequences):
            seq = seq[:max_len]
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1

        return ids, mask, media

    def __call__(
        self,
        batch: Sequence[MultimodalSample],
        query_task: Optional[str] = None,
        positive_task: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Collate a batch.

        Task overrides are passed per call rather than stored on the collator,
        so concurrent inference requests cannot race on shared mutable state.
        """

        query_task = self.query_task if query_task is None else query_task
        positive_task = self.positive_task if positive_task is None else positive_task
        cursors = [
            {"image": 0, "audio": 0, "video": 0} for _ in batch
        ]
        q_ids, q_mask, q_media = self._encode_batch_side(
            [s.query for s in batch],
            [s.query_task or query_task for s in batch],
            False,
            batch,
            cursors,
        )
        p_ids, p_mask, p_media = self._encode_batch_side(
            [s.positive for s in batch],
            [s.positive_task or positive_task for s in batch],
            True,
            batch,
            cursors,
        )

        for sample, cursor in zip(batch, cursors):
            unused = (
                len(sample.images) - cursor["image"],
                len(sample.audio) - cursor["audio"],
                len(sample.videos) - cursor["video"],
            )
            if any(unused):
                raise ValueError(
                    f"unused media items for sample: images={unused[0]}, "
                    f"audio={unused[1]}, videos={unused[2]}"
                )

        output: Dict[str, torch.Tensor] = {
            "query_input_ids": q_ids,
            "query_attention_mask": q_mask,
            "positive_input_ids": p_ids,
            "positive_attention_mask": p_mask,
        }
        for prefix, media in (("query_", q_media), ("positive_", p_media)):
            for key, value in _pad_images(media.images, self.patch_dim).items():
                output[prefix + key] = value
            for key, value in _pad_audio(media.audio, self.feature_size).items():
                output[prefix + key] = value
            for key, value in _pad_videos(media.videos, self.patch_dim).items():
                output[prefix + key] = value

        # Hard negatives are text-only passages; they never carry media.
        groups = [list(s.hard_negatives) for s in batch]
        counts = [len(g) for g in groups]
        if max(counts, default=0) > 0:
            flat = [
                _format(text, s.positive_task or positive_task, True, s.title)
                for s, group in zip(batch, groups)
                for text in group
            ]
            encoded = self.tokenizer(
                flat,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            max_n = max(counts)
            length = encoded["input_ids"].shape[1]
            ids = torch.full(
                (len(batch), max_n, length),
                self.tokenizer.pad_token_id or 0,
                dtype=torch.long,
            )
            mask = torch.zeros((len(batch), max_n, length), dtype=torch.long)
            cursor = 0
            for i, group in enumerate(groups):
                if group:
                    ids[i, : len(group)] = encoded["input_ids"][cursor : cursor + len(group)]
                    mask[i, : len(group)] = encoded["attention_mask"][cursor : cursor + len(group)]
                    cursor += len(group)
            output["hard_negative_input_ids"] = ids
            output["hard_negative_attention_mask"] = mask
            output["hard_negative_counts"] = torch.tensor(counts)
        return output


__all__ = ["MultimodalCollator", "TextCollator"]
