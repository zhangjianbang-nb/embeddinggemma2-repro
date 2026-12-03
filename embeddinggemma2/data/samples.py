"""Dataset sample types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class TextSample:
    """A query, its positive target, and optional hard negatives."""

    query: str
    positive: str
    hard_negatives: List[str] = field(default_factory=list)
    query_task: Optional[str] = None
    positive_task: Optional[str] = None
    title: Optional[str] = None


@dataclass
class ImageItem:
    """Preprocessed image: patches, 2-D positions, and valid soft-token count."""

    pixel_values: torch.Tensor  # [num_patches, 3 * patch_size^2]
    position_ids: torch.Tensor  # [num_patches, 2]
    num_soft_tokens: int


@dataclass
class AudioItem:
    """Preprocessed log-mel features and their valid-token count."""

    input_features: torch.Tensor  # [num_frames, feature_size]
    attention_mask: torch.Tensor  # [num_frames]
    num_soft_tokens: int


@dataclass
class VideoItem:
    """Sampled video frames plus optional 1-second audio chunks."""

    pixel_values: torch.Tensor  # [num_frames, num_patches, 3 * patch_size^2]
    position_ids: torch.Tensor  # [num_frames, num_patches, 2]
    num_soft_tokens_per_frame: int
    timestamps: List[int] = field(default_factory=list)
    audio_chunks: List[AudioItem] = field(default_factory=list)


@dataclass
class MultimodalSample(TextSample):
    """Text sample whose query/positive may contain media placeholders."""

    images: List[ImageItem] = field(default_factory=list)
    audio: List[AudioItem] = field(default_factory=list)
    videos: List[VideoItem] = field(default_factory=list)


__all__ = ["AudioItem", "ImageItem", "MultimodalSample", "TextSample", "VideoItem"]
