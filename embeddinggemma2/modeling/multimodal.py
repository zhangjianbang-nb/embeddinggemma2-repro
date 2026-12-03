"""Multimodal adapters, placeholder expansion and interleaved sequence assembly.

The text stream uses one shared 8,192-token context.  Media are inserted as
soft tokens at explicit placeholder positions:

* ``<|image|>`` expands to ``<|image> [IMG] * N_vis <image|>``
* ``<|audio|>`` expands to ``<|audio> [AUD] * N_aud <audio|>``
* ``<|video|>`` expands to one image block per sampled frame; with timestamps
  each block is prefixed by ``MM:SS`` text.  Video soundtracks can be
  interleaved as 1-second audio chunks after each frame (Section 2.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AudioConfig, EmbeddingGemma2Config, TextConfig, VisionConfig
from .norm import RMSNorm


class MultimodalEmbedder(nn.Module):
    """RMSNorm (no scale) followed by a linear projection into text space."""

    def __init__(self, input_dim: int, text_config: TextConfig):
        super().__init__()
        self.embedding_pre_projection_norm = RMSNorm(input_dim, eps=text_config.rms_norm_eps, with_scale=False)
        self.embedding_projection = nn.Linear(input_dim, text_config.hidden_size, bias=False)

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        return self.embedding_projection(self.embedding_pre_projection_norm(inputs_embeds))


@dataclass
class ExpandedInput:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    image_mask: torch.Tensor
    audio_mask: torch.Tensor
    video_mask: torch.Tensor


def expand_placeholders(
    input_ids: torch.Tensor,
    config: EmbeddingGemma2Config,
    image_token_counts: Sequence[int] = (),
    audio_token_counts: Sequence[int] = (),
    video_token_counts: Sequence[int] = (),
    pad_token_id: Optional[int] = None,
    expand_video: bool = True,
) -> ExpandedInput:
    """Expand one sample's placeholders into repeated soft-token slots.

    ``input_ids`` is a 1-D tensor produced by the tokenizer; it must contain
    one ``image_token_id`` per image, one ``audio_token_id`` per audio clip
    and one ``video_token_id`` per video.  Counts give the number of soft
    tokens for each media item, in order.

    Set ``expand_video=False`` when the caller has already built per-frame
    blocks with :func:`build_video_token_ids`; existing ``video_token_id``
    tokens are then kept as soft-token slots without adding delimiters.
    """

    ids = input_ids.tolist()
    image_idx = audio_idx = video_idx = 0
    out: List[int] = []
    image_mask: List[bool] = []
    audio_mask: List[bool] = []
    video_mask: List[bool] = []

    for token in ids:
        if token == config.image_token_id:
            n = int(image_token_counts[image_idx])
            image_idx += 1
            out.append(config.boi_token_id)
            image_mask.append(False)
            audio_mask.append(False)
            video_mask.append(False)
            for _ in range(n):
                out.append(config.image_token_id)
                image_mask.append(True)
                audio_mask.append(False)
                video_mask.append(False)
            out.append(config.eoi_token_id)
            image_mask.append(False)
            audio_mask.append(False)
            video_mask.append(False)
        elif token == config.audio_token_id:
            n = int(audio_token_counts[audio_idx])
            audio_idx += 1
            out.append(config.boa_token_id)
            image_mask.append(False)
            audio_mask.append(False)
            video_mask.append(False)
            for _ in range(n):
                out.append(config.audio_token_id)
                image_mask.append(False)
                audio_mask.append(True)
                video_mask.append(False)
            out.append(config.eoa_token_id)
            image_mask.append(False)
            audio_mask.append(False)
            video_mask.append(False)
        elif token == config.video_token_id:
            if not expand_video:
                out.append(token)
                image_mask.append(False)
                audio_mask.append(False)
                video_mask.append(True)
                continue
            n = int(video_token_counts[video_idx])
            video_idx += 1
            # A video placeholder already represents one frame; the processor
            # expands repeated frame blocks before tokenization.
            out.append(config.boi_token_id)
            image_mask.append(False)
            audio_mask.append(False)
            video_mask.append(False)
            for _ in range(n):
                out.append(config.video_token_id)
                image_mask.append(False)
                audio_mask.append(False)
                video_mask.append(True)
            out.append(config.eoi_token_id)
            image_mask.append(False)
            audio_mask.append(False)
            video_mask.append(False)
        else:
            out.append(token)
            image_mask.append(False)
            audio_mask.append(False)
            video_mask.append(False)

    if image_idx != len(image_token_counts):
        raise ValueError(f"expected {len(image_token_counts)} image placeholders, found {image_idx}")
    if audio_idx != len(audio_token_counts):
        raise ValueError(f"expected {len(audio_token_counts)} audio placeholders, found {audio_idx}")
    if video_idx != len(video_token_counts):
        raise ValueError(f"expected {len(video_token_counts)} video placeholders, found {video_idx}")

    return ExpandedInput(
        input_ids=torch.tensor(out, dtype=torch.long),
        attention_mask=torch.ones(len(out), dtype=torch.long),
        image_mask=torch.tensor(image_mask, dtype=torch.bool),
        audio_mask=torch.tensor(audio_mask, dtype=torch.bool),
        video_mask=torch.tensor(video_mask, dtype=torch.bool),
    )


def format_timestamp(seconds: float) -> str:
    """``MM:SS`` timestamp formatting used by the video processor."""

    sec = round(seconds)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def sample_video_timestamps(
    duration: float,
    fps: int | float = 1,
    max_frames: int = 32,
    overflow_strategy: str = "uniform",
) -> List[int]:
    """Return the integer-second timestamps of sampled frames.

    The default is one frame per second; if the clip exceeds ``max_frames``
    the frames are either uniformly resampled (default) or truncated.
    """

    n = max(1, int(duration * fps))
    indices = list(range(n))
    if len(indices) > max_frames:
        if overflow_strategy == "truncate":
            indices = indices[:max_frames]
        elif overflow_strategy == "uniform":
            step = len(indices) / max_frames
            indices = [indices[min(len(indices) - 1, int(i * step))] for i in range(max_frames)]
        else:
            raise ValueError("overflow_strategy must be 'uniform' or 'truncate'")
    return [round(i / fps) for i in indices]


def audio_tokens_per_second(config: AudioConfig) -> int:
    """Number of audio soft tokens produced per second (25 for the defaults)."""

    frames_per_second = config.sampling_rate / config.hop_length
    return int(frames_per_second / 4)


def build_video_token_ids(
    timestamps: Sequence[int],
    num_soft_tokens_per_frame: int,
    config: EmbeddingGemma2Config,
    add_timestamps: bool = False,
    audio_token_counts: Optional[Sequence[int]] = None,
) -> List[int]:
    """Token-id expansion for a single video placeholder.

    Timestamps are emitted as ordinary text tokens by the caller's tokenizer;
    this helper only emits the media structure.  When ``add_timestamps`` is
    true, the caller should prepend the formatted timestamp text itself.
    """

    ids: List[int] = []
    for i, _sec in enumerate(timestamps):
        ids.append(config.boi_token_id)
        ids.extend([config.video_token_id] * num_soft_tokens_per_frame)
        ids.append(config.eoi_token_id)
        if audio_token_counts is not None and i < len(audio_token_counts):
            n = audio_token_counts[i]
            if n > 0:
                ids.append(config.boa_token_id)
                ids.extend([config.audio_token_id] * n)
                ids.append(config.eoa_token_id)
    return ids
