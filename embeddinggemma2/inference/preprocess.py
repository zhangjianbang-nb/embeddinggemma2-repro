"""Media preprocessing for inference.

Pure PIL/torch implementations; no model-specific processor is required.  The
image path reproduces the paper's patch grid + 2-D position ids, the audio path
uses the same log-mel frontend as the audio tower, and video frames are sampled
at one frame per second with optional 1-second audio chunks.
"""

from __future__ import annotations

import math
import wave
from io import BytesIO
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from ..config import AudioConfig, EmbeddingGemma2Config, VisionConfig
from ..data.samples import AudioItem, ImageItem, VideoItem
from ..modeling.audio import log_mel_spectrogram
from ..modeling.multimodal import sample_video_timestamps
from ..modeling.vision import patch_position_ids, patchify_image


def _divisors(n: int) -> List[int]:
    small, large = [], []
    for d in range(1, int(math.isqrt(n)) + 1):
        if n % d == 0:
            small.append(d)
            large.append(n // d)
    return small + large[::-1]


def image_grid(
    config: VisionConfig, soft_tokens: Optional[int] = None, aspect: float = 1.0
) -> Tuple[int, int]:
    """Choose ``(height, width)`` in patches for a target soft-token budget.

    Both dimensions are multiples of the pooling kernel so the spatial pooler
    produces exactly ``soft_tokens`` outputs.  Among valid factorisations the
    grid whose aspect ratio is closest to ``aspect`` wins.
    """

    budget = soft_tokens or config.default_output_length
    total = budget * config.pooling_kernel_size**2
    k = config.pooling_kernel_size
    candidates = [
        (h, total // h)
        for h in _divisors(total)
        if h % k == 0 and (total // h) % k == 0
    ]
    if not candidates:
        raise ValueError(f"no valid patch grid for budget {budget} and kernel {k}")
    return min(candidates, key=lambda hw: abs((hw[1] / hw[0]) - aspect))


def load_image(source: Union[str, Path, Image.Image, bytes]) -> Image.Image:
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, bytes):
        return Image.open(BytesIO(source)).convert("RGB")
    return Image.open(source).convert("RGB")


def prepare_image(
    image: Union[str, Path, Image.Image, bytes],
    config: VisionConfig,
    soft_tokens: Optional[int] = None,
) -> ImageItem:
    """Resize to the patch grid, patchify and build 2-D position ids."""

    image = load_image(image)
    aspect = image.width / max(1, image.height)
    height, width = image_grid(config, soft_tokens, aspect)
    patch = config.patch_size
    resized = image.resize((width * patch, height * patch), Image.BICUBIC)
    tensor = torch.from_numpy(np.asarray(resized, dtype="float32") / 255.0).permute(2, 0, 1)
    patches = patchify_image(tensor, patch)
    positions = patch_position_ids(height, width)
    return ImageItem(
        pixel_values=patches,
        position_ids=positions,
        num_soft_tokens=soft_tokens or config.default_output_length,
    )


def _resample(waveform: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    if source_rate == target_rate:
        return waveform
    new_length = max(1, round(waveform.numel() * target_rate / source_rate))
    resampled = F.interpolate(
        waveform.view(1, 1, -1), size=new_length, mode="linear", align_corners=False
    )
    return resampled.view(-1)


def prepare_audio(
    waveform: Union[torch.Tensor, Sequence[float]],
    sampling_rate: int,
    config: AudioConfig,
) -> AudioItem:
    """Log-mel features trimmed to a multiple of 4 frames (25 tokens/second)."""

    if not torch.is_tensor(waveform):
        waveform = torch.tensor(list(waveform), dtype=torch.float32)
    waveform = waveform.float().reshape(-1)
    waveform = _resample(waveform, sampling_rate, config.sampling_rate)
    features = log_mel_spectrogram(waveform, config)
    frames = features.shape[0] - features.shape[0] % 4
    if frames == 0:
        raise ValueError("audio clip is too short for the mel frontend")
    features = features[:frames]
    mask = torch.ones(frames, dtype=torch.bool)
    return AudioItem(
        input_features=features,
        attention_mask=mask,
        num_soft_tokens=frames // 4,
    )


def read_wav(source: Union[str, Path, bytes]) -> Tuple[torch.Tensor, int]:
    """Read PCM WAV bytes/path into mono float32 samples."""

    if isinstance(source, bytes):
        handle = BytesIO(source)
    else:
        handle = open(source, "rb")
    with wave.open(handle, "rb") as reader:
        channels = reader.getnchannels()
        width = reader.getsampwidth()
        rate = reader.getframerate()
        raw = reader.readframes(reader.getnframes())
    if width != 2:
        raise ValueError("only 16-bit PCM WAV is supported")
    samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float() / 32768.0
    if channels > 1:
        samples = samples.view(-1, channels).mean(dim=1)
    return samples, rate


def prepare_video(
    frames: Sequence[Union[str, Path, Image.Image, bytes]],
    timestamps: Sequence[int],
    config: EmbeddingGemma2Config,
    soft_tokens_per_frame: Optional[int] = None,
    audio_chunks: Optional[Sequence[AudioItem]] = None,
) -> VideoItem:
    if len(frames) != len(timestamps):
        raise ValueError("frames and timestamps must have the same length")
    items = [
        prepare_image(frame, config.vision_config, soft_tokens_per_frame) for frame in frames
    ]
    pixel_values = torch.stack([item.pixel_values for item in items])
    position_ids = torch.stack([item.position_ids for item in items])
    return VideoItem(
        pixel_values=pixel_values,
        position_ids=position_ids,
        num_soft_tokens_per_frame=items[0].num_soft_tokens,
        timestamps=list(timestamps),
        audio_chunks=list(audio_chunks or []),
    )


def sample_video(
    frames: Sequence[Union[str, Path, Image.Image, bytes]],
    duration: float,
    config: EmbeddingGemma2Config,
    fps: int = 1,
    max_frames: int = 32,
    soft_tokens_per_frame: Optional[int] = None,
    audio_chunks: Optional[Sequence[AudioItem]] = None,
) -> VideoItem:
    """Pick frames at ``fps`` and pair them with integer-second timestamps."""

    timestamps = sample_video_timestamps(duration, fps=fps, max_frames=max_frames)
    indices = [min(len(frames) - 1, int(round(ts * fps))) for ts in timestamps]
    selected = [frames[i] for i in indices]
    return prepare_video(
        selected,
        timestamps,
        config,
        soft_tokens_per_frame=soft_tokens_per_frame,
        audio_chunks=audio_chunks,
    )


__all__ = [
    "image_grid",
    "load_image",
    "prepare_audio",
    "prepare_image",
    "prepare_video",
    "read_wav",
    "sample_video",
]
