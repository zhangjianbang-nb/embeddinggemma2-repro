"""Synthetic datasets used for smoke tests and offline demos."""

from __future__ import annotations

from typing import List, Optional

import torch

from ..config import EmbeddingGemma2Config
from .samples import AudioItem, ImageItem, MultimodalSample, TextSample

TOPICS = [
    "photosynthesis",
    "black holes",
    "the French Revolution",
    "transformer architectures",
    "plate tectonics",
    "the immune system",
    "quantum entanglement",
    "the Silk Road",
    "reinforcement learning",
    "coral reefs",
    "the printing press",
    "dark matter",
    "protein folding",
    "the Industrial Revolution",
    "graph neural networks",
    "volcanic eruptions",
    "the water cycle",
    "ancient Rome",
    "CRISPR gene editing",
    "ocean currents",
    "the internet protocol suite",
    "game theory",
    "the Apollo program",
    "photosynthetic bacteria",
]


class SyntheticTextDataset:
    """Deterministic query/passage pairs with topical hard negatives."""

    def __init__(self, size: int = 256, num_hard_negatives: int = 2, seed: int = 0):
        self.size = size
        self.num_hard_negatives = num_hard_negatives
        self.seed = seed

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> TextSample:
        topic = TOPICS[index % len(TOPICS)]
        offset = 1 + (index // len(TOPICS)) % (len(TOPICS) - 1)
        negatives = [
            TOPICS[(index + offset + k) % len(TOPICS)] for k in range(self.num_hard_negatives)
        ]
        return TextSample(
            query=f"What is {topic}?",
            positive=f"{topic} is a topic studied in science and history. Reference note {index}.",
            hard_negatives=[f"{neg} is an unrelated subject. Reference note {index}-{k}." for k, neg in enumerate(negatives)],
            title=topic,
            query_task="search result",
            positive_task="search result",
        )


class SyntheticMultimodalDataset:
    """Random images/audio attached to deterministic text samples.

    Sizes are derived from the model config, so the dataset works with both the
    real config and ``EmbeddingGemma2Config.tiny()``.  Pixel tensors are random
    but structurally valid (complete patch grids and positions).
    """

    def __init__(
        self,
        config: EmbeddingGemma2Config,
        size: int = 32,
        num_hard_negatives: int = 1,
        seed: int = 0,
    ):
        self.config = config
        self.size = size
        self.num_hard_negatives = num_hard_negatives
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return self.size

    def _image(self) -> ImageItem:
        vcfg = self.config.vision_config
        budget = min(self.config.vision_soft_tokens_per_image, vcfg.default_output_length)
        k = vcfg.pooling_kernel_size
        total_patches = budget * k * k
        if k == 1:
            side = int(total_patches**0.5)
            height = width = side
        else:
            # 30 x 84 is the canonical 280-token grid for a 3x3 pooler.
            height = 30
            width = total_patches // height
        if height * width != total_patches:
            raise ValueError(
                f"cannot build a valid patch grid for budget {budget} and pooling {k}"
            )
        ys = torch.arange(height).repeat_interleave(width)
        xs = torch.arange(width).repeat(height)
        positions = torch.stack([xs, ys], dim=-1)
        patches = torch.rand(
            total_patches, 3 * vcfg.patch_size**2, generator=self.generator
        )
        return ImageItem(
            pixel_values=patches,
            position_ids=positions,
            num_soft_tokens=budget,
        )

    def _audio(self) -> AudioItem:
        acfg = self.config.audio_config
        frames = 8  # multiple of 4 for 2x2 subsampling
        features = torch.rand(frames, acfg.feature_size, generator=self.generator)
        mask = torch.ones(frames, dtype=torch.bool)
        return AudioItem(
            input_features=features,
            attention_mask=mask,
            num_soft_tokens=frames // 4,
        )

    def __getitem__(self, index: int) -> MultimodalSample:
        topic = TOPICS[index % len(TOPICS)]
        negatives = [
            TOPICS[(index + 1 + k) % len(TOPICS)] for k in range(self.num_hard_negatives)
        ]
        # Each side that contains placeholders consumes its own media items, in
        # query-then-positive order (see MultimodalCollator).
        images = [self._image(), self._image()]
        audio = [self._audio(), self._audio()]
        return MultimodalSample(
            query=f"Describe this: <|image|> and this sound: <|audio|>. Topic {topic}.",
            positive=f"{topic} is illustrated by the image <|image|> and the audio <|audio|>.",
            hard_negatives=[f"{neg} is an unrelated text passage." for neg in negatives],
            title=topic,
            images=images,
            audio=audio,
        )


__all__ = ["SyntheticMultimodalDataset", "SyntheticTextDataset", "TOPICS"]
