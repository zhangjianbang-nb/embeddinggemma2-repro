"""Shared test helpers: a deterministic character tokenizer and tiny models."""

from __future__ import annotations

import os
import re
from pathlib import Path

import torch

from embeddinggemma2.config import EmbeddingGemma2Config
from embeddinggemma2.modeling.model import EmbeddingGemma2Model

MODEL_DIR = Path(os.environ.get("EG2_MODEL_DIR", "/Users/whu/workspace/models/embeddinggemma-2"))


class DummyTokenizer:
    """Character-level tokenizer that understands the media placeholder strings."""

    pad_token_id = 0

    def __init__(self, config: EmbeddingGemma2Config):
        self.specials = {
            "<|image|>": config.image_token_id,
            "<|audio|>": config.audio_token_id,
            "<|video|>": config.video_token_id,
        }
        self.pattern = re.compile(
            "(" + "|".join(re.escape(key) for key in self.specials) + ")"
        )

    def _ids(self, text: str):
        row = []
        for part in self.pattern.split(text):
            if not part:
                continue
            if part in self.specials:
                row.append(self.specials[part])
            else:
                row.extend(1 + (ord(char) % 200) for char in part)
        return row

    def __call__(
        self,
        texts,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors=None,
        add_special_tokens=True,
        pad_to_multiple_of=None,
        **kwargs,
    ):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for text in texts:
            row = self._ids(text)
            if truncation:
                row = row[: max(1, max_length - 2)]
            if add_special_tokens:
                row = [2] + row + [1]
            rows.append(row)
        if not padding:
            return {"input_ids": rows[0] if len(rows) == 1 else rows}
        width = max(len(row) for row in rows)
        ids = torch.zeros(len(rows), width, dtype=torch.long)
        mask = torch.zeros(len(rows), width, dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = torch.tensor(row)
            mask[i, : len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def tiny_model() -> tuple[EmbeddingGemma2Model, DummyTokenizer, EmbeddingGemma2Config]:
    config = EmbeddingGemma2Config.tiny()
    return EmbeddingGemma2Model(config), DummyTokenizer(config), config


def real_checkpoint_available() -> bool:
    return (MODEL_DIR / "config.json").exists() and (MODEL_DIR / "model.safetensors").exists()


__all__ = ["DummyTokenizer", "MODEL_DIR", "real_checkpoint_available", "tiny_model"]
