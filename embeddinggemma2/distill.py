"""Distillation utilities (paper Section 2.3, Equation 6).

The student is trained to match a larger teacher's embeddings.  The paper uses
Gemini Embedding 2 and truncates the teacher embeddings to the student's MRL
sub-dimensions; no projection layer is needed because the teacher supports
lower output dimensions.

This module defines a small teacher protocol plus three implementations:

* :class:`HFTextTeacher` -- a local Hugging Face embedding model (for example
  the public EmbeddingGemma 2 checkpoint, or any larger encoder).
* :class:`OpenAICompatibleTeacher` -- any ``/v1/embeddings`` HTTP endpoint
  (Gemini API, vLLM, TEI, ...), text-only.
* :class:`MockTeacher` -- deterministic random embeddings for tests and
  offline pipeline demos.

Teachers return **normalised** embeddings; :func:`teacher_targets` truncates
them to the requested MRL dimensions.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn.functional as F


class Teacher:
    """Protocol for a distillation teacher."""

    embedding_dim: int = 768

    def embed_texts(self, texts: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        raise NotImplementedError

    def embed_images(self, images, dim: Optional[int] = None) -> torch.Tensor:
        raise NotImplementedError("this teacher does not support images")

    def embed_audio(self, waveforms, dim: Optional[int] = None) -> torch.Tensor:
        raise NotImplementedError("this teacher does not support audio")

    def embed_videos(self, videos, dim: Optional[int] = None) -> torch.Tensor:
        raise NotImplementedError("this teacher does not support video")

    def _finish(self, embeddings: torch.Tensor, dim: Optional[int]) -> torch.Tensor:
        if dim is not None:
            if dim > embeddings.shape[-1]:
                raise ValueError(f"teacher dim {embeddings.shape[-1]} < requested {dim}")
            embeddings = embeddings[..., :dim]
        return F.normalize(embeddings.float(), p=2, dim=-1)


class HFTextTeacher(Teacher):
    """A local Hugging Face text embedding model.

    Works with the public ``google/embeddinggemma-2`` checkpoint and with any
    encoder that exposes ``last_hidden_state``.  Mean pooling follows the
    sentence-transformers configuration of the checkpoint.
    """

    def __init__(
        self,
        model_name_or_path: str,
        device: Optional[str] = None,
        dtype: torch.dtype = torch.float32,
        max_length: int = 512,
        trust_remote_code: bool = False,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, trust_remote_code=trust_remote_code
        )
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            dtype=dtype,
            trust_remote_code=trust_remote_code,
        )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()
        self.max_length = max_length
        self.embedding_dim = getattr(self.model.config, "embedding_dim", None) or getattr(
            self.model.config, "hidden_size", 768
        )

    @torch.no_grad()
    def embed_texts(self, texts: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        batch = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        if hasattr(batch, "to"):
            batch = batch.to(self.device)
        else:
            batch = {key: value.to(self.device) for key, value in batch.items()}
        output = self.model(**batch, return_dict=True)
        hidden = output.last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return self._finish(pooled.cpu(), dim)


class OpenAICompatibleTeacher(Teacher):
    """Text embeddings from an OpenAI-compatible ``/v1/embeddings`` endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        embedding_dim: int = 768,
        timeout: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.embedding_dim = embedding_dim
        self.timeout = timeout

    def embed_texts(self, texts: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        payload = json.dumps({"model": self.model, "input": list(texts)}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/embeddings", data=payload, headers=headers
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode())
        rows = sorted(body["data"], key=lambda row: row["index"])
        embeddings = torch.tensor([row["embedding"] for row in rows], dtype=torch.float32)
        return self._finish(embeddings, dim)


class MockTeacher(Teacher):
    """Deterministic pseudo-embeddings derived from a hash of the input.

    Useful for unit tests and for exercising the training loop without a real
    teacher.  Embeddings are stable across calls for the same input.
    """

    def __init__(self, embedding_dim: int = 768, seed: int = 0):
        self.embedding_dim = embedding_dim
        self.seed = seed

    def _embed(self, keys: Sequence[str]) -> torch.Tensor:
        rows = []
        for key in keys:
            digest = hashlib.sha256(f"{self.seed}:{key}".encode()).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
            rows.append(torch.randn(self.embedding_dim, generator=generator))
        return torch.stack(rows)

    def embed_texts(self, texts: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        return self._finish(self._embed(list(texts)), dim)

    def embed_images(self, images: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        return self.embed_texts([f"image:{key}" for key in images], dim)

    def embed_audio(self, waveforms: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        return self.embed_texts([f"audio:{key}" for key in waveforms], dim)

    def embed_videos(self, videos: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        return self.embed_texts([f"video:{key}" for key in videos], dim)


class LocalModelTeacher(Teacher):
    """Use another instance of this repository's model as the teacher.

    This is the setup for the QAT tail-patch stage: a frozen float checkpoint
    supervises the quantisation-aware student.  Text-only.
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.embedding_dim = getattr(model.config.text_config, "embedding_dim", None) or model.config.text_config.hidden_size
        self.max_length = max_length
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def embed_texts(self, texts: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        batch = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        if hasattr(batch, "to"):
            batch = batch.to(self.device)
        else:
            batch = {key: value.to(self.device) for key, value in batch.items()}
        output = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            normalize=False,
        )
        return self._finish(output["embeddings"].cpu(), dim)


class CachedTeacher(Teacher):
    """Memoise a teacher's embeddings by content hash and dimension."""

    def __init__(self, teacher: Teacher):
        self.teacher = teacher
        self.embedding_dim = teacher.embedding_dim
        self._cache: Dict[str, torch.Tensor] = {}

    def _key(self, modality: str, values: Sequence[str], dim: Optional[int]) -> str:
        payload = json.dumps([modality, list(values), dim])
        return hashlib.sha256(payload.encode()).hexdigest()

    def embed_texts(self, texts: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        key = self._key("text", texts, dim)
        if key not in self._cache:
            self._cache[key] = self.teacher.embed_texts(texts, dim)
        return self._cache[key]

    def embed_images(self, images: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        key = self._key("image", images, dim)
        if key not in self._cache:
            self._cache[key] = self.teacher.embed_images(images, dim)
        return self._cache[key]

    def embed_audio(self, waveforms: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        key = self._key("audio", waveforms, dim)
        if key not in self._cache:
            self._cache[key] = self.teacher.embed_audio(waveforms, dim)
        return self._cache[key]

    def embed_videos(self, videos: Sequence[str], dim: Optional[int] = None) -> torch.Tensor:
        key = self._key("video", videos, dim)
        if key not in self._cache:
            self._cache[key] = self.teacher.embed_videos(videos, dim)
        return self._cache[key]


def teacher_targets(
    teacher: Teacher,
    queries: Sequence[str],
    positives: Sequence[str],
    hard_negatives: Optional[Sequence[Sequence[str]]] = None,
    dim: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Embed a batch's queries, positives and hard negatives with the teacher."""

    targets = {
        "query": teacher.embed_texts(queries, dim),
        "positive": teacher.embed_texts(positives, dim),
    }
    if hard_negatives is not None:
        counts = [len(group) for group in hard_negatives]
        flat = [item for group in hard_negatives for item in group]
        if flat:
            embeddings = teacher.embed_texts(flat, dim)
            max_n = max(counts)
            padded = embeddings.new_zeros((len(hard_negatives), max_n, embeddings.shape[-1]))
            cursor = 0
            for i, count in enumerate(counts):
                padded[i, :count] = embeddings[cursor : cursor + count]
                cursor += count
            targets["hard_negatives"] = padded
    return targets


__all__ = [
    "CachedTeacher",
    "HFTextTeacher",
    "LocalModelTeacher",
    "MockTeacher",
    "OpenAICompatibleTeacher",
    "Teacher",
    "teacher_targets",
]
