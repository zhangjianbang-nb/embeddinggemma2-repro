"""Retrieval metrics: Recall@k, MRR, NDCG@k and mAP."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Union

import torch
import torch.nn.functional as F

Relevant = Union[int, Sequence[int]]


def _normalise_labels(labels: Sequence[Relevant]) -> List[set]:
    return [set([label]) if isinstance(label, int) else set(label) for label in labels]


def _rank(
    query: torch.Tensor,
    corpus: torch.Tensor,
    k: int,
    batch_size: int = 256,
) -> torch.Tensor:
    """Return the top-``k`` corpus indices for each query."""

    q = F.normalize(query.float(), p=2, dim=-1)
    c = F.normalize(corpus.float(), p=2, dim=-1)
    k = min(k, c.shape[0])
    chunks = []
    for start in range(0, q.shape[0], batch_size):
        scores = q[start : start + batch_size] @ c.t()
        chunks.append(torch.topk(scores, k=k, dim=-1).indices)
    return torch.cat(chunks, dim=0)


def recall_at_k(
    query: torch.Tensor,
    corpus: torch.Tensor,
    labels: Sequence[Relevant],
    k: int,
) -> float:
    ranked = _rank(query, corpus, k)
    relevant = _normalise_labels(labels)
    hits = 0
    for row, rel in zip(ranked.tolist(), relevant):
        if rel and any(index in rel for index in row):
            hits += 1
    return hits / max(1, len(relevant))


def mrr_at_k(
    query: torch.Tensor,
    corpus: torch.Tensor,
    labels: Sequence[Relevant],
    k: int = 10,
) -> float:
    ranked = _rank(query, corpus, k)
    relevant = _normalise_labels(labels)
    total = 0.0
    for row, rel in zip(ranked.tolist(), relevant):
        for rank, index in enumerate(row, start=1):
            if index in rel:
                total += 1.0 / rank
                break
    return total / max(1, len(relevant))


def ndcg_at_k(
    query: torch.Tensor,
    corpus: torch.Tensor,
    labels: Sequence[Relevant],
    k: int = 10,
) -> float:
    ranked = _rank(query, corpus, k)
    relevant = _normalise_labels(labels)
    total = 0.0
    for row, rel in zip(ranked.tolist(), relevant):
        gains = [1.0 if index in rel else 0.0 for index in row]
        dcg = sum(gain / math.log2(position + 2) for position, gain in enumerate(gains))
        ideal = sum(
            1.0 / math.log2(position + 2) for position in range(min(len(rel), k))
        )
        total += dcg / ideal if ideal else 0.0
    return total / max(1, len(relevant))


def mean_average_precision(
    query: torch.Tensor,
    corpus: torch.Tensor,
    labels: Sequence[Relevant],
) -> float:
    ranked = _rank(query, corpus, corpus.shape[0])
    relevant = _normalise_labels(labels)
    total = 0.0
    for row, rel in zip(ranked.tolist(), relevant):
        if not rel:
            continue
        hits = 0
        precision_sum = 0.0
        for rank, index in enumerate(row, start=1):
            if index in rel:
                hits += 1
                precision_sum += hits / rank
        total += precision_sum / len(rel)
    return total / max(1, len(relevant))


def evaluate_retrieval(
    query: torch.Tensor,
    corpus: torch.Tensor,
    labels: Sequence[Relevant],
    ks: Iterable[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Convenience bundle used by the evaluation script."""

    metrics: Dict[str, float] = {}
    for k in ks:
        metrics[f"recall@{k}"] = recall_at_k(query, corpus, labels, k)
    metrics["mrr@10"] = mrr_at_k(query, corpus, labels, 10)
    metrics["ndcg@10"] = ndcg_at_k(query, corpus, labels, 10)
    metrics["map"] = mean_average_precision(query, corpus, labels)
    return metrics


def retrieve(
    query: torch.Tensor, corpus: torch.Tensor, k: int = 10
) -> Dict[str, torch.Tensor]:
    """Return top-k indices and cosine scores."""

    q = F.normalize(query.float(), p=2, dim=-1)
    c = F.normalize(corpus.float(), p=2, dim=-1)
    scores = q @ c.t()
    values, indices = torch.topk(scores, k=min(k, c.shape[0]), dim=-1)
    return {"indices": indices, "scores": values}


__all__ = [
    "evaluate_retrieval",
    "mean_average_precision",
    "mrr_at_k",
    "ndcg_at_k",
    "recall_at_k",
    "retrieve",
]
