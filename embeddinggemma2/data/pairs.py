"""Real paired-text datasets (JSONL) for training and retrieval evaluation.

The file format is one JSON object per line::

    {"split": "train", "anchor": "...", "positive": "..."}

``anchor``/``positive`` are accepted as aliases for ``query``/``positive`` so
the same loader reads NLI pair files and query-document files.  The
``data/allnli/pairs.jsonl`` sample shipped with the repository was converted
from ``sentence-transformers/all-nli`` (``pair`` config, dev split).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Optional, Sequence, Union

from .samples import TextSample


def load_pairs(path: Union[str, Path], split: Optional[str] = None) -> List[dict]:
    """Read a JSONL pair file, optionally filtering by ``split``."""

    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if split is not None and record.get("split", "train") != split:
                continue
            query = record.get("query") or record.get("anchor") or ""
            positive = record.get("positive") or ""
            if not query or not positive:
                continue
            records.append(
                {
                    "query": query,
                    "positive": positive,
                    "title": record.get("title"),
                    "hard_negatives": list(record.get("hard_negatives") or []),
                }
            )
    return records


class PairedTextDataset:
    """Map-style dataset of query/positive pairs.

    ``num_hard_negatives`` optionally samples *random* other positives as hard
    negatives.  They are weak negatives compared with mined ones, but they make
    the NCE denominator larger and exercise the hard-negative code path.
    """

    def __init__(
        self,
        path: Union[str, Path],
        split: Optional[str] = None,
        max_pairs: Optional[int] = None,
        num_hard_negatives: int = 0,
        seed: int = 0,
    ):
        self.records = load_pairs(path, split=split)
        if max_pairs is not None:
            self.records = self.records[:max_pairs]
        if not self.records:
            raise ValueError(f"no pairs found in {path!r} (split={split!r})")
        self.num_hard_negatives = max(0, num_hard_negatives)
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> TextSample:
        record = self.records[index]
        negatives: Sequence[str] = record["hard_negatives"]
        if self.num_hard_negatives > len(negatives):
            rng = random.Random(self.seed * 1_000_003 + index)
            pool = [
                other["positive"]
                for j, other in enumerate(self.records)
                if j != index and other["positive"] != record["positive"]
            ]
            if pool:
                draw = min(self.num_hard_negatives - len(negatives), len(pool))
                negatives = list(negatives) + rng.sample(pool, draw)
        return TextSample(
            query=record["query"],
            positive=record["positive"],
            hard_negatives=list(negatives),
            title=record["title"],
        )


__all__ = ["PairedTextDataset", "load_pairs"]
