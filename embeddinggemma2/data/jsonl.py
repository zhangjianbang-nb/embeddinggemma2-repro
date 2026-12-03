"""JSONL dataset loader.

Each line is an object with at least ``query`` and ``positive``.  Optional
fields: ``hard_negatives`` (list of strings), ``title``, ``query_task``,
``positive_task``, ``images`` / ``audio`` / ``videos`` (lists of file paths).

Media paths are kept as strings; pass a ``media_loader`` callable to turn them
into :class:`~embeddinggemma2.data.samples.ImageItem` / ``AudioItem`` /
``VideoItem`` objects.  Without a loader the sample is text-only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Union

from .samples import MultimodalSample, TextSample


class JsonlDataset:
    def __init__(
        self,
        path: Union[str, Path],
        media_loader: Optional[Callable] = None,
        max_samples: Optional[int] = None,
    ):
        self.path = Path(path)
        self.media_loader = media_loader
        self.max_samples = max_samples
        self._rows: List[dict] = []
        with self.path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                self._rows.append(json.loads(line))
                if max_samples is not None and len(self._rows) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self) -> Iterator[Union[TextSample, MultimodalSample]]:
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index: int) -> Union[TextSample, MultimodalSample]:
        row = self._rows[index]
        common = dict(
            query=row["query"],
            positive=row["positive"],
            hard_negatives=list(row.get("hard_negatives") or []),
            query_task=row.get("query_task"),
            positive_task=row.get("positive_task"),
            title=row.get("title"),
        )
        if self.media_loader is None:
            return TextSample(**common)
        images, audio, videos = self.media_loader(row)
        return MultimodalSample(**common, images=images, audio=audio, videos=videos)


__all__ = ["JsonlDataset"]
