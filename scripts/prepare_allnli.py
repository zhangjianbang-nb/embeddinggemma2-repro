"""Download and convert a small all-nli pair sample to JSONL.

The repository ships ``data/allnli/pairs.jsonl`` (512 train / 128 test pairs)
so this script is only needed to regenerate or extend the sample.  It uses
ModelScope because the HF endpoint is not reachable from this machine; the
dataset is ``sentence-transformers/all-nli`` (``pair`` config, dev split).

Parquet conversion needs ``pyarrow``.  The project venv intentionally does not
install packages, so run the conversion with an interpreter that already has
it, e.g.::

    /Users/whu/workspace/servers/web-reader/.venv-vlm/bin/python \
        scripts/prepare_allnli.py --output data/allnli/pairs.jsonl

Dataset attribution: all-nli is built from SNLI/MNLI-style entailment pairs
and is distributed by sentence-transformers for embedding evaluation.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

URL = (
    "https://www.modelscope.cn/api/v1/datasets/sentence-transformers/all-nli/repo"
    "?Revision=master&FilePath=pair/dev-00000-of-00001.parquet"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/allnli/pairs.jsonl")
    parser.add_argument("--parquet", default="data/allnli/dev.parquet")
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--test", type=int, default=128)
    args = parser.parse_args()

    parquet_path = Path(args.parquet)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    if not parquet_path.exists():
        urllib.request.urlretrieve(URL, parquet_path)
        print(f"downloaded {parquet_path} ({parquet_path.stat().st_size} bytes)")

    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    seen = set()
    pairs = []
    for row in rows:
        anchor = (row.get("anchor") or "").strip()
        positive = (row.get("positive") or "").strip()
        if not anchor or not positive or (anchor, positive) in seen:
            continue
        seen.add((anchor, positive))
        pairs.append((anchor, positive))

    needed = args.train + args.test
    if len(pairs) < needed:
        raise SystemExit(f"only {len(pairs)} unique pairs, need {needed}")
    train, test = pairs[: args.train], pairs[args.train : needed]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        for split, split_pairs in (("train", train), ("test", test)):
            for anchor, positive in split_pairs:
                handle.write(
                    json.dumps(
                        {"split": split, "anchor": anchor, "positive": positive},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(f"wrote {len(train)} train / {len(test)} test pairs to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
