#!/usr/bin/env python
"""One realistic pipeline pass, sized for a profiler to chew on.

Loads a tier, normalizes both sides, builds the bruteforce index and runs the
queries. Deliberately the *unoptimized* path: this is the "before" picture.

    uv run py-spy record -o bench/flamegraph_before.svg -- python bench/profile_target.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

from skumatch import data
from skumatch.baseline import BruteForceIndex
from skumatch.load import load_block
from skumatch.normalize import normalize_polars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", default="medium", choices=sorted(data.TIERS))
    parser.add_argument("--n-index", type=int, default=20_000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    root = data.fetch_tier(args.tier, args.cache_dir)
    dataset = load_block(root)
    corpus = normalize_polars(dataset.table_b["title"].to_list()[: args.n_index])
    queries = normalize_polars(dataset.table_a["title"].to_list())

    index = BruteForceIndex()
    index.build(corpus)
    index.query(queries, args.k)


if __name__ == "__main__":
    main()
