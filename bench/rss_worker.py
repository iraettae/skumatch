#!/usr/bin/env python
"""Run one bruteforce baseline measurement in a FRESH process, report time + RSS.

Peak RSS must be read in a separate process: an allocator does not return its arena
to the OS, so a second measurement in the same process always looks worse than the
first purely for being second. A fresh process per point removes that bias. Prints
one JSON line to stdout.

    uv run python bench/rss_worker.py --n-index 40000
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

from skumatch import data
from skumatch.baseline import BruteForceIndex
from skumatch.load import load_block
from skumatch.measure import normalize_maxrss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", default="medium", choices=sorted(data.TIERS))
    parser.add_argument("--n-index", type=int, required=True, help="corpus (tableB) slice size")
    parser.add_argument("--n-queries", type=int, default=0, help="0 = all filtered queries")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    root = data.fetch_tier(args.tier, args.cache_dir)
    dataset = load_block(root)
    corpus = dataset.table_b["title"].to_list()[: args.n_index]
    queries = dataset.table_a["title"].to_list()
    if args.n_queries:
        queries = queries[: args.n_queries]

    index = BruteForceIndex()
    start = time.perf_counter()
    index.build(corpus)
    index.query(queries, args.k)
    elapsed = time.perf_counter() - start

    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "n_index": len(corpus),
                "n_queries": len(queries),
                "comparisons": len(corpus) * len(queries),
                "elapsed_s": round(elapsed, 4),
                "peak_rss_bytes": normalize_maxrss(raw, sys.platform),
            }
        )
    )


if __name__ == "__main__":
    main()
