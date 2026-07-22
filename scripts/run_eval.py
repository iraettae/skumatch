#!/usr/bin/env python
"""Evaluate the bruteforce baseline and write bench/results.json.

Reports recall@1, recall@10 and precision@1 in two rows (all / hard), plus the run
metadata. This is the reference-quality ceiling the sparse index is measured against.
The index size defaults small because the dense cdist is exactly what this project
exists to escape - the full 200k/2M runs are for the sparse index.

    uv run python scripts/run_eval.py --tier medium --n-index 40000
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from skumatch import data
from skumatch.baseline import BruteForceIndex
from skumatch.eval import OfferView, evaluate
from skumatch.load import load_block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", default="medium", choices=sorted(data.TIERS))
    parser.add_argument("--n-index", type=int, default=40_000, help="corpus slice for the baseline")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("bench/results.json"))
    args = parser.parse_args()

    root = data.fetch_tier(args.tier, args.cache_dir)
    dataset = load_block(root)

    corpus = dataset.table_b.head(args.n_index)
    corpus_titles = corpus["title"].to_list()
    corpus_clusters = [int(c) for c in corpus["cluster_id"].to_list()]
    query_titles = dataset.table_a["title"].to_list()
    query_clusters = [int(c) for c in dataset.table_a["cluster_id"].to_list()]

    index = BruteForceIndex()
    start = time.perf_counter()
    index.build(corpus_titles)
    rows = evaluate(
        index,
        OfferView(query_titles, query_clusters),
        OfferView(corpus_titles, corpus_clusters),
        k=args.k,
    )
    elapsed = time.perf_counter() - start

    result = {
        "index": "bruteforce_cdist_workers-1",
        "tier": args.tier,
        "n_index": len(corpus_titles),
        "n_queries": len(query_titles),
        "k": args.k,
        "elapsed_s": round(elapsed, 3),
        "rows": [asdict(r) for r in rows],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    print(f"baseline on {len(corpus_titles)} index / {len(query_titles)} queries in {elapsed:.1f}s")
    for r in rows:
        print(
            f"  {r.name:5s} n={r.n_queries:<5} recall@1={r.recall_at_1:.3f} "
            f"recall@10={r.recall_at_10:.3f} precision@1={r.precision_at_1:.3f}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
