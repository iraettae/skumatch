#!/usr/bin/env python
"""Does the pipeline hold at the real index size, and what does it cost in memory.

Everything so far was measured on a 20k slice. This runs the shipped two-stage
pipeline across index sizes up to the full 200k tier and reports wall time, recall
and peak RSS. Peak RSS comes from a fresh child process per point, because an
allocator keeps its arena and a second in-process measurement inherits the first
one's high-water mark.

Recall is expected to fall as the index grows: more offers means more distractors
competing for the same top-10. A number that did not fall would be the suspicious
one.

    uv run python bench/scale_run.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import textwrap
from pathlib import Path

_SIZES = [20_000, 50_000, 100_000, 200_000]
_OUT = Path("bench/scale.json")

_WORKER = textwrap.dedent(
    """
    import json, resource, sys, time
    from pathlib import Path
    from skumatch import data
    from skumatch.eval import OfferView, evaluate
    from skumatch.load import load_block
    from skumatch.measure import normalize_maxrss
    from skumatch.normalize import normalize_polars
    from skumatch.rescore import RescoringIndex
    from skumatch.tfidf import TfidfTopKIndex

    n_index = int(sys.argv[1])
    root = data.fetch_tier("medium", Path("data/raw"))
    ds = load_block(root)
    rows = ds.table_b.head(n_index)
    corpus = normalize_polars(rows["title"].to_list())
    corpus_view = OfferView(corpus, [int(c) for c in rows["cluster_id"].to_list()])
    queries = OfferView(
        normalize_polars(ds.table_a["title"].to_list()),
        [int(c) for c in ds.table_a["cluster_id"].to_list()],
    )

    index = RescoringIndex(TfidfTopKIndex(), n_candidates=50)
    t0 = time.perf_counter(); index.build(corpus); build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    result = {r.name: r for r in evaluate(index, queries, corpus_view, k=10)}
    query_s = time.perf_counter() - t0

    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({
        "n_index": len(corpus),
        "build_s": round(build_s, 2),
        "query_s": round(query_s, 2),
        "total_s": round(build_s + query_s, 2),
        "peak_rss_bytes": normalize_maxrss(raw, sys.platform),
        "recall_at_1_all": result["all"].recall_at_1,
        "recall_at_10_all": result["all"].recall_at_10,
        "recall_at_1_hard": result["hard"].recall_at_1,
        "recall_at_10_hard": result["hard"].recall_at_10,
        "n_retrievable": result["all"].n_queries,
    }))
    """
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="*", default=_SIZES)
    args = parser.parse_args()

    points = []
    for n in args.sizes:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER, str(n)], capture_output=True, text=True, check=True
        )
        point = json.loads(proc.stdout.strip().splitlines()[-1])
        points.append(point)
        print(
            f"  n={point['n_index']:>7}  {point['total_s']:7.2f}s  "
            f"rss={point['peak_rss_bytes'] / 1e6:6.0f}MB  "
            f"all@1={point['recall_at_1_all']:.4f} all@10={point['recall_at_10_all']:.4f} "
            f"hard@10={point['recall_at_10_hard']:.4f}"
        )

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(json.dumps({"pipeline": "tfidf -> rescore(50)", "points": points}, indent=2))
    print(f"wrote {_OUT}")


if __name__ == "__main__":
    main()
