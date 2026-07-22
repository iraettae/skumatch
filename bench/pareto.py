#!/usr/bin/env python
"""Price the paid speedup: what an idf threshold buys in seconds and costs in recall.

Sweeps ``min_idf`` and records both axes, then plots seconds against recall on the
lexically distant slice - the slice where the trade is actually visible. Two
reference points go on the same axes: the dense bruteforce scan (slow, and the
quality reference) and ING's sparse_dot_topn (someone else's implementation of the
same multiply-and-truncate).

An idf cut removes the commonest n-grams first. That sounds free and is not: the
n-gram that separates two printer models is often rare, so pruning by frequency
eventually deletes exactly the evidence the match depends on. Where that starts
happening is an empirical question, which is why this is a curve and not a number.

    uv run python bench/pareto.py --n-index 20000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from skumatch import data
from skumatch.baseline import BruteForceIndex
from skumatch.competitor import SparseDotTopnIndex
from skumatch.eval import OfferView, evaluate
from skumatch.load import load_block
from skumatch.normalize import normalize_polars
from skumatch.protocol import CandidateIndex
from skumatch.tfidf import TfidfTopKIndex

_MIN_IDF_GRID = [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
_OUT_JSON = Path("bench/pareto.json")
_OUT_PNG = Path("bench/pareto.png")


def _measure(
    index: CandidateIndex, corpus: list[str], queries: OfferView, corpus_view: OfferView, k: int
) -> dict[str, float]:
    start = time.perf_counter()
    index.build(corpus)
    build_s = time.perf_counter() - start
    start = time.perf_counter()
    rows = {r.name: r for r in evaluate(index, queries, corpus_view, k=k)}
    query_s = time.perf_counter() - start
    return {
        "build_s": build_s,
        "query_s": query_s,
        "total_s": build_s + query_s,
        "recall_at_1_all": rows["all"].recall_at_1,
        "recall_at_10_all": rows["all"].recall_at_10,
        "recall_at_1_hard": rows["hard"].recall_at_1,
        "recall_at_10_hard": rows["hard"].recall_at_10,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-index", type=int, default=20_000)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--tier", default="medium", choices=sorted(data.TIERS))
    args = parser.parse_args()

    root = data.fetch_tier(args.tier, Path("data/raw"))
    dataset = load_block(root)
    corpus_rows = dataset.table_b.head(args.n_index)
    corpus = normalize_polars(corpus_rows["title"].to_list())
    corpus_view = OfferView(corpus, [int(c) for c in corpus_rows["cluster_id"].to_list()])
    queries = OfferView(
        normalize_polars(dataset.table_a["title"].to_list()),
        [int(c) for c in dataset.table_a["cluster_id"].to_list()],
    )

    points = []
    for min_idf in _MIN_IDF_GRID:
        row = _measure(TfidfTopKIndex(min_idf=min_idf), corpus, queries, corpus_view, args.k)
        row["label"] = f"tfidf min_idf={min_idf}"
        row["min_idf"] = min_idf
        points.append(row)
        print(
            f"  min_idf={min_idf:<4} {row['total_s']:6.2f}s  hard@10={row['recall_at_10_hard']:.4f}"
        )

    # The competitor is measured at BOTH the unpruned setting and the chosen
    # default, so a speed claim never rests on comparing two different settings.
    reference = []
    for label, index in (
        ("bruteforce cdist", BruteForceIndex()),
        ("sparse_dot_topn min_idf=0", SparseDotTopnIndex(min_idf=0.0)),
        ("sparse_dot_topn min_idf=5", SparseDotTopnIndex(min_idf=5.0)),
    ):
        row = _measure(index, corpus, queries, corpus_view, args.k)
        row["label"] = label
        reference.append(row)
        print(f"  {label:<18} {row['total_s']:6.2f}s  hard@10={row['recall_at_10_hard']:.4f}")

    result = {"n_index": args.n_index, "k": args.k, "sweep": points, "reference": reference}
    _OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    _OUT_JSON.write_text(json.dumps(result, indent=2))
    _plot(points, reference)
    print(f"wrote {_OUT_JSON} and {_OUT_PNG}")


def _plot(points: list[dict[str, float]], reference: list[dict[str, float]]) -> None:
    # Imported here on purpose: matplotlib is a bench-only optional dependency, so a
    # top-level import would break this module for anyone who only wants the sweep.
    # The backend must also be selected before pyplot is imported.
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, ax = plt.subplots(figsize=(7.5, 5))
    xs = [p["total_s"] for p in points]
    ys = [p["recall_at_10_hard"] for p in points]
    ax.plot(xs, ys, "o-", color="#2b6cb0", label="tf-idf, idf threshold swept")
    for p in points:
        ax.annotate(
            f"{p['min_idf']:g}",
            (p["total_s"], p["recall_at_10_hard"]),
            textcoords="offset points",
            xytext=(5, -10),
            fontsize=8,
            color="#2b6cb0",
        )
    markers = {
        "bruteforce cdist": ("s", "#c53030"),
        "sparse_dot_topn min_idf=0": ("^", "#2f855a"),
        "sparse_dot_topn min_idf=5": ("v", "#2f855a"),
    }
    for r in reference:
        marker, colour = markers.get(str(r["label"]), ("x", "#666666"))
        ax.plot(
            r["total_s"],
            r["recall_at_10_hard"],
            marker,
            color=colour,
            markersize=10,
            label=str(r["label"]),
        )

    ax.set_xscale("log")
    ax.set_xlabel("seconds (build + query, log scale)")
    ax.set_ylabel("recall@10 on the lexically distant slice")
    ax.set_title("Cost of the paid speedup: idf threshold against recall")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(_OUT_PNG, dpi=140)


if __name__ == "__main__":
    main()
