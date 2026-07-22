#!/usr/bin/env python
"""One fixed workload, run under cachegrind to count instructions.

Wall time is not a CI gate here: shared runners vary more than 10% run to run, the
job flaps, and a flapping job gets switched off. Instruction counts are
deterministic for the same binary and input, so they catch a regression without the
noise.

The gate compares the two paths against each other rather than against a committed
absolute number. An absolute count depends on the runner's Python build, its libc
and its numpy wheel, so a pinned number goes stale the first time the runner image
updates and someone then deletes the gate. A ratio measured in one run survives all
of that.

The dense path deliberately runs single-threaded here. That is not the performance
baseline (which is workers=-1, see ADR-0003); threads make instruction counts
depend on scheduling, and this measurement needs determinism, not realism.

    valgrind --tool=cachegrind --cachegrind-out-file=/dev/null \\
        python bench/instructions.py --path sparse
"""

from __future__ import annotations

import argparse

from skumatch.baseline import BruteForceIndex
from skumatch.normalize import normalize_translate
from skumatch.tfidf import TfidfTopKIndex

_BRANDS = ["sandisk", "sony", "brother", "corsair", "kingston", "epson"]
_UNITS = ["64GB", "1TB", "140mm", "16GB", "256GB", "500ml"]


def _corpus(n: int) -> list[str]:
    return [
        normalize_translate(f"{_BRANDS[i % 6]} widget model {1000 + i} {_UNITS[i % 6]}")
        for i in range(n)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=("dense", "sparse"), required=True)
    parser.add_argument("--n-corpus", type=int, default=2000)
    parser.add_argument("--n-queries", type=int, default=200)
    args = parser.parse_args()

    corpus = _corpus(args.n_corpus)
    queries = corpus[:: max(1, args.n_corpus // args.n_queries)][: args.n_queries]

    index = BruteForceIndex(workers=1) if args.path == "dense" else TfidfTopKIndex(batch_size=128)
    index.build(corpus)
    index.query(queries, k=10)


if __name__ == "__main__":
    main()
