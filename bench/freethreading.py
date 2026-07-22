#!/usr/bin/env python
"""Does removing the GIL help this workload, and what does the free-threaded build cost?

Two numbers, never one. A free-threading result that only reports the speedup is
half the story, because the free-threaded interpreter is also a different build with
its own single-thread characteristics. So this measures:

1. scaling - the same normalization work spread over 1, 2, 4 and 8 threads on
   whichever interpreter is running it;
2. the single-thread baseline - so running this script under 3.12 and under 3.14t
   gives the penalty (or bonus) of the build itself, measured rather than quoted.

Normalization is the honest candidate for this experiment. The matching itself is
rapidfuzz, which already releases the GIL and parallelises in C++, so threading it
from Python would measure rapidfuzz's thread pool rather than the interpreter's.

    uv run --python 3.12  python bench/freethreading.py --out bench/ft_gil.json
    uv run --python 3.14t python bench/freethreading.py --out bench/ft_nogil.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import sysconfig
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from skumatch.normalize import normalize_translate


def _gil_enabled() -> bool | None:
    """True/False on 3.13+, None where the introspection does not exist."""
    getter = getattr(sys, "_is_gil_enabled", None)
    return bool(getter()) if getter else None


def _normalize_chunk(chunk: list[str]) -> int:
    return sum(len(normalize_translate(t)) for t in chunk)


def _run(titles: list[str], n_threads: int) -> float:
    size = (len(titles) + n_threads - 1) // n_threads
    chunks = [titles[i : i + size] for i in range(0, len(titles), size)]
    start = time.perf_counter()
    if n_threads == 1:
        _normalize_chunk(titles)
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            list(pool.map(_normalize_chunk, chunks))
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    # Warm-up exists because its absence was caught here: with 3 repeats and no
    # warm-up the medians for both 3.14 builds came out about twice as high as with
    # 7, because the median was landing on cold runs. Two discarded runs put every
    # measured run on the same footing; the number is fixed rather than tuned.
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--n-titles", type=int, default=200_000)
    args = parser.parse_args()

    # Synthetic input so the two interpreters see byte-identical work without
    # needing the dataset present under both.
    titles = [
        f"Brand{i % 97} Model {1000 + i} Widget {i % 13}GB Colour{i % 7} \u2013 Ref{i}"
        for i in range(args.n_titles)
    ]

    thread_counts = [1, 2, 4, 8]
    results = {}
    for n in thread_counts:
        for _ in range(args.warmup):
            _run(titles, n)
        times = sorted(_run(titles, n) for _ in range(args.repeats))
        results[str(n)] = {
            "median_s": statistics.median(times),
            "runs_s": [round(t, 4) for t in times],
        }

    single = results["1"]["median_s"]
    payload = {
        "python": sys.version.split()[0],
        "free_threaded": sysconfig.get_config_var("Py_GIL_DISABLED") == 1,
        "gil_enabled_at_runtime": _gil_enabled(),
        "n_titles": args.n_titles,
        "repeats": args.repeats,
        "warmup_discarded": args.warmup,
        "threads": {
            n: {**results[n], "speedup_vs_1_thread": single / results[n]["median_s"]}
            for n in results
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))

    print(
        f"python {payload['python']}  free-threaded build={payload['free_threaded']}  "
        f"GIL at runtime={payload['gil_enabled_at_runtime']}"
    )
    for n in thread_counts:
        row = payload["threads"][str(n)]
        speed = row["speedup_vs_1_thread"]
        print(f"  {n} thread(s): {row['median_s']:7.3f}s  speedup {speed:.2f}x")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
