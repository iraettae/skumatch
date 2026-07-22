#!/usr/bin/env python
"""Measure how the bruteforce baseline scales, and extrapolate past what we run.

Queries |A| are fixed (the filtered tableA); the index |B| grows. The baseline cost
is the bipartite product |A|.|B|, so with |A| fixed the wall time should grow
roughly linearly in |B| - not the self-join O(n^2) an EIS-style corpus would show,
and we say so rather than pretend otherwise.

Methodology note (why this is not a naive loop): a first pass that ran the sizes in
order small->large, back to back, produced a log-log exponent of 1.24 - superlinear
where the theory says ~1.0. That was thermal: the longest run came last on an
already-hot M4. So this measures each size several times in RANDOMIZED order with a
cooldown between runs, and reports the MEDIAN. This is the minimum needed to not
publish a thermally-inflated exponent.

We fit the median law, report R^2 and the log-log exponent, and extrapolate to the
real index sizes (200k, 2M), which are never run because the dense matrix and the
wall time both blow up. Extrapolated points are flagged as fits, never measurements.

    uv run python bench/baseline_scaling.py --repeats 3 --cooldown 3
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_SIZES = [5_000, 10_000, 20_000, 40_000]
_EXTRAPOLATE_TO = [200_000, 2_000_000]
_OUT = Path("bench/scaling.json")


def _measure(n_index: int) -> dict[str, float]:
    proc = subprocess.run(
        [sys.executable, "bench/rss_worker.py", "--n-index", str(n_index)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=3.0, help="seconds between runs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    jobs = [(n, r) for n in _SIZES for r in range(args.repeats)]
    random.Random(args.seed).shuffle(jobs)  # break the small->large thermal ramp

    runs: dict[int, list[dict[str, float]]] = {n: [] for n in _SIZES}
    for i, (n, _) in enumerate(jobs):
        if i:
            time.sleep(args.cooldown)
        runs[n].append(_measure(n))

    points = []
    for n in _SIZES:
        times = sorted(m["elapsed_s"] for m in runs[n])
        points.append(
            {
                "n_index": n,
                "elapsed_s_median": statistics.median(times),
                "elapsed_s_runs": times,
                "peak_rss_bytes_median": statistics.median(m["peak_rss_bytes"] for m in runs[n]),
            }
        )

    ns = np.array([p["n_index"] for p in points], dtype=float)
    ts = np.array([p["elapsed_s_median"] for p in points], dtype=float)
    exponent = float(np.polyfit(np.log(ns), np.log(ts), 1)[0])
    a = float(np.sum(ns * ts) / np.sum(ns * ns))
    ss_res = float(np.sum((ts - a * ns) ** 2))
    ss_tot = float(np.sum((ts - ts.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else float("nan")

    result = {
        "protocol": {
            "repeats": args.repeats,
            "order": "randomized",
            "cooldown_s": args.cooldown,
            "aggregate": "median",
            "machine": "Apple M4, macOS",
        },
        "measured": points,
        "fit": {
            "model": "t = a * n_index",
            "a_s_per_offer": a,
            "r2": r2,
            "loglog_exponent": exponent,
        },
        "extrapolated": [
            {"n_index": n, "elapsed_s_predicted": a * n, "note": "EXTRAPOLATION, not measured"}
            for n in _EXTRAPOLATE_TO
        ],
    }
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(json.dumps(result, indent=2))

    print(f"fit: t = {a:.3e} * n_index  (R^2={r2:.4f}, log-log exponent={exponent:.3f})")
    for p in points:
        rss_mb = p["peak_rss_bytes_median"] / 1e6
        runs_str = ", ".join(f"{t:.1f}" for t in p["elapsed_s_runs"])
        print(
            f"  n={p['n_index']:>7}: median {p['elapsed_s_median']:>7.2f}s "
            f"[{runs_str}]  peak_rss={rss_mb:.0f}MB"
        )
    for e in result["extrapolated"]:
        print(
            f"  extrapolated n={e['n_index']:>7}: {e['elapsed_s_predicted']:>8.1f}s  ({e['note']})"
        )
    print(f"wrote {_OUT}")


if __name__ == "__main__":
    main()
