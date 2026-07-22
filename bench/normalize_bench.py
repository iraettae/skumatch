#!/usr/bin/env python
"""Race the three normalizer implementations over the real title corpus.

Same protocol as the scaling curve: randomized order, cooldowns, repeats, medians.
The comparison is fair because all three compute the same function - the property
test asserts exactly that - so what is being measured is the mechanism: a C-level
``str.translate`` table, one compiled alternation regex, and polars' Rust
``replace_many`` over a whole column.

Two of the three are per-string Python loops; the polars one is columnar by
construction. That asymmetry is the point, not a flaw in the setup: it is the
question "does staying in Rust for the whole column beat calling into C per
string".

    uv run python bench/normalize_bench.py --repeats 3
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from skumatch import data
from skumatch.load import load_block
from skumatch.normalize import normalize_polars, normalize_regex, normalize_translate

_OUT = Path("bench/normalize.json")


def _run(name: str, titles: list[str]) -> float:
    start = time.perf_counter()
    if name == "polars":
        normalize_polars(titles)
    elif name == "translate":
        [normalize_translate(t) for t in titles]
    else:
        [normalize_regex(t) for t in titles]
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    # Discarded warm-up runs. Their absence was caught in the free-threading
    # experiment, where it did not merely blur the numbers - it reversed the
    # conclusion. Applied here for the same reason.
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tier", default="medium", choices=sorted(data.TIERS))
    args = parser.parse_args()

    root = data.fetch_tier(args.tier, Path("data/raw"))
    titles = [t for t in load_block(root).table_b["title"].to_list() if t]

    names = ["translate", "regex", "polars"]
    jobs = [(n, r) for n in names for r in range(args.repeats)]
    random.Random(args.seed).shuffle(jobs)

    for name in names:
        for _ in range(args.warmup):
            _run(name, titles)

    runs: dict[str, list[float]] = {n: [] for n in names}
    for i, (name, _) in enumerate(jobs):
        if i:
            time.sleep(args.cooldown)
        runs[name].append(_run(name, titles))

    result = {
        "protocol": {
            "repeats": args.repeats,
            "order": "randomized",
            "cooldown_s": args.cooldown,
            "aggregate": "median",
            "warmup_discarded": args.warmup,
            "machine": "Apple M4, macOS",
        },
        "n_titles": len(titles),
        "results": [
            {
                "impl": n,
                "median_s": statistics.median(runs[n]),
                "runs_s": sorted(round(x, 4) for x in runs[n]),
                "titles_per_s": len(titles) / statistics.median(runs[n]),
            }
            for n in names
        ],
    }
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(json.dumps(result, indent=2))

    fastest = min(result["results"], key=lambda r: r["median_s"])
    print(f"normalizing {len(titles)} titles (median of {args.repeats}, randomized order)\n")
    for r in sorted(result["results"], key=lambda r: r["median_s"]):
        rel = r["median_s"] / fastest["median_s"]
        print(
            f"  {r['impl']:<10} {r['median_s']:>7.3f}s  "
            f"{r['titles_per_s'] / 1000:>7.0f}k titles/s  {rel:>5.2f}x  runs={r['runs_s']}"
        )
    print(f"\nwrote {_OUT}")


if __name__ == "__main__":
    main()
