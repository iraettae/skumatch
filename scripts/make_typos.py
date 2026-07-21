#!/usr/bin/env python
"""Generate a tiny synthetic offer set with injected typos, for CI smoke runs.

The real WDC data is not redistributable, so CI cannot rely on a snapshot. This
writes a small deterministic left/right pair of CSVs (matching the WDC Block offer
schema) where each right-side offer is a perturbed copy of a left-side one, so a
smoke run has real work to do without any network access.

    uv run python scripts/make_typos.py --out data/smoke --seed 7 --n 50
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import polars as pl

from skumatch.typos import inject_typos, toggle_unit_spacing

_SEED_TITLES = [
    "Sony WH-1000XM3 Wireless Noise Cancelling Headphones",
    "Jabra Evolve 75 UC Stereo Headset 7599-838-199",
    "Xiaomi Redmi Note 8 Dual SIM 64GB 4GB RAM Blue",
    "Gigabyte GeForce RTX 3090 EAGLE OC 24GB",
    "HP LaserJet Enterprise 700 M712dn Mono Laser Printer",
    "SanDisk Cruzer Glide 64GB USB 2.0 Flash Drive",
    "Life Extension Super Ubiquinol CoQ10 200mg 30 softgels",
    "Instahut Gazebo 3x6m Outdoor Marquee Grey",
]


def _rows(n: int, rng: random.Random) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    left: list[dict[str, object]] = []
    right: list[dict[str, object]] = []
    for i in range(n):
        title = _SEED_TITLES[i % len(_SEED_TITLES)]
        variant = toggle_unit_spacing(inject_typos(title, rng, n_edits=2))
        cid = i
        left.append(_offer(i, title, cid))
        right.append(_offer(10_000 + i, variant, cid))
    return left, right


def _offer(oid: int, title: str, cid: int) -> dict[str, object]:
    return {
        "id": oid,
        "brand": None,
        "title": title,
        "description": None,
        "price": None,
        "cluster_id": cid,
        "pricecurrency": None,
        "page_url": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/smoke"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    left, right = _rows(args.n, rng)
    args.out.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(left).write_csv(args.out / "tableA.csv")
    pl.DataFrame(right).write_csv(args.out / "tableB.csv")
    print(f"wrote {args.n} left + {args.n} right offers to {args.out}")


if __name__ == "__main__":
    main()
