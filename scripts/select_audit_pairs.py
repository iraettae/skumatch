#!/usr/bin/env python
"""Build the stratified human-audit candidate set from a downloaded WDC Block tier.

Writes ``data/audit_candidates.jsonl`` (gitignored: it carries titles). A human
then runs ``label_hardset.py`` over it.

    uv run python scripts/select_audit_pairs.py --tier medium --k 25
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

from skumatch import data
from skumatch.hardset import select_audit_candidates, write_candidates
from skumatch.load import load_block


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", default="medium", choices=sorted(data.TIERS))
    parser.add_argument("--k", type=int, default=25, help="candidates per stratum")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/audit_candidates.jsonl"))
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    root = data.fetch_tier(args.tier, args.cache_dir)
    dataset = load_block(root)
    candidates = select_audit_candidates(dataset, k_per_stratum=args.k, seed=args.seed)
    write_candidates(candidates, args.out)

    by_stratum = Counter(c.stratum for c in candidates)
    print(f"wrote {len(candidates)} candidates to {args.out}")
    for stratum, n in sorted(by_stratum.items()):
        print(f"  {stratum:16s} {n}")


if __name__ == "__main__":
    main()
