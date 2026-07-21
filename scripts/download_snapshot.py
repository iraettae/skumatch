#!/usr/bin/env python
"""Download and verify a WDC Block snapshot tier.

Thin wrapper over ``skumatch.data.fetch_tier``. Usage:

    uv run python scripts/download_snapshot.py small
    uv run python scripts/download_snapshot.py medium --cache-dir data/raw
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from skumatch import data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=sorted(data.TIERS), help="WDC Block size tier")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true", help="Refetch even if cached")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    extracted = data.fetch_tier(args.tier, args.cache_dir, force=args.force)
    print(f"ready: {extracted}")


if __name__ == "__main__":
    main()
