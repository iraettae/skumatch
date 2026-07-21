#!/usr/bin/env python
"""Interactive labeling tool for the human-audit set (this is the human's step).

Shows each candidate's two titles and asks for a verdict. It deliberately does NOT
show WDC's own label, so the human is not anchored by it - the whole point is an
independent read on WDC's labels. Verdicts autosave to ``data/hardset.jsonl`` after
each answer (resume-safe), keyed by pair_id, with no title text (license-clean).

    uv run python scripts/label_hardset.py

Keys: [s] same product   [d] different   [u] unsure   [q] save and quit
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from skumatch.hardset import Verdict, append_verdict, load_verdicts, read_candidates

_KEYS = {"s": "same", "d": "different", "u": "unsure"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path("data/audit_candidates.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/hardset.jsonl"))
    parser.add_argument("--seed", type=int, default=1, help="shuffle order (interleaves strata)")
    args = parser.parse_args()

    candidates = read_candidates(args.candidates)
    done = load_verdicts(args.out)
    pending = [c for c in candidates if c.pair_id not in done]
    random.Random(args.seed).shuffle(pending)

    if not pending:
        print(f"all {len(candidates)} candidates already labeled in {args.out}")
        return

    print(f"{len(pending)} to label ({len(done)} done). [s]ame [d]ifferent [u]nsure [q]uit\n")
    for i, c in enumerate(pending, 1):
        print(f"--- {i}/{len(pending)} ---")
        print(f"  A: {c.left_title}")
        print(f"  B: {c.right_title}")
        choice = ""
        while choice not in {*_KEYS, "q"}:
            choice = input("  same/different/unsure/quit [s/d/u/q]: ").strip().lower()
        if choice == "q":
            print(f"saved {len(done)} verdicts to {args.out}. resume anytime.")
            return
        verdict = Verdict(
            pair_id=c.pair_id,
            ltable_id=c.ltable_id,
            rtable_id=c.rtable_id,
            wdc_label=c.wdc_label,
            verdict=_KEYS[choice],
            title_hash=c.title_hash,
        )
        append_verdict(args.out, verdict)
        done[c.pair_id] = verdict
        print()

    print(f"done: {len(done)} verdicts in {args.out}")


if __name__ == "__main__":
    main()
