#!/usr/bin/env python
"""Run both paths under cachegrind and gate on the ratio between them.

Why a ratio and not a pinned number: an absolute instruction count depends on the
runner's Python build, its libc and its numpy wheel, so a committed constant goes
stale the first time the runner image changes - and a gate that fails for unrelated
reasons gets deleted. Measuring the dense path in the same run turns it into a
per-machine calibration constant, and the ratio between the two survives image
updates.

Measured on linux/amd64 with Python 3.12: dense 4,807,522,832 instructions against
sparse 2,211,690,376, a ratio of 2.17. The floor is set well below that, because a
gate sitting just under the current value fails on nothing useful and trains people
to ignore it.

Takes the two cachegrind logs rather than spawning valgrind itself. That keeps CI to
plain shell steps, and it sidesteps a QEMU assertion that fires when valgrind is
nested inside a Python subprocess under linux/amd64 emulation - an emulator bug, but
one that made local verification impossible for no benefit.

    valgrind --tool=cachegrind --cachegrind-out-file=/dev/null \\
        python bench/instructions.py --path dense 2> dense.log
    valgrind --tool=cachegrind --cachegrind-out-file=/dev/null \\
        python bench/instructions.py --path sparse 2> sparse.log
    python bench/instruction_gate.py dense.log sparse.log
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

MIN_RATIO = 1.5
_I_REFS = re.compile(r"I\s+refs:\s+([\d,]+)")
_OUT = Path("bench/instructions.json")


def _count(log: Path) -> int:
    """Pull the instruction count out of one cachegrind log."""
    text = log.read_text(errors="replace")
    match = _I_REFS.search(text)
    if not match:
        raise RuntimeError(f"no instruction count in {log}:\n{text[-800:]}")
    return int(match.group(1).replace(",", ""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense_log", type=Path)
    parser.add_argument("sparse_log", type=Path)
    parser.add_argument("--min-ratio", type=float, default=MIN_RATIO)
    args = parser.parse_args()

    dense = _count(args.dense_log)
    sparse = _count(args.sparse_log)
    ratio = dense / sparse

    _OUT.parent.mkdir(parents=True, exist_ok=True)
    _OUT.write_text(
        json.dumps(
            {
                "dense_instructions": dense,
                "sparse_instructions": sparse,
                "ratio": ratio,
                "min_ratio": args.min_ratio,
                "platform": sys.platform,
            },
            indent=2,
        )
    )

    print(f"dense  {dense:>15,} instructions")
    print(f"sparse {sparse:>15,} instructions")
    print(f"ratio  {ratio:.2f}x (floor {args.min_ratio}x)")
    if ratio < args.min_ratio:
        print(
            f"FAIL: the sparse path lost its instruction advantage ({ratio:.2f}x)", file=sys.stderr
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
