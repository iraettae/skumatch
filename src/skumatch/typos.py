"""Deterministic synthetic typos for property tests and CI smoke data.

Two uses. First, property tests: a normalizer that claims two strings are the same
product must survive realistic perturbation, so we generate perturbed variants and
assert the pipeline still links them. Second, CI has no real snapshot (the data is
not redistributable), so a tiny synthetic offer set stands in for smoke runs.

Everything is seeded: same ``Random`` state in, same string out. No global RNG.
"""

from __future__ import annotations

import random
import re

# Rough physical-keyboard neighbours, for substitutions that look like real slips.
_NEIGHBOURS: dict[str, str] = {
    "a": "qsz",
    "e": "wrd",
    "i": "uok",
    "o": "ipl",
    "n": "bm",
    "r": "et",
    "s": "adx",
    "t": "ry",
    "l": "ko",
    "0": "9o",
    "1": "2l",
    "5": "46",
}

# Units seen in product titles ("16GB", "250 ml", "5.5 inch"): flipping the space
# is exactly the near-duplicate an over-eager normalizer might wrongly collapse or
# wrongly split, so it belongs in the generator.
_UNIT = re.compile(
    r"(?P<num>\d)(?P<sp>\s?)(?P<unit>gb|tb|mb|kg|ml|cm|mm|inch|in|w|v)\b", re.IGNORECASE
)


def _sub_neighbour(s: str, i: int, rng: random.Random) -> str:
    ch = s[i].lower()
    if ch not in _NEIGHBOURS:
        return s
    repl = rng.choice(_NEIGHBOURS[ch])
    return s[:i] + repl + s[i + 1 :]


def _transpose(s: str, i: int) -> str:
    if i + 1 >= len(s):
        return s
    return s[:i] + s[i + 1] + s[i] + s[i + 2 :]


def _delete(s: str, i: int) -> str:
    return s[:i] + s[i + 1 :]


def _duplicate(s: str, i: int) -> str:
    return s[:i] + s[i] + s[i:]


def toggle_unit_spacing(s: str) -> str:
    """Flip the space between a number and its unit: ``16GB`` <-> ``16 GB``."""

    def repl(m: re.Match[str]) -> str:
        gap = "" if m.group("sp") else " "
        return f"{m.group('num')}{gap}{m.group('unit')}"

    return _UNIT.sub(repl, s)


def inject_typos(s: str, rng: random.Random, n_edits: int = 1) -> str:
    """Return ``s`` with up to ``n_edits`` realistic character-level perturbations.

    Edits are drawn from delete / transpose / duplicate / keyboard-substitute.
    Positions land on alphanumeric characters only, so separators survive. With a
    long string and ``n_edits >= 1`` the result differs from the input; a very
    short string may occasionally pass through unchanged, which callers that need a
    guaranteed change should handle.
    """
    if n_edits <= 0 or not s:
        return s
    ops = ("delete", "transpose", "duplicate", "neighbour")
    out = s
    for _ in range(n_edits):
        candidates = [i for i, ch in enumerate(out) if ch.isalnum()]
        if not candidates:
            break
        i = rng.choice(candidates)
        op = rng.choice(ops)
        if op == "neighbour":
            out = _sub_neighbour(out, i, rng)
        elif op == "delete":
            out = _delete(out, i)
        elif op == "transpose":
            out = _transpose(out, i)
        else:
            out = _duplicate(out, i)
    return out
