"""A quality gate that can run anywhere, including CI with no dataset.

The real corpus is not redistributable, so the gate cannot depend on it. Instead it
builds a deterministic synthetic catalogue and queries it with perturbed variants of
the same products, where ground truth is known by construction. That makes the
number reproducible on any machine and still sensitive to the thing worth guarding:
a change that quietly destroys retrieval quality.

The floor is deliberately far below the measured value. A gate that sits just under
the current number fails on noise and gets disabled, which is worse than no gate.
"""

from __future__ import annotations

import random

import pytest

from skumatch.normalize import normalize_translate
from skumatch.tfidf import TfidfTopKIndex
from skumatch.typos import inject_typos, toggle_unit_spacing

_BRANDS = ["sandisk", "sony", "brother", "corsair", "kingston", "epson", "garmin", "asus"]
_KINDS = ["ssd", "headphones", "printer", "fan", "memory card", "toner", "watch band", "mainboard"]
_UNITS = ["64GB", "1TB", "140mm", "16GB", "256GB", "500ml", "27inch", "12V"]


def _catalogue(n: int, rng: random.Random) -> list[str]:
    return [
        f"{_BRANDS[i % len(_BRANDS)]} {_KINDS[(i // 3) % len(_KINDS)]} "
        f"model {1000 + i} {_UNITS[i % len(_UNITS)]}"
        for i in range(n)
    ]


def _queries(catalogue: list[str], rng: random.Random) -> list[str]:
    return [toggle_unit_spacing(inject_typos(title, rng, n_edits=2)) for title in catalogue]


def _recall_at_1(min_idf: float, n: int = 600, seed: int = 7) -> float:
    rng = random.Random(seed)
    catalogue = _catalogue(n, rng)
    queries = _queries(catalogue, rng)
    index = TfidfTopKIndex(min_idf=min_idf, batch_size=128)
    index.build([normalize_translate(t) for t in catalogue])
    found, _ = index.query([normalize_translate(q) for q in queries], k=1)
    # Ground truth by construction: query i was generated from catalogue entry i.
    return sum(int(found[i, 0]) == i for i in range(n)) / n


RECALL_AT_1_FLOOR = 0.80


def test_recall_at_1_stays_above_the_floor() -> None:
    """The gate itself. Falls if a change guts retrieval quality."""
    recall = _recall_at_1(TfidfTopKIndex.DEFAULT_MIN_IDF)
    assert recall >= RECALL_AT_1_FLOOR, f"recall@1 {recall:.3f} fell below {RECALL_AT_1_FLOOR}"


def test_the_gate_can_actually_fail() -> None:
    """A gate nobody has seen fail is a gate nobody should trust.

    Pushing the idf threshold into the destructive region deletes the rare n-grams
    that carry the model number, and retrieval collapses. If this ever stops
    failing, the gate above has stopped measuring anything.
    """
    destroyed = _recall_at_1(min_idf=9.0)
    assert destroyed < RECALL_AT_1_FLOOR, (
        f"over-pruning still scored {destroyed:.3f}; the gate is not sensitive"
    )


@pytest.mark.parametrize("min_idf", [0.0, 3.0, TfidfTopKIndex.DEFAULT_MIN_IDF])
def test_reasonable_thresholds_all_clear_the_floor(min_idf: float) -> None:
    assert _recall_at_1(min_idf) >= RECALL_AT_1_FLOOR
