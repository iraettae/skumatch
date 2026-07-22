"""Tests for the bruteforce baseline and its deterministic top-k."""

from __future__ import annotations

import pytest

from skumatch.baseline import BruteForceIndex


def test_finds_the_obvious_match() -> None:
    corpus = ["apple usb c cable", "sony wh 1000 xm3 black", "nikon d3500 dslr"]
    index = BruteForceIndex()
    index.build(corpus)
    idx, scores = index.query(["sony wh1000xm3"], k=2)
    assert idx[0, 0] == 1  # the Sony entry
    assert scores[0, 0] >= scores[0, 1]  # best first


def test_deterministic_tie_break_prefers_lower_index() -> None:
    # two identical corpus entries score the same; the lower index must come first.
    corpus = ["identical widget", "identical widget", "unrelated thing"]
    index = BruteForceIndex()
    index.build(corpus)
    idx, scores = index.query(["identical widget"], k=2)
    assert scores[0, 0] == scores[0, 1] == 100
    assert list(idx[0]) == [0, 1]  # (score desc, index asc)


def test_query_before_build_raises() -> None:
    with pytest.raises(RuntimeError):
        BruteForceIndex().query(["x"], k=1)


def test_k_larger_than_corpus_is_clamped() -> None:
    index = BruteForceIndex()
    index.build(["only one"])
    idx, _ = index.query(["only one"], k=10)
    assert idx.shape == (1, 1)
