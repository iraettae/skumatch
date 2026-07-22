"""The free speedups must be free: bitwise-identical output, not merely similar.

Two claims are under test, and both have a reference path in the index so they can
be checked rather than asserted:

* batching. Running queries in batches must give exactly what running them in one
  block gives. Batching moves peak memory, never results.
* ``argpartition`` + explicit tie-break must give exactly what a full sort gives.

If either drifts, the project's central distinction collapses - a "free" speedup
that quietly changes the answer is a paid one that has not been priced.
"""

from __future__ import annotations

import numpy as np
import pytest

from skumatch.tfidf import TfidfTopKIndex

_CORPUS = [
    "sandisk cruzer glide 64gb usb 2 0 flash drive",
    "sandisk cruzer force 16gb usb type a",
    "sony wh 1000xm3 wireless noise cancelling headphones",
    "sony wh 1000xm4 wireless headphones black",
    "brother hl l6200dw laser printer 1200 dpi",
    "brother hl l6300dw business laser printer",
    "life extension super ubiquinol coq10 200mg 30 softgels",
    "life extension coq10 50mg 60 softgels",
    "instahut gazebo 3x6m outdoor marquee grey",
    "instahut gazebo 3x3m outdoor marquee grey",
    "gigabyte geforce rtx 3090 eagle oc 24gb",
    "corsair ml140 pro rgb 140mm fan white",
]
_QUERIES = [
    "sandisk cruzer glide 64 gb usb",
    "sony wh1000xm3 headphones",
    "brother hll6200dw printer",
    "coq10 200 mg softgels",
    "gazebo 3x6m grey",
]


def _run(**kwargs: object) -> tuple[np.ndarray, np.ndarray]:
    """Build and query the toy corpus.

    min_idf defaults to 0 here on purpose. The production default (5.0) is
    calibrated for a 20k corpus; on twelve documents the highest achievable idf is
    below it, so it would prune the vocabulary to nothing and every comparison
    below would pass vacuously on empty results. _assert_not_vacuous guards that.
    """
    kwargs.setdefault("min_idf", 0.0)
    index = TfidfTopKIndex(**kwargs)  # type: ignore[arg-type]
    index.build(_CORPUS)
    result = index.query(_QUERIES, k=5)
    _assert_not_vacuous(result[0])
    return result


def _assert_not_vacuous(indices: np.ndarray) -> None:
    """A test that compares two empty answers proves nothing. Fail loudly instead."""
    assert (indices >= 0).any(), "index returned no candidates at all - test is vacuous"


def test_batching_is_bitwise_free() -> None:
    """Every batch size must agree with the single-block reference, exactly."""
    ref_idx, ref_scores = _run(batch_size=None)
    for batch_size in (1, 2, 3, 5, 64):
        idx, scores = _run(batch_size=batch_size)
        assert np.array_equal(idx, ref_idx), f"indices drifted at batch_size={batch_size}"
        assert np.array_equal(scores, ref_scores), f"scores drifted at batch_size={batch_size}"


def test_argpartition_matches_a_full_sort_bitwise() -> None:
    """The partition-based top-k must equal the exact sort, indices and scores."""
    exact_idx, exact_scores = _run(exact_sort=True, batch_size=None)
    fast_idx, fast_scores = _run(exact_sort=False, batch_size=None)
    assert np.array_equal(fast_idx, exact_idx)
    assert np.array_equal(fast_scores, exact_scores)


def test_ties_break_on_the_lower_index() -> None:
    """Identical rows score identically; the earlier one must always come first."""
    corpus = ["identical widget alpha", "identical widget alpha", "unrelated thing"]
    index = TfidfTopKIndex(min_idf=0.0, batch_size=None)
    index.build(corpus)
    idx, scores = index.query(["identical widget alpha"], k=2)
    assert scores[0, 0] == pytest.approx(scores[0, 1])
    assert list(idx[0]) == [0, 1]


def test_paid_threshold_is_not_free() -> None:
    """A min_idf cut is a paid speedup: it is allowed to change the answer.

    Kept as a test so the distinction stays honest - if this ever stops changing
    anything, the knob is not doing what the Pareto curve claims it does.
    """
    free_idx, _ = _run(batch_size=None)
    pruned_idx, _ = _run(batch_size=None, min_idf=2.6)
    assert not np.array_equal(free_idx, pruned_idx)


def test_query_before_build_raises() -> None:
    with pytest.raises(RuntimeError):
        TfidfTopKIndex().query(["x"], k=1)
