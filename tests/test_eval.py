"""Tests for retrieval recall, using a fake index with known top-k."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from skumatch.eval import OfferView, evaluate


class FakeIndex:
    """Returns preset top-k indices, so the recall arithmetic is checked in isolation."""

    def __init__(self, preset: list[list[int]]) -> None:
        self._preset = preset

    def build(self, corpus: Sequence[str]) -> None:
        pass

    def query(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        idx = np.array([row[:k] for row in self._preset])
        return idx, np.zeros_like(idx)


def test_recall_counts_hits_correctly() -> None:
    # corpus positions 0,1 are cluster 100; position 2 is cluster 200.
    corpus_titles = ["a", "a2", "b"]
    corpus_clusters = [100, 100, 200]
    # q0 (cluster 100): top-1 hits position 0 -> recall@1 hit.
    # q1 (cluster 200): top-1 is 0 (miss), but position 2 is in top-10 -> recall@10 hit only.
    # q2 (cluster 999): no mate in corpus -> not retrievable (precision denom only).
    query_titles = ["a", "b", "z"]
    query_clusters = [100, 200, 999]
    index = FakeIndex([[0, 1, 2], [0, 1, 2], [0, 1, 2]])

    rows = {
        r.name: r
        for r in evaluate(
            index,
            OfferView(query_titles, query_clusters),
            OfferView(corpus_titles, corpus_clusters),
            k=3,
        )
    }
    all_row = rows["all"]
    assert all_row.n_queries == 2  # only q0, q1 are retrievable
    assert all_row.recall_at_1 == 0.5  # q0 hits at 1, q1 does not
    assert all_row.recall_at_10 == 1.0  # both have a mate within top-3
    # precision@1 is over all 3 queries: only q0's top-1 is a mate.
    assert all_row.precision_at_1 == 1 / 3


def test_hard_row_is_the_low_overlap_slice() -> None:
    corpus_titles = ["sony wh 1000 xm3", "totally different string here"]
    corpus_clusters = [1, 2]
    query_titles = ["sony wh 1000 xm3", "unrelated words entirely now"]
    query_clusters = [1, 2]  # q0 mate has high overlap; q1 mate has ~none
    index = FakeIndex([[0, 1], [1, 0]])

    rows = {
        r.name: r
        for r in evaluate(
            index,
            OfferView(query_titles, query_clusters),
            OfferView(corpus_titles, corpus_clusters),
            k=2,
            hard_quantile=0.5,
        )
    }
    assert "hard" in rows
    assert rows["hard"].n_queries >= 1  # the low-overlap query is isolated into 'hard'
