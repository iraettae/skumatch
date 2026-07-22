"""Retrieval evaluation over WDC Block, with a ground truth that can move.

The metric is retrieval recall: for each query offer that has a cluster-mate in the
index, does the index return that mate in its top-k? Ground truth is ``cluster_id``
equality. This is the "easy", automatic oracle - but unlike KTRU it is not blind,
because WDC seeds hard negatives, so the number genuinely moves when a paid speedup
truncates too aggressively.

Two rows, always, per the project's rule against a single blind number:
- ``all``: every retrievable query.
- ``hard``: the retrievable queries whose true mate is lexically distant (bottom
  quartile of query-mate token overlap) - the ones a min-df cut or a tight top-k
  drops first, so this row is where the Pareto curve actually bends.

``recall@k`` is over retrievable queries; ``precision@1`` is over *all* queries, so
returning a top-1 for a query that has no catalogue match is correctly penalised.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from skumatch.hardset import token_jaccard
from skumatch.protocol import CandidateIndex


@dataclass(frozen=True)
class OfferView:
    """Aligned titles and cluster ids for one side of the match."""

    titles: Sequence[str]
    clusters: Sequence[int]


@dataclass(frozen=True)
class RecallRow:
    """Metrics for one query slice."""

    name: str
    n_queries: int
    recall_at_1: float
    recall_at_10: float
    precision_at_1: float


def _mates_by_cluster(clusters: Sequence[int]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for pos, cid in enumerate(clusters):
        out[cid].append(pos)
    return dict(out)


def evaluate(
    index: CandidateIndex,
    queries: OfferView,
    corpus: OfferView,
    *,
    k: int = 10,
    hard_quantile: float = 0.25,
) -> list[RecallRow]:
    """Evaluate ``index`` (already built over ``corpus``) and return the two rows."""
    mates = _mates_by_cluster(corpus.clusters)
    idx, _ = index.query(queries.titles, k)

    retrievable: list[int] = []
    n_all = len(queries.titles)
    hit1 = np.zeros(n_all, dtype=bool)
    hit10 = np.zeros(n_all, dtype=bool)
    hardness: list[float] = []

    for qi, qcid in enumerate(queries.clusters):
        mate_positions = mates.get(qcid, [])
        if not mate_positions:
            continue  # no catalogue match: contributes to precision denom, not recall
        retrievable.append(qi)
        mate_set = set(mate_positions)
        row = idx[qi]
        hit1[qi] = int(row[0]) in mate_set
        hit10[qi] = any(int(c) in mate_set for c in row)
        hardness.append(
            max(token_jaccard(queries.titles[qi], corpus.titles[m]) for m in mate_positions)
        )

    all_row = _row("all", retrievable, hit1, hit10, n_all)
    rows = [all_row]

    if retrievable:
        threshold = float(np.quantile(hardness, hard_quantile))
        hard_ids = [qi for qi, h in zip(retrievable, hardness, strict=True) if h <= threshold]
        rows.append(_row("hard", hard_ids, hit1, hit10, n_all))
    return rows


def _row(
    name: str,
    query_ids: list[int],
    hit1: np.ndarray,
    hit10: np.ndarray,
    n_all_queries: int,
) -> RecallRow:
    n = len(query_ids)
    if n == 0:
        return RecallRow(name, 0, 0.0, 0.0, 0.0)
    r1 = float(sum(hit1[i] for i in query_ids) / n)
    r10 = float(sum(hit10[i] for i in query_ids) / n)
    # precision@1: correct top-1 over ALL queries, not just this slice's retrievable.
    p1 = float(sum(hit1[i] for i in query_ids) / n_all_queries)
    return RecallRow(name, n, r1, r10, p1)
