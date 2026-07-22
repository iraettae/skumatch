"""Two-stage matcher: a cheap index proposes, an expensive scorer disposes.

Measured on a 20k index, the two candidate generators fail in opposite directions.
Char-n-gram tf-idf finds the right answer *somewhere* in the top 10 more often than
a dense ``token_set_ratio`` scan (recall@10 0.8427 against 0.8299), but it ranks it
first less often on hard pairs (recall@1 0.0159 against 0.0268). One is better at
retrieval, the other at ordering.

So use each for what it is good at: take a wide candidate set from the index, then
re-rank only those candidates with the expensive scorer. The rescoring cost is
``|queries| * n_candidates`` comparisons instead of ``|queries| * |corpus|`` - at
4379 queries, 50 candidates and a 20k corpus that is 219k comparisons instead of
87.6 million.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rapidfuzz import fuzz

from skumatch.protocol import CandidateIndex


class RescoringIndex:
    """Wrap a candidate index and re-rank its candidates. Implements CandidateIndex."""

    def __init__(self, candidates: CandidateIndex, n_candidates: int = 50) -> None:
        self.candidates = candidates
        self.n_candidates = n_candidates
        self._corpus: list[str] = []

    def build(self, corpus: Sequence[str]) -> None:
        self._corpus = list(corpus)
        self.candidates.build(corpus)

    def query(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        wide = max(self.n_candidates, k)
        cand_idx, _ = self.candidates.query(queries, wide)

        out_idx = np.full((len(queries), k), -1, dtype=np.int64)
        out_scores = np.zeros((len(queries), k), dtype=np.float64)
        for row, query in enumerate(queries):
            cols = cand_idx[row]
            cols = cols[cols >= 0]
            if cols.size == 0:
                continue
            scores = np.asarray(
                [fuzz.token_set_ratio(query, self._corpus[c]) for c in cols], dtype=np.float64
            )
            # Same deterministic rule as everywhere else: score desc, index asc.
            order = np.lexsort((cols, -scores))[:k]
            take = order.size
            out_idx[row, :take] = cols[order]
            out_scores[row, :take] = scores[order]
        return out_idx, out_scores
