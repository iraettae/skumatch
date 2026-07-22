"""The honest bruteforce baseline: every query against every corpus entry.

Uses ``rapidfuzz.process.cdist`` with ``workers=-1``. This is not a strawman: the
comparison runs in parallel C++ with the GIL released, so beating it means beating
a genuinely fast dense scan, not a single-threaded Python loop. Measuring against a
single-threaded baseline would inflate every speedup and collapse under the first
interview question, so it is off the table (see docs/adr and the README).

The cost is the full ``|queries| x |corpus|`` score matrix. That is exactly the
bipartite cartesian product this project exists to avoid at scale, which is why the
baseline is only ever run at small corpus sizes and extrapolated past them.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rapidfuzz import fuzz, process


class BruteForceIndex:
    """Dense all-pairs matcher over ``token_set_ratio``. Implements CandidateIndex."""

    def __init__(self, workers: int = -1) -> None:
        # -1 uses every core and is the only honest performance setting. The
        # instruction-count gate overrides it to 1, where thread scheduling would
        # otherwise make the count non-deterministic; that run measures
        # instructions, not speed.
        self.workers = workers
        self._corpus: list[str] = []

    def build(self, corpus: Sequence[str]) -> None:
        self._corpus = list(corpus)

    def query(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        if not self._corpus:
            raise RuntimeError("build() must be called before query()")
        k = min(k, len(self._corpus))
        # uint8: token_set_ratio is 0-100, so one byte per cell keeps the dense
        # matrix affordable at the sizes we actually run it (the whole point of the
        # baseline is that this matrix stops fitting, which is why we extrapolate).
        scores = process.cdist(
            queries,
            self._corpus,
            scorer=fuzz.token_set_ratio,
            workers=self.workers,
            dtype=np.uint8,
        )
        return _topk(scores, k)


def _topk(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k per row with a deterministic ``(score desc, index asc)`` tie-break.

    argpartition gives the top-k set per row but no order and no tie-break; the
    combined key ``score * (n_cols + 1) - index`` restores both: score dominates,
    and among equal scores the smaller original index wins. Without this the order
    of equal-scoring candidates is undefined and two runs disagree (the exact bug
    the bitwise-equivalence test guards against).
    """
    n_cols = scores.shape[1]
    part = np.argpartition(scores, n_cols - k, axis=1)[:, n_cols - k :]
    part_scores = np.take_along_axis(scores, part, axis=1).astype(np.int64)
    key = part_scores * (n_cols + 1) - part
    order = np.argsort(-key, axis=1, kind="stable")
    idx = np.take_along_axis(part, order, axis=1)
    sc = np.take_along_axis(part_scores, order, axis=1).astype(np.uint8)
    return idx, sc
