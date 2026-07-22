"""The same index, with ING's sparse_dot_topn doing the multiply-and-truncate.

Benchmarking against a library that does exactly this job for a living is the only
way the numbers here mean anything - beating something written for the occasion
would prove nothing. sparse_dot_topn fuses the sparse product with the top-n
selection in C++, so it never builds the full sparse row before truncating it,
which is precisely the trick this project's own implementation does not use.

Everything except the multiply-and-truncate step is shared with TfidfTopKIndex:
same n-grams, same vocabulary, same idf, same tie-break. What is compared is the
mechanism, not two different pipelines wearing the same name.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from sparse_dot_topn import sp_matmul_topn

from skumatch.tfidf import Vocabulary, build_vocabulary, vectorize


class SparseDotTopnIndex:
    """Candidate index backed by sparse_dot_topn. Implements CandidateIndex."""

    def __init__(self, min_idf: float = 0.0, n_threads: int = 1) -> None:
        self.min_idf = min_idf
        self.n_threads = n_threads
        self._vocab: Vocabulary | None = None
        self._matrix_t: sp.csr_matrix | None = None

    def build(self, corpus: Sequence[str]) -> None:
        self._vocab = build_vocabulary(corpus, min_idf=self.min_idf)
        self._matrix_t = sp.csr_matrix(vectorize(corpus, self._vocab).T)

    def query(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._vocab is None or self._matrix_t is None:
            raise RuntimeError("build() must be called before query()")
        query_matrix = vectorize(queries, self._vocab)
        product = sp_matmul_topn(
            query_matrix, self._matrix_t, top_n=k, sort=True, n_threads=self.n_threads
        )

        indices = np.full((len(queries), k), -1, dtype=np.int64)
        scores = np.zeros((len(queries), k), dtype=np.float64)
        for row in range(product.shape[0]):
            lo, hi = product.indptr[row], product.indptr[row + 1]
            cols, vals = product.indices[lo:hi], product.data[lo:hi]
            if cols.size == 0:
                continue
            # Same deterministic rule as the rest of the project, so a difference
            # in results can only come from the multiply, never from ordering.
            order = np.lexsort((cols, -vals))[:k]
            indices[row, : order.size] = cols[order]
            scores[row, : order.size] = vals[order]
        return indices, scores
