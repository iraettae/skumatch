"""Character n-gram tf-idf index with batched sparse multiplication and top-k.

This is where the project's central claim lives, so the two kinds of speedup are
kept apart in the code, not just in the README:

FREE - the answer is bitwise identical.
  * Batching. The global similarity matrix ``Q @ X.T`` is never materialised. At
    200k corpus rows and 4.4k queries it would be 8.8e8 cells; instead queries go
    through in batches and each batch's sparse product is consumed immediately.
    Batching changes peak memory, not results.
  * ``argpartition`` instead of a full sort per row, with an explicit
    ``(score desc, index asc)`` tie-break so the result is deterministic.

PAID - the answer gets worse, and by how much is measured.
  * ``min_idf``: drop n-grams that are too common to discriminate.
  * ``k``: truncation itself. A true match ranked k+1 is simply lost.

The idf threshold turned out to have two regimes rather than one price, which is
why the default is a measured number and not a guess. Sweeping it on a 20k index:
up to about 5.0 it makes the index faster AND more accurate (0.53s and 0.5966
recall on the hard slice, against 1.47s and 0.5709 unpruned) because the commonest
trigrams are noise that drags irrelevant offers into the top-10. Past 5.0 it falls
off a cliff - 0.4718 at 7.0, 0.0040 at 10.0 - because by then it is deleting the
rare n-grams that carry the model number. Free region, then paid region, with a
measurable boundary. See docs/06.

Both free speedups have a reference path in this module (``batch_size=None`` and
``exact_sort=True``) precisely so a test can assert bitwise equality against them
rather than taking the claim on trust.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

NGRAM = 3


def _ngrams(text: str, n: int = NGRAM) -> list[str]:
    """Character n-grams. Short strings yield themselves, so nothing is invisible."""
    if len(text) < n:
        return [text] if text else []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


@dataclass(frozen=True)
class Vocabulary:
    """N-gram to column mapping plus the idf weights that survived pruning."""

    index: dict[str, int]
    idf: np.ndarray

    def __len__(self) -> int:
        return len(self.index)


def build_vocabulary(corpus: Sequence[str], min_idf: float = 0.0) -> Vocabulary:
    """Collect n-grams and their idf, dropping any below ``min_idf``.

    ``min_idf`` is the paid knob. idf is ``log((1 + n) / (1 + df)) + 1``, so a
    higher threshold removes commoner n-grams. Dropping the wrong one is exactly
    how a discriminating token ("6200" in a printer model) disappears.
    """
    document_frequency: dict[str, int] = {}
    for text in corpus:
        for gram in set(_ngrams(text)):
            document_frequency[gram] = document_frequency.get(gram, 0) + 1

    n_docs = len(corpus)
    index: dict[str, int] = {}
    idf_values: list[float] = []
    for gram, df in document_frequency.items():
        idf = math.log((1 + n_docs) / (1 + df)) + 1.0
        if idf < min_idf:
            continue
        index[gram] = len(idf_values)
        idf_values.append(idf)
    return Vocabulary(index=index, idf=np.asarray(idf_values, dtype=np.float64))


def vectorize(texts: Sequence[str], vocab: Vocabulary) -> sp.csr_matrix:
    """Rows of L2-normalized tf-idf over ``vocab``; unknown n-grams are dropped."""
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for text in texts:
        counts: dict[int, float] = {}
        for gram in _ngrams(text):
            col = vocab.index.get(gram)
            if col is not None:
                counts[col] = counts.get(col, 0.0) + 1.0
        if counts:
            cols = sorted(counts)
            weights = np.asarray([counts[c] for c in cols]) * vocab.idf[cols]
            norm = float(np.sqrt((weights**2).sum()))
            if norm > 0:
                weights = weights / norm
            indices.extend(cols)
            data.extend(weights.tolist())
        indptr.append(len(indices))
    return sp.csr_matrix(
        (
            np.asarray(data, dtype=np.float64),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(len(texts), max(len(vocab), 1)),
    )


def _topk_from_sparse_row(
    cols: np.ndarray, scores: np.ndarray, k: int, exact_sort: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Top-k of one sparse similarity row, deterministic on ties.

    ``exact_sort`` is the reference path: a full sort. The default uses
    ``argpartition``, which is the free speedup and must agree with it exactly.
    """
    if scores.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    take = min(k, scores.size)
    if exact_sort:
        order = np.lexsort((cols, -scores))[:take]
    else:
        part = np.argpartition(-scores, take - 1)[:take]
        order = part[np.lexsort((cols[part], -scores[part]))]
    return cols[order], scores[order]


class TfidfTopKIndex:
    """Char-n-gram tf-idf candidate index. Implements CandidateIndex."""

    #: Measured optimum on the 20k index: peak recall and 2.8x faster than unpruned.
    DEFAULT_MIN_IDF = 5.0

    def __init__(
        self,
        min_idf: float = DEFAULT_MIN_IDF,
        batch_size: int | None = 512,
        exact_sort: bool = False,
    ) -> None:
        self.min_idf = min_idf
        # None means "one batch": the reference path that materialises the whole
        # product at once. Only usable at small N, which is the entire point.
        self.batch_size = batch_size
        self.exact_sort = exact_sort
        self._vocab: Vocabulary | None = None
        self._matrix_t: sp.csr_matrix | None = None

    def build(self, corpus: Sequence[str]) -> None:
        self._vocab = build_vocabulary(corpus, min_idf=self.min_idf)
        # Store the transpose in CSC-as-CSR form so the product stays a sparse
        # matmul rather than a transpose-on-every-batch.
        self._matrix_t = sp.csr_matrix(vectorize(corpus, self._vocab).T)

    def query(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._vocab is None or self._matrix_t is None:
            raise RuntimeError("build() must be called before query()")
        query_matrix = vectorize(queries, self._vocab)
        n_queries = query_matrix.shape[0]
        step = self.batch_size or n_queries

        indices = np.full((n_queries, k), -1, dtype=np.int64)
        scores = np.zeros((n_queries, k), dtype=np.float64)
        for start in range(0, n_queries, step):
            stop = min(start + step, n_queries)
            # The only place a similarity product exists, and it covers one batch.
            block = (query_matrix[start:stop] @ self._matrix_t).tocsr()
            for row in range(stop - start):
                lo, hi = block.indptr[row], block.indptr[row + 1]
                cols, vals = _topk_from_sparse_row(
                    block.indices[lo:hi], block.data[lo:hi], k, self.exact_sort
                )
                indices[start + row, : cols.size] = cols
                scores[start + row, : vals.size] = vals
        return indices, scores
