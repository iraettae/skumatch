"""The candidate-index contract shared by every matcher.

One Protocol, three implementations benched against each other: the bruteforce
baseline, the tf-idf top-k index, and an optional MinHash-LSH (expected to lose,
and recorded either way). Keeping the contract narrow means the eval harness and
the benchmark never know which index they hold.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class CandidateIndex(Protocol):
    """Build over a corpus of strings, then return top-k candidates per query.

    ``query`` returns ``(indices, scores)`` each of shape ``(len(queries), k)``,
    where ``indices[i]`` are positions into the built corpus, best first, and
    ``scores[i]`` the matching scores. Ties are broken deterministically by
    ``(score desc, index asc)`` so two runs and two implementations agree.
    """

    def build(self, corpus: Sequence[str]) -> None: ...

    def query(self, queries: Sequence[str], k: int) -> tuple[np.ndarray, np.ndarray]: ...
