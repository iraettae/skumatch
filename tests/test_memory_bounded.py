"""Batching must bound peak memory by the batch, not by the number of queries.

The claim under test: the similarity product only ever exists one batch at a time,
so running ten times as many queries against the same corpus must not cost ten
times the memory. If batching were removed, the product would be materialised for
every query at once and peak memory would track the query count.

Measured in a child process on purpose. An allocator does not hand its arena back
to the OS, so a second measurement inside one process inherits the first one's high
water mark and the comparison becomes meaningless.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

_WORKER = textwrap.dedent(
    """
    import json, resource, sys
    from skumatch.measure import normalize_maxrss
    from skumatch.tfidf import TfidfTopKIndex

    n_queries = int(sys.argv[1])
    batch = None if sys.argv[2] == "none" else int(sys.argv[2])

    corpus = [f"widget model {i} blue steel 64gb" for i in range(4000)]
    queries = [f"widget model {i % 4000} blue steel" for i in range(n_queries)]

    index = TfidfTopKIndex(min_idf=0.0, batch_size=batch)
    index.build(corpus)
    index.query(queries, k=10)
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"peak_rss_bytes": normalize_maxrss(raw, sys.platform)}))
    """
)


def _peak_rss(n_queries: int, batch: str) -> int:
    proc = subprocess.run(
        [sys.executable, "-c", _WORKER, str(n_queries), batch],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(json.loads(proc.stdout.strip().splitlines()[-1])["peak_rss_bytes"])


@pytest.mark.slow
def test_query_peak_rss_is_bounded_by_batch_not_query_count() -> None:
    """Ten times the queries, same corpus, same batch: memory must not follow."""
    small = _peak_rss(200, "256")
    large = _peak_rss(2000, "256")

    growth = (large - small) / small
    # The index and the inputs themselves grow a little; the similarity product
    # must not. A 10x query count is allowed well under 2x memory.
    assert growth < 1.0, f"peak RSS grew {growth:.2f}x with 10x queries - batching is not bounding"


@pytest.mark.slow
def test_removing_batching_costs_more_memory() -> None:
    """The guard rail: without batching the same work needs measurably more."""
    batched = _peak_rss(4000, "256")
    unbatched = _peak_rss(4000, "none")

    assert unbatched > batched, (
        f"unbatched ({unbatched}) should exceed batched ({batched}); "
        "if this fails, batching is not doing what the docs claim"
    )
