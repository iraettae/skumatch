"""Load WDC Block CSVs into typed polars frames, and strip the sentinel cluster.

WDC Block ships five CSVs per tier: ``tableA`` (queries), ``tableB`` (the index
that scales 5k / 200k / 2M), and ``test`` / ``train`` / ``valid`` pair files.
Offer rows carry a ``cluster_id``; two offers match iff they share one. That makes
one cluster load-bearing and dangerous: ``cluster_id`` 2432 is a catch-all bucket
of ~492 unrelated offers (verified: 80 brands, from toner to GPUs to storage
boxes). Left in, it fabricates C(492, 2) ~= 120k false positive pairs and silently
poisons every recall number. Dropping oversized clusters is therefore not
cosmetic; it is a correctness step, and it is logged, never silent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)

# Offer tables (tableA / tableB). price stays a string on purpose: the raw column
# mixes "319.99", "346.00" and non-numeric junk, so ~6% would not parse as a
# number. We keep it verbatim and let a later layer decide what to do with it.
OFFER_SCHEMA: dict[str, pl.DataType] = {
    "id": pl.Int64(),
    "brand": pl.String(),
    "title": pl.String(),
    "description": pl.String(),
    "price": pl.String(),
    "cluster_id": pl.Int64(),
    "pricecurrency": pl.String(),
    "page_url": pl.String(),
}

# Pair tables (test / train / valid). label == 1 iff the two clusters are equal.
PAIR_SCHEMA: dict[str, pl.DataType] = {
    "ltable_id": pl.Int64(),
    "rtable_id": pl.Int64(),
    "label": pl.Int64(),
    "cluster_id_left": pl.Int64(),
    "cluster_id_right": pl.Int64(),
    "pair_id": pl.String(),
}

# A real product cluster in WDC Block holds at most 8 offers (measured on the 200k
# index: sizes run 492, 8, 8, 7, ...). Anything an order of magnitude larger is the
# sentinel catch-all, not a product. The default sits well above the legit max and
# far below the sentinel, so the rule survives a differently-sized tier.
DEFAULT_MAX_CLUSTER_SIZE = 50


@dataclass(frozen=True)
class DroppedCluster:
    """A cluster removed by :func:`filter_junk_clusters`, kept for the audit log."""

    cluster_id: int
    size: int


@dataclass(frozen=True)
class BlockDataset:
    """One loaded WDC Block tier, index already de-junked."""

    table_a: pl.DataFrame
    table_b: pl.DataFrame
    test: pl.DataFrame
    dropped: tuple[DroppedCluster, ...]


def read_offers(path: Path) -> pl.DataFrame:
    """Read an offer table (tableA / tableB) with a pinned schema."""
    return pl.read_csv(path, schema_overrides=OFFER_SCHEMA)


def read_pairs(path: Path) -> pl.DataFrame:
    """Read a pair table (test / train / valid) with a pinned schema."""
    return pl.read_csv(path, schema_overrides=PAIR_SCHEMA)


def filter_junk_clusters(
    offers: pl.DataFrame,
    max_cluster_size: int = DEFAULT_MAX_CLUSTER_SIZE,
) -> tuple[pl.DataFrame, tuple[DroppedCluster, ...]]:
    """Drop clusters larger than ``max_cluster_size`` and report what went.

    Returns the filtered frame and the dropped clusters (largest first). Every
    drop is logged at INFO: a silent cap here would read as "clean data" when it
    is anything but.
    """
    counts = offers.group_by("cluster_id").len()
    oversized = counts.filter(pl.col("len") > max_cluster_size)
    dropped = tuple(
        sorted(
            (
                DroppedCluster(cluster_id=int(row["cluster_id"]), size=int(row["len"]))
                for row in oversized.iter_rows(named=True)
            ),
            key=lambda d: d.size,
            reverse=True,
        )
    )
    for d in dropped:
        logger.info(
            "dropping oversized cluster %d (%d offers, likely sentinel)", d.cluster_id, d.size
        )

    if not dropped:
        return offers, ()
    junk_ids = [d.cluster_id for d in dropped]
    kept = offers.filter(~pl.col("cluster_id").is_in(junk_ids))
    return kept, dropped


def load_block(
    root: Path,
    max_cluster_size: int = DEFAULT_MAX_CLUSTER_SIZE,
) -> BlockDataset:
    """Load one extracted WDC Block tier directory into a :class:`BlockDataset`.

    ``root`` is the directory holding ``tableA.csv`` / ``tableB.csv`` / ``test.csv``
    (the ``..._block_<tier>_train_s`` folder produced by the downloader). The
    sentinel filter is applied to both offer tables so retrieval ground truth built
    from ``cluster_id`` cannot be poisoned.
    """
    table_a_raw = read_offers(root / "tableA.csv")
    table_b_raw = read_offers(root / "tableB.csv")
    test = read_pairs(root / "test.csv")

    table_a, dropped_a = filter_junk_clusters(table_a_raw, max_cluster_size)
    table_b, dropped_b = filter_junk_clusters(table_b_raw, max_cluster_size)

    dropped = tuple(sorted({*dropped_a, *dropped_b}, key=lambda d: d.size, reverse=True))
    return BlockDataset(table_a=table_a, table_b=table_b, test=test, dropped=dropped)
