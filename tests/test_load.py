"""Tests for the WDC Block loader, centred on the sentinel-cluster filter."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from skumatch.load import (
    DEFAULT_MAX_CLUSTER_SIZE,
    DroppedCluster,
    filter_junk_clusters,
    read_offers,
    read_pairs,
)


def _offers(cluster_ids: list[int]) -> pl.DataFrame:
    n = len(cluster_ids)
    return pl.DataFrame(
        {
            "id": list(range(n)),
            "brand": [None] * n,
            "title": [f"item {i}" for i in range(n)],
            "description": [None] * n,
            "price": [None] * n,
            "cluster_id": cluster_ids,
            "pricecurrency": [None] * n,
            "page_url": [None] * n,
        }
    )


def test_filter_drops_the_oversized_cluster() -> None:
    # cluster 99 is the sentinel (60 offers); 1 and 2 are legit small clusters.
    offers = _offers([99] * 60 + [1, 1, 2])
    kept, dropped = filter_junk_clusters(offers, max_cluster_size=DEFAULT_MAX_CLUSTER_SIZE)

    assert dropped == (DroppedCluster(cluster_id=99, size=60),)
    assert 99 not in kept["cluster_id"].to_list()
    assert set(kept["cluster_id"].to_list()) == {1, 2}
    assert kept.height == 3


def test_filter_is_a_noop_when_nothing_is_oversized() -> None:
    offers = _offers([1, 1, 2, 3, 3, 3])
    kept, dropped = filter_junk_clusters(offers, max_cluster_size=DEFAULT_MAX_CLUSTER_SIZE)

    assert dropped == ()
    assert kept.height == offers.height


def test_filter_reports_multiple_sentinels_largest_first() -> None:
    offers = _offers([7] * 70 + [8] * 55 + [3, 3])
    _, dropped = filter_junk_clusters(offers, max_cluster_size=DEFAULT_MAX_CLUSTER_SIZE)

    assert [d.cluster_id for d in dropped] == [7, 8]  # 70 before 55


def test_read_offers_pins_dtypes(tmp_path: Path) -> None:
    csv = tmp_path / "tableB.csv"
    csv.write_text(
        "id,brand,title,description,price,cluster_id,pricecurrency,page_url\n"
        "0,,Sony WH-1000XM3,,319.99,1,,\n"
        "1,Sony,Sony WH-1000XM3 Wireless,,not-a-number,1,EUR,http://x\n"
    )
    df = read_offers(csv)

    assert df.schema["cluster_id"] == pl.Int64
    assert df.schema["id"] == pl.Int64
    # price stays a string: the raw column mixes numbers and junk.
    assert df.schema["price"] == pl.String
    assert df.height == 2


def test_read_pairs_pins_dtypes(tmp_path: Path) -> None:
    csv = tmp_path / "test.csv"
    csv.write_text(
        "ltable_id,rtable_id,label,cluster_id_left,cluster_id_right,pair_id\n"
        "1169,3807,0,1706093,416206,27135511#47170333\n"
    )
    df = read_pairs(csv)

    assert df.schema["label"] == pl.Int64
    assert df.schema["pair_id"] == pl.String
    assert df.row(0, named=True)["pair_id"] == "27135511#47170333"
