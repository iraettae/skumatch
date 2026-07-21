"""Tests for audit-candidate selection and license-clean verdict persistence."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from skumatch.hardset import (
    Verdict,
    append_verdict,
    load_verdicts,
    select_audit_candidates,
    title_hash,
    token_jaccard,
)
from skumatch.load import BlockDataset


def _dataset() -> BlockDataset:
    table_a = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "title": [
                "sony wh 1000 xm3",
                "apple usb c cable",
                "nikon d3500 dslr",
                "hp toner 12a",
            ],
        }
    )
    table_b = pl.DataFrame(
        {
            "id": [10, 20, 30, 40],
            "title": [
                "sony wh 1000 xm3 black",
                "logitech mouse",
                "nikon d3500",
                "hp toner 12a black",
            ],
        }
    )
    test = pl.DataFrame(
        {
            "ltable_id": [1, 2, 3, 4, 99],
            "rtable_id": [10, 20, 30, 40, 10],
            "label": [0, 0, 1, 1, 0],
            "pair_id": ["1#10", "2#20", "3#30", "4#40", "99#10"],
        }
    )
    return BlockDataset(table_a=table_a, table_b=table_b, test=test, dropped=())


def test_token_jaccard() -> None:
    assert token_jaccard("a b c", "a b c") == 1.0
    assert token_jaccard("a b", "c d") == 0.0
    assert token_jaccard("a b c d", "a b c e") == 3 / 5


def test_title_hash_is_stable_and_order_sensitive() -> None:
    assert title_hash("left", "right") == title_hash("left", "right")
    assert title_hash("left", "right") != title_hash("right", "left")


def test_select_strata_and_ranking() -> None:
    cands = select_audit_candidates(_dataset(), k_per_stratum=1, seed=0)
    by_stratum = {c.stratum: c for c in cands}

    assert set(by_stratum) == {"hard_negative", "hard_positive", "random_negative"}
    # highest-overlap negative is the Sony pair; lowest-overlap positive is the Nikon pair.
    assert by_stratum["hard_negative"].pair_id == "1#10"
    assert by_stratum["hard_negative"].wdc_label == 0
    assert by_stratum["hard_positive"].pair_id == "3#30"
    assert by_stratum["hard_positive"].wdc_label == 1
    # the pair referencing the missing id 99 is skipped, not crashed on.
    assert all(c.ltable_id != 99 for c in cands)


def test_verdict_round_trip_has_no_titles(tmp_path: Path) -> None:
    path = tmp_path / "hardset.jsonl"
    v = Verdict(
        pair_id="1#10",
        ltable_id=1,
        rtable_id=10,
        wdc_label=0,
        verdict="different",
        title_hash="abc123",
    )
    append_verdict(path, v)

    loaded = load_verdicts(path)
    assert loaded["1#10"] == v
    # the persisted file must not carry title text or title columns (license-clean);
    # only a title_hash is allowed.
    text = path.read_text()
    assert "left_title" not in text
    assert "right_title" not in text
    assert "sony" not in text.lower()
    assert "title_hash" in text
