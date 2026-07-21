"""Tests for the downloader's verification helpers (no network)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from skumatch import data


def test_sha256_of_matches_hashlib(tmp_path: Path) -> None:
    blob = b"wdc block bytes" * 1000
    f = tmp_path / "blob.bin"
    f.write_bytes(blob)
    assert data.sha256_of(f) == hashlib.sha256(blob).hexdigest()


def test_manifest_is_well_formed() -> None:
    assert set(data.TIERS) == {"small", "medium", "large"}
    for tier in data.TIERS.values():
        assert tier.url.startswith("https://data.dws.informatik.uni-mannheim.de/")
        assert tier.url.endswith(".zip")
        assert tier.zip_bytes > 0
        # small/medium are pinned; large is intentionally unpinned for now.
        if tier.name in {"small", "medium"}:
            assert tier.sha256 is not None and len(tier.sha256) == 64


def test_unknown_tier_raises() -> None:
    with pytest.raises(data.DownloadError):
        data.fetch_tier("gigantic", Path("/tmp/nope"))
