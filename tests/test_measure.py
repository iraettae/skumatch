"""Tests for platform-aware ru_maxrss normalization.

This pins the units, since the baseline already reports peak RSS.
"""

from __future__ import annotations

from skumatch.measure import normalize_maxrss


def test_macos_reports_bytes() -> None:
    assert normalize_maxrss(1000, "darwin") == 1000


def test_linux_reports_kilobytes() -> None:
    assert normalize_maxrss(1000, "linux") == 1000 * 1024


def test_the_two_platforms_differ_by_1024() -> None:
    raw = 123_456
    assert normalize_maxrss(raw, "linux") == normalize_maxrss(raw, "darwin") * 1024
