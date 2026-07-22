"""Measurement primitives, kept honest across platforms.

The one that bites: ``getrusage`` reports ``ru_maxrss`` in *bytes* on macOS and in
*kilobytes* on Linux. A benchmark that forgets this is wrong by a factor of 1024 on
whichever platform the reviewer happens to use. The randomization / median / IQR
harness builds on this module; here are the pieces the baseline already needs.
"""

from __future__ import annotations

import sys


def normalize_maxrss(raw: int, platform: str) -> int:
    """Convert a raw ``ru_maxrss`` reading to bytes for the given ``sys.platform``.

    macOS (``darwin``) already reports bytes; Linux reports kilobytes. Passing the
    platform in (rather than reading it) is what makes this testable on both.
    """
    if platform == "darwin":
        return raw
    return raw * 1024


def current_platform() -> str:
    return sys.platform
