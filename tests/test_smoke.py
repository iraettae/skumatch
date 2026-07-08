"""Smoke test: the package imports and exposes its version.

This is scaffolding, not a proof test. The load-bearing tests (normalizer
equivalence, free-speedup bitwise identity, memory-bounded query, recall gate,
maxrss units) arrive with the stages that create them and each must go red when
its fix is removed.
"""

from __future__ import annotations

import skumatch


def test_version_is_exposed() -> None:
    assert skumatch.__version__
