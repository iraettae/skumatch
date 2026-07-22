"""The three normalizers must compute the same function, including on non-ASCII.

This is the load-bearing test of the normalization layer. Two implementations that
agree on ASCII and drift on one character in twenty thousand are worse than one
implementation, because the drift is invisible until it moves a recall number. The
alphabet below is drawn from what the 200k index actually contains: registered and
trademark signs, en/em dashes, curly quotes, primes used as inch marks, accented
Latin, a dotless i, a sharp s, a private-use font-icon leak and a superscript
digit - plus Cyrillic, Greek and CJK, which survive folding and must be squeezed
identically by all three.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from skumatch.normalize import normalize_polars, normalize_regex, normalize_translate

# Characters chosen from the measured non-ASCII tail of the corpus, not invented.
_TRAP_CHARS = (
    "®™©°"  # symbols carrying no matching signal
    "–—‐―"  # dashes
    "‘’“”‚„"  # curly quotes and apostrophes
    "′″"  # primes: the inch mark
    "éáàüöäíóèñç"  # accented Latin
    "ıİßøØæÆłÐþđ"  # letters without a canonical decomposition
    ""  # private-use font-icon leakage
    "²³½×·• "  # superscripts, fractions, separators, nbsp
    "АБвгЖ"  # Cyrillic
    "αβΩς"  # Greek
    "日本語"  # CJK
)
_ASCII_CHARS = "abcXYZ019 -_/|.,()[]{}+*&%#@!?'\"\\\t\n"

_text = st.text(alphabet=st.sampled_from(_TRAP_CHARS + _ASCII_CHARS), min_size=0, max_size=40)


@settings(max_examples=400, deadline=None)
@given(st.lists(_text, min_size=1, max_size=12))
def test_three_normalizers_agree(titles: list[str]) -> None:
    """All three implementations produce identical output on arbitrary input."""
    via_translate = [normalize_translate(t) for t in titles]
    via_regex = [normalize_regex(t) for t in titles]
    via_polars = normalize_polars(titles)

    assert via_translate == via_regex
    assert via_translate == via_polars


@settings(max_examples=200, deadline=None)
@given(_text)
def test_normalization_is_idempotent(title: str) -> None:
    """Normalizing an already-normalized string changes nothing."""
    once = normalize_translate(title)
    assert normalize_translate(once) == once


def test_superscript_regression() -> None:
    """The one real-corpus title where the implementations used to diverge.

    Python's ``re`` and the Rust engine behind polars disagreed on whether a
    superscript digit is a word character, so the trailing ``\\b`` of the unit rule
    matched in one and not the other. Punctuation is now squeezed before the unit
    rule runs, which removes the disagreement rather than papering over it.
    """
    title = "KBE 6 mm²[500 meters blue]"
    expected = "kbe 6mm 500 meters blue"
    assert normalize_translate(title) == expected
    assert normalize_regex(title) == expected
    assert normalize_polars([title])[0] == expected


def test_units_are_glued_consistently() -> None:
    """ "64 GB" and "64GB" must land on the same string, in every implementation."""
    for variant in ("SanDisk Cruzer 64 GB", "SanDisk Cruzer 64GB", "SanDisk Cruzer 64gb"):
        assert normalize_translate(variant) == "sandisk cruzer 64gb"
        assert normalize_regex(variant) == "sandisk cruzer 64gb"
        assert normalize_polars([variant])[0] == "sandisk cruzer 64gb"


def test_inch_mark_variants_collapse() -> None:
    """A straight quote, a curly quote and a double prime all mean inches."""
    outputs = {normalize_translate(f"Monitor 27{mark}") for mark in ('"', "”", "″")}
    assert outputs == {"monitor 27"}


def test_camel_case_is_not_split_by_default() -> None:
    """Splitting camelCase measured worse, so the default leaves brands intact.

    "SanDisk" must stay "sandisk" so it still matches a seller who wrote "Sandisk";
    the cost is that a run-together title keeps its glue. The flag remains, because
    the trade-off is real and a different corpus could flip it.
    """
    assert normalize_translate("SanDisk Cruzer") == "sandisk cruzer"
    assert normalize_translate("Louis VuittonReporter") == "louis vuittonreporter"
    assert normalize_translate("Louis VuittonReporter", split_camel=True) == (
        "louis vuitton reporter"
    )


def test_symbols_that_carry_no_signal_are_dropped() -> None:
    assert normalize_translate("Corsair® ML140™ Fan") == "corsair ml140 fan"
