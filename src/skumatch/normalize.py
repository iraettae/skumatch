"""Three implementations of one normalizer, so they can be raced and cross-checked.

The character folding is the part that differs between implementations - a
``str.translate`` ordinal table, a single compiled alternation regex, and polars'
``replace_many`` (Rust, over a whole column). Everything else is shared, so a
benchmark compares mechanisms rather than different functions, and a property test
can assert all three agree.

The fold table is driven by what is actually in the data, not by what looks
plausible. Measured over the 200k-offer index: 95.4% of titles are pure ASCII, and
the non-ASCII tail is dominated by (R) 2404, (TM) 1223, en-dash 1119, right double
quote 760, e-acute 664, right single quote 570.

NFKC is the obvious answer and it is the wrong one here. It touches only 0.88% of
titles and fixes none of the top offenders: (R), en-dash and curly quotes all
survive it unchanged. It also splits U+2033 DOUBLE PRIME into two U+2032 PRIME, so
after NFKC an inch mark still does not equal a plain quote - it merely becomes two
characters that do not equal it. Hence an explicit table.

Case folding uses ``str.lower``, not ``str.casefold``: they differ on 112 of 200k
titles (0.056%), and ``lower`` is what polars' ``to_lowercase`` implements, so
picking it keeps the three implementations honestly comparable rather than papering
over a real divergence.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

# Units that appear glued or spaced in the data ("64GB" 16232 titles vs "64 GB"
# 5335). Canonical form is glued: it is the majority spelling and it keeps the
# number and its unit inside one char-n-gram window.
_UNITS = ("gb", "tb", "mb", "kb", "ml", "kg", "mm", "cm", "inch", "in", "hz", "w", "v")

_UNIT_RE = re.compile(rf"(\d)\s+({'|'.join(_UNITS)})\b")
_CAMEL_RE = re.compile(r"([a-z])([A-Z])")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _build_fold() -> dict[str, str]:
    """Single-character replacements, shared by all three implementations."""
    fold: dict[str, str] = {
        # quotes and primes: the inch mark shows up as ", '', U+2032 and U+2033
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "′": "'",
        "″": '"',
        # dashes
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        "―": "-",
        # spaces and separators
        " ": " ",
        " ": " ",
        " ": " ",
        "·": " ",
        "•": " ",
        # symbols that carry no matching signal
        "®": "",
        "™": "",
        "©": "",
        "°": "",
        # multiplication sign is a size separator: 3x6m
        "×": "x",
        # letters with no canonical decomposition
        "ß": "ss",
        "æ": "ae",
        "Æ": "ae",
        "ø": "o",
        "Ø": "o",
        "ı": "i",
        "İ": "i",
        "ł": "l",
        "Ł": "l",
        "þ": "th",
        "Þ": "th",
        "ð": "d",
        "Ð": "d",
        "đ": "d",
    }
    # Accented Latin -> ASCII base, generated rather than hand-listed so the table
    # cannot drift: e-acute 664, a-acute 220, a-grave 180, u-diaeresis 162 ...
    for cp in range(0xC0, 0x250):
        ch = chr(cp)
        if ch in fold:
            continue
        decomposed = unicodedata.normalize("NFD", ch)
        base = decomposed[0]
        if (
            base.isascii()
            and base.isalpha()
            and all(unicodedata.combining(c) for c in decomposed[1:])
        ):
            fold[ch] = base
    # Private-use area: font-icon leakage (U+F004 alone appears in 111 titles).
    for cp in range(0xE000, 0xF900):
        fold.setdefault(chr(cp), "")
    return fold


FOLD: dict[str, str] = _build_fold()
# Keys stay single characters on purpose: str.translate only accepts ordinals, so a
# multi-character key would silently make one implementation diverge from the other
# two. Values may be longer (sharp s -> ss).
assert all(len(k) == 1 for k in FOLD), "fold keys must be single characters"

_TRANSLATE_TABLE: dict[int, str] = {ord(k): v for k, v in FOLD.items()}
_FOLD_RE = re.compile("|".join(re.escape(k) for k in FOLD))


# Whether to split camelCase. Two-sided, so it was settled by measurement rather
# than taste: splitting rescues run-together titles like "Louis VuittonReporter",
# but it also turns the brand "SanDisk" into "san disk", which then fails to match
# a seller who wrote "Sandisk". 13306 of 200000 titles contain a camelCase boundary,
# which made splitting look obviously right; the eval disagreed. On a 40k index,
# recall@10 was 0.8271 with splitting off against 0.8231 with it on, and the
# lexically distant slice 0.5223 against 0.5075. Off wins on every metric, so off it
# is. See docs/03.
SPLIT_CAMEL = False


def _structure(text: str, split_camel: bool) -> str:
    """Shared steps: camelCase split, lowercase, punctuation squeeze, unit gluing.

    Order is load-bearing. Punctuation is squeezed to spaces *before* the unit rule
    runs, so that rule only ever sees ``[a-z0-9 ]``. That is not tidiness: the unit
    rule ends in ``\\b``, and Python's ``re`` and the Rust engine behind polars
    disagree about whether a superscript digit is a word character. On the real
    index that divergence hit exactly one title in 20000 ("KBE 6 mm2[500 meters
    blue]"), where one implementation glued "6mm" and the other did not. Restricting
    the alphabet first removes the disagreement instead of patching around it.
    """
    if split_camel:
        text = _CAMEL_RE.sub(r"\1 \2", text)
    text = text.lower()
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _UNIT_RE.sub(r"\1\2", text)
    return text.strip()


def normalize_translate(text: str, split_camel: bool = SPLIT_CAMEL) -> str:
    """Fold via ``str.translate`` with an ordinal table (a C-level table lookup)."""
    return _structure(text.translate(_TRANSLATE_TABLE), split_camel)


def normalize_regex(text: str, split_camel: bool = SPLIT_CAMEL) -> str:
    """Fold via one compiled alternation regex, replacing through the same table."""
    return _structure(_FOLD_RE.sub(lambda m: FOLD[m.group(0)], text), split_camel)


def normalize_polars(titles: Sequence[str], split_camel: bool = SPLIT_CAMEL) -> list[str]:
    """Fold via polars ``replace_many`` (Rust, whole column at once).

    Columnar by nature: this is the point of including it. The shared structural
    steps are expressed as polars operations too, so the whole pass stays in Rust.

    polars is imported here rather than at module scope so the two pure-Python
    normalizers stay importable on interpreters polars has no wheel for - the
    free-threaded build being the case that forced this.
    """
    import polars as pl  # noqa: PLC0415

    patterns = list(FOLD)
    replacements = [FOLD[p] for p in patterns]
    series = pl.Series("title", list(titles), dtype=pl.String)
    folded = series.str.replace_many(patterns, replacements)
    if split_camel:
        folded = folded.str.replace_all(r"([a-z])([A-Z])", "${1} ${2}")
    out = (
        folded.str.to_lowercase()
        .str.replace_all(r"[^a-z0-9]+", " ")
        .str.replace_all(rf"(\d)\s+({'|'.join(_UNITS)})\b", "${1}${2}")
        .str.strip_chars()
    )
    return list(out)
