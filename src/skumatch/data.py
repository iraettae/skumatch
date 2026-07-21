"""Fetch WDC Block snapshots reproducibly, without redistributing them.

The data host (``data.dws.informatik.uni-mannheim.de``) has two quirks that shape
this module: it does not honour HTTP range requests (so a partial download cannot
be resumed, only refetched whole), and it rate-limits bursts to 429/403. Hence the
whole-file fetch with exponential backoff, and the size + sha256 check afterwards.

We ship this downloader and the pinned hashes instead of the data itself: WDC
grants no redistribution licence over the scraped offers, so rehosting them is not
ours to do. Anyone can reproduce a snapshot byte-for-byte from the manifest below.
"""

from __future__ import annotations

import hashlib
import logging
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_BASE = (
    "https://data.dws.informatik.uni-mannheim.de/largescaleproductcorpus/"
    "data/wdc-block/wdcproducts80cc20rnd050un_block_{tier}_train_s.zip"
)


@dataclass(frozen=True)
class Tier:
    """A WDC Block size tier and its verification anchors.

    ``sha256`` is ``None`` for tiers we have not downloaded and pinned yet; the
    fetcher then verifies size only and warns. It is never silently trusted.
    """

    name: str
    letter: str
    zip_bytes: int
    sha256: str | None

    @property
    def url(self) -> str:
        return _BASE.format(tier=self.letter)

    @property
    def extracted_dirname(self) -> str:
        return f"wdcproducts80cc20rnd050un_block_{self.letter}_train_s"


# Hashes pinned from a verified local download (2026-07-08). tableB row counts:
# small 5,000 / medium 200,000 / large 2,000,000. tableA (queries) and test
# (4,500 pairs) are identical across tiers; only the index grows.
TIERS: dict[str, Tier] = {
    "small": Tier(
        name="small",
        letter="s",
        zip_bytes=2_239_301,
        sha256="dd18af229f14376c50dc63c67f44354bb05d9e7b1ddfde5efdedb85a0edefc88",
    ),
    "medium": Tier(
        name="medium",
        letter="m",
        zip_bytes=39_565_427,
        sha256="4002890144f3960cffb0aa669fdac5021529ac39373d8d11c21ba761c3242c67",
    ),
    "large": Tier(
        name="large",
        letter="l",
        zip_bytes=402_696_302,
        sha256=None,  # not yet downloaded and pinned
    ),
}


class DownloadError(RuntimeError):
    """A snapshot could not be fetched or failed verification."""


def sha256_of(path: Path) -> str:
    """Stream a file through sha256 without loading it into memory."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_to(url: str, dest: Path, *, retries: int, timeout: float) -> None:
    """Download ``url`` to ``dest`` whole, retrying on rate-limit and transient errors."""
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                dest.write_bytes(resp.read())
            return
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            status = getattr(exc, "code", None)
            if attempt == retries:
                raise DownloadError(f"giving up on {url} after {retries} attempts: {exc}") from exc
            backoff = 10 * attempt
            logger.warning(
                "fetch %s failed (attempt %d/%d, status=%s); backing off %ds",
                url,
                attempt,
                retries,
                status,
                backoff,
            )
            time.sleep(backoff)


def fetch_tier(
    tier_name: str,
    cache_dir: Path,
    *,
    force: bool = False,
    retries: int = 5,
    timeout: float = 180.0,
) -> Path:
    """Download, verify and extract one tier; return the extracted directory.

    The zip lands in ``cache_dir`` and is left there (gitignored). A cached zip
    that already matches the pinned size and hash is reused instead of refetched.
    """
    if tier_name not in TIERS:
        raise DownloadError(f"unknown tier {tier_name!r}; known: {sorted(TIERS)}")
    tier = TIERS[tier_name]
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / f"block_{tier.letter}.zip"

    if force or not _cached_ok(zip_path, tier):
        logger.info("downloading %s tier (%d bytes) from %s", tier.name, tier.zip_bytes, tier.url)
        _fetch_to(tier.url, zip_path, retries=retries, timeout=timeout)
        _verify(zip_path, tier)

    extracted = cache_dir / tier.extracted_dirname
    if force or not extracted.is_dir():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(cache_dir)
    return extracted


def _cached_ok(zip_path: Path, tier: Tier) -> bool:
    if not zip_path.is_file() or zip_path.stat().st_size != tier.zip_bytes:
        return False
    if tier.sha256 is None:
        return True
    return sha256_of(zip_path) == tier.sha256


def _verify(zip_path: Path, tier: Tier) -> None:
    size = zip_path.stat().st_size
    if size != tier.zip_bytes:
        raise DownloadError(f"{tier.name}: size {size} != expected {tier.zip_bytes}")
    if tier.sha256 is None:
        logger.warning("%s: no pinned sha256, verified size only", tier.name)
        return
    got = sha256_of(zip_path)
    if got != tier.sha256:
        raise DownloadError(f"{tier.name}: sha256 {got} != expected {tier.sha256}")
