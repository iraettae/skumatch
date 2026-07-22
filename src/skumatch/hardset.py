"""Select and persist a small human-audit set over WDC Block's own labels.

The audit set is deliberately small (~50-100 pairs). WDC Block's built-in 80cc
split already carries the moving metric, so what a human adds here is (a) a
measurement of WDC's own ~4% label noise and (b) a license-clean, publishable
artifact.

Two files, deliberately split:
- the *candidate* file carries the offer titles (so a human can judge) and is
  gitignored, because those titles are scraped third-party text we may not
  redistribute (ADR-0002);
- the *hardset* file carries only integer ids, the WDC label, the verdict, who
  produced it, and a hash of the titles for join verification - no text - so it is
  ours to publish and users join it against their own download.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from skumatch.load import BlockDataset

_SEP = "␟"  # unit separator, unlikely to occur in a title


@dataclass(frozen=True)
class AuditCandidate:
    """One pair queued for human audit, with the titles needed to judge it."""

    pair_id: str
    ltable_id: int
    rtable_id: int
    left_title: str
    right_title: str
    wdc_label: int
    stratum: str
    title_hash: str


@dataclass(frozen=True)
class Verdict:
    """One verdict, license-clean: ids, WDC label, verdict, title hash. No text.

    ``annotator`` is not decoration. A verdict produced by a model measures
    model-versus-WDC disagreement, which is a different quantity from
    human-versus-WDC disagreement and a much weaker claim. Recording which one this
    is keeps the two from being confused later, by anyone including the author.
    """

    pair_id: str
    ltable_id: int
    rtable_id: int
    wdc_label: int
    verdict: str  # "same" | "different" | "unsure"
    title_hash: str
    annotator: str = "human"


def title_hash(left: str, right: str) -> str:
    """Stable short hash of a title pair, for joining a verdict to a re-download."""
    return hashlib.sha256(f"{left}{_SEP}{right}".encode()).hexdigest()[:16]


def token_jaccard(left: str, right: str) -> float:
    """Cheap whitespace-token Jaccard, only to *rank* candidates by difficulty."""
    a = set(left.lower().split())
    b = set(right.lower().split())
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _title_map(frame: object, id_col: str) -> dict[int, str]:
    # frame is a polars DataFrame; kept as object to avoid importing pl at the seam.
    ids = frame[id_col].to_list()  # type: ignore[index]
    titles = frame["title"].to_list()  # type: ignore[index]
    return {int(i): (t or "") for i, t in zip(ids, titles, strict=True)}


def select_audit_candidates(
    dataset: BlockDataset,
    k_per_stratum: int = 25,
    seed: int = 13,
) -> list[AuditCandidate]:
    """Pick a stratified audit set from the fixed test pairs.

    Three strata, each the place where WDC's own labels are most worth checking:
    - ``hard_negative``: label 0 with the highest title overlap (are these secretly
      the same product?);
    - ``hard_positive``: label 1 with the lowest title overlap (are these secretly
      different, or a real MPN-only match?);
    - ``random_negative``: a label-0 control, to estimate baseline noise.
    """
    left_titles = _title_map(dataset.table_a, "id")
    right_titles = _title_map(dataset.table_b, "id")

    scored: list[tuple[float, int, int, int, str]] = []
    for row in dataset.test.iter_rows(named=True):
        lid, rid = int(row["ltable_id"]), int(row["rtable_id"])
        lt, rt = left_titles.get(lid), right_titles.get(rid)
        if lt is None or rt is None:  # id fell to the sentinel filter
            continue
        scored.append((token_jaccard(lt, rt), lid, rid, int(row["label"]), str(row["pair_id"])))

    negatives = [s for s in scored if s[3] == 0]
    positives = [s for s in scored if s[3] == 1]
    hard_neg = sorted(negatives, key=lambda s: s[0], reverse=True)[:k_per_stratum]
    hard_pos = sorted(positives, key=lambda s: s[0])[:k_per_stratum]
    rng = Random(seed)
    rand_neg = rng.sample(negatives, min(k_per_stratum, len(negatives)))

    out: list[AuditCandidate] = []
    for stratum, rows in (
        ("hard_negative", hard_neg),
        ("hard_positive", hard_pos),
        ("random_negative", rand_neg),
    ):
        for _, lid, rid, label, pair_id in rows:
            lt, rt = left_titles[lid], right_titles[rid]
            out.append(
                AuditCandidate(
                    pair_id=pair_id,
                    ltable_id=lid,
                    rtable_id=rid,
                    left_title=lt,
                    right_title=rt,
                    wdc_label=label,
                    stratum=stratum,
                    title_hash=title_hash(lt, rt),
                )
            )
    return out


def write_candidates(candidates: list[AuditCandidate], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in candidates:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def read_candidates(path: Path) -> list[AuditCandidate]:
    with path.open(encoding="utf-8") as fh:
        return [AuditCandidate(**json.loads(line)) for line in fh if line.strip()]


def load_verdicts(path: Path) -> dict[str, Verdict]:
    """Load existing verdicts keyed by ``pair_id`` (empty if the file is absent)."""
    if not path.is_file():
        return {}
    out: dict[str, Verdict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out[json.loads(line)["pair_id"]] = Verdict(**json.loads(line))
    return out


def append_verdict(path: Path, verdict: Verdict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(verdict), ensure_ascii=False) + "\n")
