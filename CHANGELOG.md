# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); the project uses Conventional Commits.

## [Unreleased]

### Added
- Project scaffolding: uv-managed layout, single `pyproject.toml` config, ruff (lint +
  format), mypy `--strict`, pytest + hypothesis, pre-commit, GitHub Actions CI
  (lint + typecheck + test), Makefile, MIT license.
- ADR-0001: pivot from the EIS (Russian public procurement) dataset to a WDC
  product-matching benchmark, after the stage-1 kill-switch fired on two counts.
  Pinned to WDC Block (`wdcproducts80cc20rnd050un`), the official blocking task.
- ADR-0002: data acquisition + license policy. WDC data has no redistribution
  license, so we ship a downloader + hash manifest + our own labels, not a corpus
  snapshot.
- Stage-1 ground-truth probe notes: GO verdict on WDC Block, with the confirmed
  moving-recall property, the ready-made N=200k index, and the mandatory
  junk-cluster filter (`cluster_id 2432`).
- Data layer (stage 2): `skumatch.data` snapshot downloader with a pinned sha256
  manifest, whole-file fetch with backoff (the host has no range-resume and
  rate-limits), and `skumatch.load` with the mandatory sentinel-cluster filter
  applied to both offer tables. `skumatch.typos` + `scripts/make_typos.py`
  generate deterministic synthetic offers for property tests and CI smoke runs.
  CLI stub (`skumatch download` / `match`), `make data` / `make smoke`, and the
  data note (docs/01).
- Human-audit tooling (stage 3): `skumatch.hardset` selects a stratified audit set
  (hard negatives / hard positives / random-negative control) from WDC's own test
  pairs; `scripts/label_hardset.py` labels them without showing WDC's label (to
  avoid anchoring) and autosaves license-clean verdicts (ids + hash, no text).
  Methodology in docs/hardset-methodology.md.
