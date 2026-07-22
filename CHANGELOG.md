# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); the project uses Conventional Commits.

## [0.1.0] - 2026-07-22

### Added
- Project scaffolding: uv-managed layout, single `pyproject.toml` config, ruff (lint +
  format), mypy `--strict`, pytest + hypothesis, pre-commit, GitHub Actions CI
  (lint + typecheck + test), Makefile, MIT license.
- ADR-0001: pivot from the EIS (Russian public procurement) dataset to a WDC
  product-matching benchmark, after the ground-truth probe failed on two counts.
  Pinned to WDC Block (`wdcproducts80cc20rnd050un`), the official blocking task.
- ADR-0002: data acquisition + license policy. WDC data has no redistribution
  license, so we ship a downloader + hash manifest + our own labels, not a corpus
  snapshot.
- Ground-truth probe notes: GO verdict on WDC Block, with the confirmed
  moving-recall property, the ready-made N=200k index, and the mandatory
  junk-cluster filter (`cluster_id 2432`).
- Data layer: `skumatch.data` snapshot downloader with a pinned sha256
  manifest, whole-file fetch with backoff (the host has no range-resume and
  rate-limits), and `skumatch.load` with the mandatory sentinel-cluster filter
  applied to both offer tables. `skumatch.typos` + `scripts/make_typos.py`
  generate deterministic synthetic offers for property tests and CI smoke runs.
  CLI stub (`skumatch download` / `match`), `make data` / `make smoke`, and the
  data note (docs/01).
- Human-audit tooling: `skumatch.hardset` selects a stratified audit set
  (hard negatives / hard positives / random-negative control) from WDC's own test
  pairs; `scripts/label_hardset.py` labels them without showing WDC's label (to
  avoid anchoring) and autosaves license-clean verdicts (ids + hash, no text).
  Methodology in docs/hardset-methodology.md.
- Bruteforce baseline (`rapidfuzz.process.cdist`, `workers=-1`) behind a shared
  `CandidateIndex` protocol, with a deterministic `(score desc, index asc)` top-k
  tie-break.
- Retrieval evaluation over `cluster_id` ground truth: recall@1, recall@10 and
  precision@1 in two rows (all retrievable / lexically distant). `make eval`.
- Scaling measurement with randomized run order, cooldowns, repeats and medians,
  plus a fitted extrapolation to 200k/2M flagged as a fit. `make scaling`.
- ADR-0003: the baseline is bipartite O(|A|*|B|), not a self-join O(n^2).
- Peak RSS measured in a fresh child process, with ru_maxrss normalized per
  platform (macOS bytes vs Linux kilobytes).
- Normalizer with three interchangeable implementations (`str.translate` table, one
  compiled alternation regex, polars `replace_many`) proven equivalent by a
  hypothesis property test over a non-ASCII alphabet drawn from the corpus. The
  fold table is measurement-driven; NFKC is deliberately not used.
- `make normbench` races the three; `docs/03` records two refuted hypotheses
  (`str.translate` is the slowest of the three, and splitting camelCase lowers
  recall) and the Python/Rust word-boundary divergence the property test caught.
- Char-n-gram tf-idf index with batched sparse multiplication and deterministic
  top-k, plus a two-stage matcher that re-ranks the index's candidates with
  `token_set_ratio`. On a 20k index the two-stage pipeline beats the dense
  baseline on all four quality metrics at 19x the speed (1.85s against 35.54s).
- `test_free_speedups_bitwise.py` asserts the free speedups really are free:
  every batch size reproduces the single-block result exactly, and `argpartition`
  reproduces a full sort exactly.
- Profiling notes (docs/04): native flamegraph from a Linux container, and the
  finding that a profiler running behind its sampling rate misattributed 92% of
  runtime to a function that direct timing puts at 1.4%.
- `make profile` builds the container and records the native flamegraph.
- Pareto sweep of the idf threshold (`make pareto`), benchmarked against ING's
  sparse_dot_topn at matching settings. The threshold turns out to have a free
  region and a paid one: up to 5.0 it is both faster and more accurate, past it
  recall collapses. Default set to the measured optimum.
- Proof tests: peak RSS stays bounded by the batch rather than the query count
  (measured in a child process; removing batching costs 3x memory), and a quality
  gate on synthetic data that is shown to fail when the threshold is pushed into
  the destructive region.
- Free-threading experiment across 3.12, 3.14 and 3.14t, separating the interpreter
  version effect (1.79x) from removing the GIL (1.04x single-thread, 2.31x on four
  threads). Warm-up runs added after their absence reversed the conclusion.
- CI benchmark job gating on cachegrind instruction counts as a ratio between two
  paths measured in the same run (ADR-0004).
- README with the results table, the free-versus-paid split, prior art including
  where this implementation loses, and Limitations.
- docs/08: the refuted assumptions and the two occasions the measurement misled.

