# skumatch

Fuzzy product matching where speedups are split into **free** (the answer is bitwise
identical) and **paid** (the answer gets worse), and the paid ones have their cost measured
in recall.

[![CI](https://github.com/iraettae/skumatch/actions/workflows/ci.yml/badge.svg)](https://github.com/iraettae/skumatch/actions/workflows/ci.yml)

---

## The problem

Loading a supplier's price list into your own system means matching their names to yours.
`"Cruzer Force USB flash drive 16 GB"` and `"Sandisk USB Flash 16GB Cruzer Force"` are the same
product; `"Cruzer Glide 64GB"` is not. The usual fix is a nested loop with a fuzzy scorer, and
at 4,379 queries against a 200,000-offer catalogue that is 8.8×10⁸ comparisons.

## Results

Two-stage pipeline (char-3-gram tf-idf index proposing 50 candidates, `token_set_ratio`
re-ranking them) on the WDC Block benchmark, Apple M4, Python 3.12:

| index size | wall time | peak RSS | recall@1 | recall@10 | recall@10 (hard slice) |
|-----------:|----------:|---------:|---------:|----------:|-----------------------:|
| 20,000 | 0.90 s | 385 MB | 0.3198 | 0.8348 | 0.5540 |
| 50,000 | 1.65 s | 538 MB | 0.3188 | 0.8302 | 0.5411 |
| 100,000 | 2.93 s | 717 MB | 0.3180 | 0.8251 | 0.5233 |
| **199,508** | **5.22 s** | 1048 MB | 0.3175 | 0.8152 | 0.4965 |
| dense baseline @ 199,508 | *459 s* | — | — | — | — |

The baseline row is an **extrapolation**, not a measurement: `t = 2.30×10⁻³ · n`, R² = 0.9973,
fitted on measured points at 5k/10k/20k/40k. It is never run at full size, so no "×N faster"
claim is made against it without this note attached.

At a matched 20,000-row index where both were measured, the pipeline beats the dense baseline
on every quality metric while running 19× faster (1.85 s against 35.54 s).

*Environment: Apple M4 (4 performance + 6 efficiency cores), 16 GB, macOS 26.5. Medians of
repeated runs in randomized order after discarded warm-ups. Absolute numbers will differ on
your machine; the ratios are the point.*

## Free speedups against paid ones

This split is the whole project. Free speedups are proved bitwise, not asserted.

| Free — answer is bitwise identical | Proof |
|---|---|
| Batched sparse multiply instead of one global product | Batch sizes 1, 2, 3, 5 and 64 reproduce the single-block result exactly (`test_free_speedups_bitwise.py`) |
| `argpartition` instead of a full sort | Reproduces the exact sort exactly, with a `(score desc, index asc)` tie-break |
| Normalizing before matching | recall@10 rises 0.7415 → 0.8271; the answer changes for the better and costs 0.05% of runtime |

| Paid — answer gets worse | Measured price |
|---|---|
| `min_idf` past 5.0 | recall@10 on the hard slice: 0.5966 → 0.4718 at 7.0 → 0.0040 at 10.0 |
| `min_idf` up to 5.0 | **no price at all** — 2.8× faster *and* recall 0.5709 → 0.5966 |
| top-k truncation | a true match ranked k+1 is lost; k=10 throughout |

That second row is the finding worth stating plainly: the idf threshold was assumed to be a
straight quality-for-speed trade and it is not. It has a free region and a paid one, and the
boundary is measurable. See [docs/06](docs/06-idf-curve.md) and `bench/pareto.png`.

## Quick start

```sh
uv sync
make data      # download + verify the WDC Block snapshot against a pinned sha256
make eval      # recall@1 / recall@10 / precision@1, two rows
make pareto    # sweep the idf threshold, write the curve
```

## How it works

Four layers, each replaceable behind one `CandidateIndex` protocol and benched on its own:

1. **load** — WDC Block CSVs, with a mandatory sentinel-cluster filter. `cluster_id` 2432 is a
   catch-all of 492 unrelated offers; left in, it fabricates ~120k false positive pairs.
2. **normalize** — three interchangeable implementations (`str.translate` table, one compiled
   regex, polars `replace_many`) proved equivalent by a property test over a non-ASCII alphabet.
3. **index** — char 3-gram tf-idf, batched sparse multiply, deterministic top-k.
4. **score** — `token_set_ratio` re-ranks only the candidates the index proposed.

## Measurement methodology

- Medians over repeated runs in **randomized order** with cooldowns, after discarded warm-up
  runs. Both disciplines were added because their absence produced wrong answers, not as
  ceremony — see [docs/02](docs/02-baseline-and-scaling.md) and [docs/07](docs/07-free-threading.md).
- Peak RSS is read in a **fresh child process**: an allocator does not return its arena, so a
  second in-process measurement inherits the first one's high-water mark. `ru_maxrss` is
  normalized per platform (bytes on macOS, kilobytes on Linux).
- CI gates **instruction count**, never wall time. Shared runners vary more than 10% run to
  run; a flapping job gets switched off, which is worse than no gate. The gate compares two
  paths measured in the same run rather than a pinned constant, because absolute counts depend
  on the runner's build — 2.17× on linux/amd64 against 3.13× on linux/arm64 for the same code.
  See [ADR-0004](docs/adr/0004-ci-gates.md).
- Every number here is reproducible by a `make` target in this repository.

## Prior art, and where we lose

[`sparse_dot_topn`](https://github.com/ing-bank/sparse_dot_topn) (ING) does exactly this
multiply-and-truncate, and `string_grouper` and `PolyFuzz` build on it.

**It beats this implementation**: 0.47 s against 0.53 s at identical settings, with the same
recall. It fuses the product with the truncation in C++ and never builds the sparse row before
truncating it. Measured at both threshold settings so the comparison is not a configuration
trick.

## Limitations

- Both sides of the match are scraped web offers, not a clean catalogue against a dirty price
  list. There is no canonical right-hand side.
- The 200k index mixes product categories; WDC Block carries no category column.
- The dense baseline at 200k/2M is extrapolated, never measured.
- Ground truth is WDC's `cluster_id`. An audit of 75 stratified pairs disagreed with it on the
  unbiased control stratum in 1 of 25 cases — 4%, matching the authors' own estimate — so a
  recall@1 near 0.32 should not be read purely as tool error. Those verdicts were produced by a
  model, not a human, and are labelled as such in `data/hardset.jsonl`.
- `min_idf` is an absolute threshold while idf scales with log(N), so it needs recalibrating
  per corpus size. A df fraction would have been scale-invariant.
- No Rust: three Python normalizers were measured first, and polars (already Rust) won by 3.86×
  over the best pure-Python one, so an extension was never justified.

## What did not work

[docs/08](docs/08-what-did-not-work.md) collects the refuted assumptions and the two occasions
where the measurement itself misled: a thermally inflated scaling exponent, and a missing
warm-up that reversed an experiment's conclusion. It is the most useful file here.

## Data

Not in git and not redistributed: WDC grants no redistribution licence over the scraped
offers. This repo ships a downloader and a pinned sha256 manifest instead, so anyone can
reproduce the exact snapshot. See [ADR-0002](docs/adr/0002-data-acquisition-and-license.md).

## Tests

```sh
make test              # unit + property tests
make instructions      # the instruction-count gate, in a container
```

The load-bearing tests are the ones that go red when their fix is removed: normalizer
equivalence, bitwise-identical free speedups, memory bounded by batch rather than query count,
and a recall gate paired with a test proving the gate can fail.

## License

MIT (see [LICENSE](LICENSE)). The dataset is not covered by it; see the data note above.
