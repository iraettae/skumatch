# skumatch

> Fuzzy product-name matching where speedups are split into **free** (bitwise-identical
> answer) and **paid** (worse answer), and the paid ones have their cost measured in
> recall.

**Status: pre-`v0.1`, under active construction.** Sections below are the target
structure; numbers are added only once a `make` command in this repo reproduces them.
This README will not carry a figure that cannot be regenerated from source.

---

## What it is

Anyone loading a supplier price list into their own system hits the same wall: foreign
item names must be matched to an in-house catalogue. `"Bolt M8x40 zinc DIN933"` and
`"bolt m8*40 zinc. DIN 933"` are the same product but different strings. The naive fix is
a nested loop with a fuzzy scorer: 50k rows against 20k catalogue entries is a billion
comparisons, and the script runs overnight.

`skumatch` replaces the quadratic scan with a char-n-gram tf-idf candidate index
(batched sparse matrix multiply + top-k), then rescoring only the survivors. The point of
the project is not "it is faster": it is *which kind of faster*.

## The one idea

Speedups divide in two, and the project refuses to sell the first as the second:

- **Free speedups** return a bitwise-identical answer: vectorization, batched matmul,
  `argpartition` instead of a full sort. There is nothing to measure but seconds.
- **Paid speedups** return a worse answer: top-k truncation, an idf/df threshold, LSH.
  Each is charged a price in `recall@k`, measured on a ground truth that actually moves.

## Quick start

```sh
uv sync
# ... (CLI + eval commands land as the pipeline is built)
```

## How it works

Four layers, each replaceable and benched on its own: load -> normalize -> candidate
index -> score + eval. (Diagram to follow.)

## Design decisions and trade-offs

- Free vs paid speedups (the main section).
- Measurement methodology: median + IQR over repeats, randomized run order, peak RSS in a
  child process, baseline at large N flagged as an extrapolated fit rather than a
  measurement.
- CI gates on **instruction count**, not wall time, because shared runners vary more than
  10% run-to-run and a flapping benchmark job gets disabled.

## Prior art

`sparse_dot_topn` (ING) does the batched sparse top-n multiply this project leans on;
`string_grouper` and `PolyFuzz` build on it. We benchmark against `sparse_dot_topn` and
state plainly where we lose.

## Limitations

To be filled honestly (dataset bias, extrapolated baseline, no Rust in v1, bounds of the
hard-set).

## Data

The corpus is **not** in git. It ships as a GitHub Release asset with sha256 hashes
recorded here. See the data notes for provenance and license.

## License

MIT (see [LICENSE](LICENSE)).
