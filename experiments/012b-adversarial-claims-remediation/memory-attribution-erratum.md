# 012B — Memory Attribution Erratum (Additive)

**Assignment:** 012B · **Recorded:** 2026-12-15 · **Governs over:** the matched-10-thread RSS wording in `README.md`, `docs/benchmarks.md`, `docs/faq.md`, `site/benchmarks.html`, `site/index.html`, `site/faq.html`, and the `011A` archived summaries, as of the 012B commit.
**Register entries:** R01, R13, R29, R30 (see [`experiments/012a-adversarial-public-review/finding-disposition.md`](../012a-adversarial-public-review/finding-disposition.md)).
**Raw evidence:** [`benchmark-recalculation.json`](benchmark-recalculation.json) (`rss_arithmetic` section), computed from `experiments/011a-public-release-engineering/logs/cpu-bench-stage2.log` (SHA-256 `d03cb8a4ce178628c07fd22e1ad2f4589096d7539e1f059f2ed35cdc6b3c9b12`).

## Retracted wording

The previously published framing — "**47.2% lower peak RSS at matched 10 threads**" (and table columns implying a single matched-thread memory measurement per row) — misattributed scope. Each archived RSS value is one `/usr/bin/time -l` maximum-resident-set-size reading **per process**:

- FORTHBrain: `27.72 GiB`, from its own ten-thread process.
- `llama.cpp repack=1`: `52.47 GiB`, a single-process maximum over that engine's `10`, `12` and `16`-thread sweep across both prompts.
- `llama.cpp repack=0`: `29.56 GiB`, likewise a maximum over `10/12/16` threads.

No isolated per-thread-count `llama.cpp` RSS measurement exists in the archived data.

## Corrected statement (canonical wording, now on all active surfaces)

> Observed Stage 2 whole-process peak RSS was 27.72 GiB for FORTHBrain's ten-thread process, compared with 52.47 GiB for llama.cpp with repacking enabled and 29.56 GiB with repacking disabled. Each llama.cpp process exercised 10, 12 and 16 threads. These are observed process peaks, not isolated matched-thread memory measurements.

Derived figures (recalculated from raw bytes):

- vs `repack=1`: `~47.2%` lower (`24.75 GiB` less).
- vs `repack=0`: `~6.2%` lower (`1.83 GiB` less from raw bytes; `1.84 GiB` / `6.22%` from the rounded displayed labels).
- `92.6%` of the absolute gap between FORTHBrain and `repack=1` vanishes when the comparator changes from repacked to unrepacked.

## Metric boundaries (must accompany any citation)

RSS here is **not** minimum RAM, private footprint, steady-state usage, model size, or per-request cost. The separate "peak memory footprint" values (`0.22` / `0.81` / `23.75 GiB`) are a different metric and must not be substituted. The ten-thread throughput rates remain valid matched-thread comparisons; only the memory attribution changes.

## Follow-up

Isolated fresh-process RSS per engine × threads × prompt is queued as **RB-1** in [`research-backlog.md`](research-backlog.md); until it exists, the observed-peak wording above is the only supported form.