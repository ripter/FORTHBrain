# 011E — Benchmark Claims Erratum

Explicit correction record for public performance claims, added during 011E. Historical experiment
archives are preserved unchanged; this document is the authoritative record of what was corrected,
why, and what the supported numbers are.

---

## 1. 0.8B Small-Model Counter-Example (Finding C-1)

### 1.1 What was previously published

Active publication surfaces (README, `docs/benchmarks.md`, `docs/faq.md`, both release notes, the
announcements including ready-to-post copies, the website pages, and the
`benchmark-27b-memory-and-08b-contrast.svg` chart) stated:

> On `Qwen3.5-0.8B` CARD prefill (`009I.6.R`), pinned `llama.cpp` was **~3.4× faster**
> (`155.3` vs `45.3 tok/s`; FORTHBrain decode `68.5 tok/s`).

### 1.2 Why it is retracted

The independent 011D review established:

1. The cited evidence file
   (`experiments/009i6r-cpu-optimization-closure/independent-performance-results.json`) records
   FORTHBrain 0.8B CARD (185-token) prefill of **`176.51–276.76 tok/s`** (`--gemm r002 --elem native`:
   `275.89 tok/s`) and decode of **`71.56–82.82 tok/s`** — i.e. not `45.3` / `68.5`.
2. That file contains **no `llama.cpp` 0.8B measurement at all**; its `llama.cpp` entries are 27B.
3. The strings `155.3` and `45.3` occur in repository history only in presentation material and
   claim documents — never in a raw measurement record.
4. The ≈`3.4×` ratio is consistent with the **superseded** `009I.4D` pair
   (`llama.cpp` `626.84` vs FORTHBrain `182.75 tok/s` = `3.43×`, `W3` `55`-token prompt, `nw=8`,
   `B=8`), which the project's own `public-performance-claims.md` labels `HISTORICAL` / not
   re-measured.

### 1.3 Corrected statement (what is now published everywhere)

> On smaller `Qwen3.5-0.8B` CPU prefill, `llama.cpp` is **faster** than FORTHBrain; FORTHBrain
> does **not** claim general superiority over `llama.cpp`. The only archived cross-engine 0.8B
> comparison is the **historical `009I.4D`** record (`W3` `55`-token prompt, `nw=8`, `B=8`):
> pinned `llama.cpp` `626.84` vs FORTHBrain `182.75 tok/s` (≈`3.4×`, not re-measured).
> `009I.6.R` measured FORTHBrain 0.8B CARD prefill at `176.51–276.76 tok/s` (`--gemm r002 --elem native`:
> `275.89 tok/s`) and decode at `71.56–82.82 tok/s`; that record contains no `llama.cpp` 0.8B
> measurement.

The ratio ≈`3.4×` is retained **only** because it traces directly to the archived `009I.4D`
measurement and is explicitly identified as a historical comparison with its configuration and
methodology. No replacement numbers were invented.

### 1.4 Surfaces corrected

| Surface | Correction |
|---|---|
| `README.md` | bullet rewritten (qualitative + historical pair) |
| `docs/benchmarks.md` | item rewritten with archived ranges and erratum pointer |
| `docs/faq.md` | bullet rewritten |
| `docs/releases/v0.1.0-alpha.1.md` | counter-example bullet rewritten |
| `docs/releases/github-release-v0.1.0-alpha.1.md` | counter-example bullet rewritten |
| `docs/announcements/general-announcement.md` + `ready-to-post/` | benchmark paragraph corrected |
| `docs/announcements/reddit-r-forth.md` + `ready-to-post/` | two passages corrected |
| `docs/announcements/bluesky-thread.md` + `ready-to-post/bluesky-thread.txt` | post 2 corrected |
| `site/benchmarks.html` | figcaption + bullet + alt text corrected |
| `site/faq.html` | FAQ answer corrected |
| `site/index.html` | link text corrected |
| `site/assets/benchmark-27b-memory-and-08b-contrast.svg` | right panel replotted with historical `009I.4D` values and labels |
| `assets/charts/benchmark-27b-memory-and-08b-contrast.svg` | byte-identical sync |

The 011A 27B benchmark claims (prefill `1.66–1.89×`, decode `1.47–1.48×`, RSS `27.72` vs `52.47 GiB`,
thread sets, pinned `llama.cpp fe14cad5`) are unaffected and remain independently verified.

---

## 2. 011C Tip-File Sanitization Counts (Finding H-1)

- **Correct (independently verified):** total corresponding paths `3,139`; byte-identical files
  `2,424`; sanitized files `715`.
- **Incorrect (011C prose only):** `2,431` byte-identical and `708` sanitized, stated in
  `experiments/011c-final-publication-preparation/REPORT.md` and
  `git-metadata-remediation.md`.
- The machine-readable `experiments/011c-final-publication-preparation/history-equivalence-validation.json`
  always contained the correct values (`tree_paths_total: 3139`, `tree_blobs_byte_identical: 2424`,
  `tree_blobs_sanitized: 715`), as does the independent
  `experiments/011d-independent-publication-review/history-equivalence-review.json`
  (`tip_comparison` → `3,139 / 2,424 / 715`).

**Action:** explicit erratum recorded here; the historical 011C prose archives are preserved
unchanged. No active documentation relied on the incorrect figures (verified by search). The
independently verified integrity findings are unaffected: `220/220` mapped commits, zero unauthorized
historical changes, all `5,272` changed lines and all `9,590` replacement spans accounted for, and
all `141` non-text artifacts structurally inspected.

**Distinction:** the audited historical snapshot (`b1125bee…`; tip comparison `3,139` paths) differs
from the final publication commit, which adds the 011D and 011E release-verification records.

---

## 3. Binary-Artifact Coverage (P-1, closed by 011D)

The 011C report disclosed "96 large binary or compressed blobs" excluded from line-by-line text
scanning. The independent 011D review established the true scope and closed the gap:

- **141** non-text blobs in history (not 96): 85 gzip, 23 PNG, 18 raw `.bin`, 13 mixed `.out`, 2 ICO.
- All `141` were structurally inspected (gzip header parse + in-memory decompression + content-type
  analysis + pattern scan; PNG chunk walk; FP32 statistics; ICO directory parse). **0** metadata or
  personal content; **0** unexpected content; all `141` byte-identical to the private originals.
- Residual limitation: opaque numeric payloads cannot be proven free of every conceivable encoding
  of personal information; their structure, sizes, value ranges, embedded strings, and metadata are
  consistent with the documented scientific captures, and no known private literal or credential
  pattern occurs in them.

The independent audit coverage therefore substantially closes the 011C binary-artifact gap; the
historical sanitization process is not repeated and no Git history is rewritten.
