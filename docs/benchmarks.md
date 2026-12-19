# FORTHBrain CPU Benchmarks & Methodology

This document presents FORTHBrain's verified CPU-only benchmark results from Experiment `011A`, together with full configuration disclosures, small-model counter-examples (`009I.6.R`), timing definitions, and raw evidence links (also summarized at [https://forthbrain.org/benchmarks.html](https://forthbrain.org/benchmarks.html)).

![Qwen3.8-27B CPU Throughput Comparison](../assets/charts/benchmark-27b-prefill-decode.svg)

---

## 1. Benchmark Environment & Configuration Disclosures

| Parameter | Verified Value |
|---|---|
| **Model** | `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` bytes, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`) |
| **Hardware & OS** | Mac15,9 (Apple M3 Max), `16` CPU cores (`12` Performance + `4` Efficiency), `128 GiB` unified memory, macOS `27.2.1` (`26B131`), AC power |
| **Execution Mode** | **CPU-only** on both engines (`GGML_METAL=OFF`, `GGML_BLAS=OFF`, `n_gpu_layers=0`) |
| **FORTHBrain Config** | Opt-in **`--gemm r002 --elem native`**, microbatch **`B = 8`**, `ctx = 4096`, `OPENBLAS_NUM_THREADS=1`, greedy (`temperature=0`), state reuse off. **Note:** Compiled incumbent defaults run slower; `--elem native` SiLU/sigmoid widen, call the scalar binary64 system `exp` per element, and narrow — not SIMD vector intrinsics. |
| **Pinned `llama.cpp` Revision** | `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`GGML_ACCELERATE=ON`, `F32` KV cache, `flash_attn_type=DISABLED`, `n_ctx=4096`, `n_batch=512`, `n_ubatch=512`), tested with `repack=1` (`use_extra_bufts=true`) and `repack=0` (`use_extra_bufts=false`, mmap) |
| **Thread Sweep Range** | `{8, 10, 12, 16}` threads (Stage 1 screening `n=2`; Stage 2 confirmation `n=5` medians after 1 warmup) |
| **Prompt Workloads** | `W3` (`55` tokens) and `CARD` (`185` tokens, synthetic Sera Voss meteorological quartermaster prompt), identical integer token IDs |
| **Greedy Output Parity** | The eight generated IDs per prompt agree in all `128` timed rows of both engines (`W3`: `9,256,2972,10327,7428,770,20675,92217`; `CARD`: `15771,49942,13,561,6331,369,8751,694`). Warmup outputs were suppressed and are unreported. Matching IDs do **not** establish identical logits or output quality; the engines use different numerical paths. |
| **Timing Class** | All figures are **warm internal timings** (resident buffers, warmed processes), not client latency or sustained generation. Sampling-inclusive C medians for all eight selections were `2.115`/`2.117 ms` (W3/CARD) vs Forth `7.147`/`7.169 ms` at `10` threads; no evidence of a large deferred CPU bill was found. |

---

## 2. Headline Comparison: Best Confirmed Median per Phase (Stage 2, `n = 5` Medians)

Each engine is compared using its best confirmed Stage 2 thread count after a four-count screen (`12` prefill / `10` decode for FORTHBrain; `16` prefill / `12` decode for `llama.cpp repack=1`). These are phase winners, not the performance of one configuration, and are **not** claimed to be globally optimal across untested flags or hosts.

| Metric | Prompt | FORTHBrain Best (`r002 + elem`, `B=8`) | `llama.cpp` Best (`repack=1`) | Ratio (`FB / llama.cpp`) | Relative Difference |
|---|---|---:|---:|---:|---:|
| **Prefill (tok/s)** | `W3` (`55` tok) | **`20.43`** (`12` threads) | `10.82` (`16` threads, CV `2.09%`) | **`1.89×`** | **`+88.8%`** |
| **Prefill (tok/s)** | `CARD` (`185` tok) | **`19.25`** (`12` threads) | `11.58` (`16` threads, CV `0.40%`) | **`1.66×`** | **`+66.2%`** |
| **Decode `committed_fwd` (tok/s)** | `W3` (`55` tok) | **`4.044`** (`10` threads) | `2.734` (`12` threads) | **`1.48×`** | **`+47.9%`** |
| **Decode `committed_fwd` (tok/s)** | `CARD` (`185` tok) | **`4.004`** (`10` threads) | `2.733` (`12` threads) | **`1.47×`** | **`+46.5%`** |
| **Single-config whole-request total (s)** | `W3` (`55` tok) | **`4.436645`** (`12` threads) | `8.051439` (`16` threads) | **`1.815×`** | **`44.9%` less** |
| **Single-config whole-request total (s)** | `CARD` (`185` tok) | **`11.369451`** (`12` threads) | `18.899655` (`16` threads) | **`1.662×`** | **`39.8%` less** |

**Headline summary:** Under these tested 27B CPU-only conditions, opt-in FORTHBrain achieved **66%–89% higher prefill throughput** (`1.66–1.89×`) and **47%–48% higher committed-forward decode throughput** (`1.47–1.48×`) against each engine's best measured configuration in `{8, 10, 12, 16}` threads; single-config whole-request totals were `44.9%`/`39.8%` lower for FORTHBrain versus `repack=1` (`51.9%`/`53.2%` lower versus the fastest `repack=0` totals). These are descriptive extrema on this host over two prompts — warm internal timings, not future bounds or client latency. The optimum is less stable than the ranking (e.g. `llama.cpp repack=0` × `16` CARD forward decode spans `2,833,742`–`4,263,083 µs`, CV `14.63%`), but pooling every confirmed `llama.cpp` cell (both repack modes, `10/12/16` threads) against every FORTHBrain cell, the fastest comparator median is still `1.79×`/`1.58×` the slowest FORTHBrain median (prefill, W3/CARD) and `1.47×`/`1.45×` (committed-forward decode), so the groups remain separated even at worst-case pairing. The reviewer-cited single-row-extrema bounds over the same Stage-2 confirmation pool (`4,934,266/2,866,645 = 1.721×` and `15,920,241/10,134,588 = 1.571×` prefill; `2,556,898/1,815,758 = 1.408×` and `2,557,804/1,837,518 = 1.392×` committed-forward decode) are also reproducible; they are smaller and therefore the more conservative separation bound, while the headline table remains explicitly median-based. See the [012E additive erratum](../experiments/012e-alpha2-release-preparation/ERRATA.md).

---

## 3. Ten-Thread Rates & Observed Whole-Process Peak RSS (Stage 2, `n = 5` Medians)

| Prompt | Engine & Config | Threads | Prefill (tok/s) | Decode `committed_fwd` (tok/s) | Decode `committed_e2e` (tok/s) |
|---|---|---:|---:|---:|---:|
| **`W3` (`55` tok)** | FORTHBrain `--gemm r002 --elem native` | `10` | **`19.40`** | **`4.044`** | `4.027` |
| **`W3` (`55` tok)** | `llama.cpp` `repack=1` | `10` | `8.19` | `2.504` | `2.502` |
| **`W3` (`55` tok)** | `llama.cpp` `repack=0` (mmap) | `10` | `6.83` | `2.504` | `2.502` |
| **`CARD` (`185` tok)** | FORTHBrain `--gemm r002 --elem native` | `10` | **`18.31`** | **`4.004`** | `3.988` |
| **`CARD` (`185` tok)** | `llama.cpp` `repack=1` | `10` | `8.62` | `2.504` | `2.502` |
| **`CARD` (`185` tok)** | `llama.cpp` `repack=0` (mmap) | `10` | `6.70` | `2.503` | `2.501` |

- At matched `10` threads (`W3` / `CARD`), FORTHBrain was `2.37×` (`+136.9%`; raw times give `+136.97%`, no material consequence) / `2.12×` (`+112.4%`) faster in prefill and `1.62×` (`+61.5%`) / `1.60×` (`+59.9%`) faster in `committed_fwd` decode.
- **Observed Stage 2 whole-process peak RSS** (one `/usr/bin/time -l` maximum resident set size per process): **`27.72 GiB`** for FORTHBrain's ten-thread process, compared with **`52.47 GiB`** for `llama.cpp` with repacking enabled and **`29.56 GiB`** with repacking disabled. **Each `llama.cpp` process exercised `10`, `12` and `16` threads** across both prompts; its reported value is a stage-process maximum over that whole sweep. These are observed process peaks, **not isolated matched-thread memory measurements**: the reductions are **≈`47.2%`** (`24.75 GiB` less) versus `repack=1` and **≈`6.2%`** (`1.83 GiB` less, direct from raw bytes; `1.84 GiB`/`6.22%` from the rounded displayed labels) versus `repack=0`. `92.6%` of the absolute gap vanishes when the comparator changes from repacked to unrepacked. RSS is not minimum RAM, private footprint, steady-state usage, model size, or per-request cost; the separate "peak memory footprint" values (`0.22` / `0.81` / `23.75 GiB`) are a different metric and must not be substituted. Isolated fresh-process RSS per engine × threads × prompt is an open follow-up.
- **Configuration separation rule:** Do not combine the `12`-thread prefill peak, `10`-thread decode peak, and observed process-peak RSS into an assertion that all three occurred in a single best-performing run.

![27B Peak RSS and 0.8B Prefill Contrast](../assets/charts/benchmark-27b-memory-and-08b-contrast.svg)

---

## 4. Complete Stage 1 Thread-Screening & Stage 2 `12`-/`16`-Thread Data

### Stage 2 Confirmation (`12` & `16` Threads, `n = 5` Medians)

| Prompt | Engine & Config | Threads | Prefill (tok/s) | `committed_fwd` (tok/s) |
|---|---|---:|---:|---:|
| `W3` | FORTHBrain (`r002 + elem`) | `12` | `20.43` | `4.013` |
| `W3` | `llama.cpp` `repack=1` | `12` | `9.41` | `2.734` |
| `W3` | `llama.cpp` `repack=0` | `12` | `7.54` | `2.730` |
| `W3` | `llama.cpp` `repack=1` | `16` | `10.82` | `2.425` |
| `W3` | `llama.cpp` `repack=0` | `16` | `8.87` | `2.338` |
| `CARD` | FORTHBrain (`r002 + elem`) | `12` | `19.25` | `3.965` |
| `CARD` | `llama.cpp` `repack=1` | `12` | `10.24` | `2.733` |
| `CARD` | `llama.cpp` `repack=0` | `12` | `7.89` | `2.731` |
| `CARD` | `llama.cpp` `repack=1` | `16` | `11.58` | `2.426` |
| `CARD` | `llama.cpp` `repack=0` | `16` | `9.07` | `2.195` |

> Observed whole-process peak RSS (Section 3) applies per process, not per row: FORTHBrain `27.72 GiB` (ten-thread process); `llama.cpp` `52.47 GiB` (`repack=1`) and `29.56 GiB` (`repack=0`), each a maximum over `10/12/16` threads. Dispersion varies by cell (e.g. `repack=0` × `16` CARD forward decode CV `14.63%`); five repeats share one process per cell, and no cross-machine or cross-day uncertainty is estimated.

### Stage 1 Thread-Screening Sweep (`n = 2`, Prefill / `committed_fwd` Decode tok/s)

| Prompt | Engine | `8` threads | `10` threads | `12` threads | `16` threads |
|---|---|---:|---:|---:|---:|
| `W3` | FORTHBrain (`r002 + elem`) | `16.73` / `4.019` | `19.09` / `4.060` | `21.28` / `4.025` | `13.82` / `3.497` |
| `W3` | `llama.cpp` (`repack=1`) | `6.88` / `2.264` | `8.20` / `2.505` | `9.46` / `2.724` | `10.88` / `2.250` |
| `W3` | `llama.cpp` (`repack=0`) | `5.66` / `2.258` | `6.95` / `2.499` | `7.49` / `2.705` | `8.69` / `2.425` |
| `CARD` | FORTHBrain (`r002 + elem`) | `15.89` / `3.974` | `18.23` / `3.979` | `19.87` / `3.998` | `13.44` / `3.460` |
| `CARD` | `llama.cpp` (`repack=1`) | `7.23` / `2.270` | `8.62` / `2.504` | `9.99` / `2.739` | `11.56` / `2.397` |
| `CARD` | `llama.cpp` (`repack=0`) | `5.75` / `2.266` | `6.69` / `2.499` | `7.72` / `2.641` | `8.92` / `2.364` |

---

## 5. Where `llama.cpp` Is Faster & Boundary Disclosures

1. **Small-model limitation (`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`):** On smaller `Qwen3.5-0.8B` CPU prefill, `llama.cpp` is **faster** than FORTHBrain; FORTHBrain does **not** claim general superiority over `llama.cpp`. The historical **batched** `W3` comparison cited here is the **`009I.4D`** record (`W3` `55`-token prompt, `nw=8`, `B=8`, batched on both engines): pinned `llama.cpp` `626.84` vs FORTHBrain `182.75 tok/s` prefill (`~3.43×`, not re-measured). A separate **sequential**-FORTHBrain comparison also exists in `009I.4A` (`111.4` vs `~627 tok/s`), so `009I.4D` is **not** the only archived cross-engine `0.8B` record. `009I.6.R` measured FORTHBrain 0.8B `CARD` (`185` tok, `nw=8`, `B=8`) prefill at `176.51–276.76 tok/s` (`--gemm r002 --elem native`: `275.89 tok/s`) and decode at `71.56–82.82 tok/s`; that record contains **no** `llama.cpp` 0.8B measurement. See the [`011E benchmark-claims-erratum`](../experiments/011e-final-publication-corrections/benchmark-claims-erratum.md) for the removal of the previously published unsupported `155.3` vs `45.3 tok/s` figures and the [`012B correction matrix`](../experiments/012b-adversarial-claims-remediation/public-claims-correction-matrix.md) for the "only archived" wording correction.
2. **GPU, Quantized KV & Flash Attention:** No Metal or quantized-KV comparison here; Metal GPU acceleration, quantized KV caches, and newer `llama.cpp` revisions were not tested.
3. **Timing Metric Definitions (`benchmark-convention-errata.md`):**
   - `committed_decode_step_fwd_tok_s` = `7 / decode_fwd_s` (primary cross-engine metric; counts seven committed forwards: prefill produces the logits for choice `0`; token `0` itself is the first decode input; choices `0`–`6` are fed back; the eighth generated choice is never fed back. Excludes per-step sampling/greedy argmax overhead).
   - `committed_decode_step_e2e_tok_s` = `7 / decode_e2e_s` (CLI `decode_rate`).
   - `sampled_tok_per_decode_s` = `8 / decode_e2e_s` (server `gen_tps`; inflates short `8`-token windows by `+14.3%`).
4. **Memory Measurement Scope:** Peak RSS was measured via `/usr/bin/time -l` (`maximum resident set size`) for each engine process, including mmap-backed model weights and KV/recurrent buffers. Each value is a whole-process high-water mark: FORTHBrain's come from its own thread-count processes (`10` and `12` in Stage 2); each `llama.cpp` value is a single-process maximum over the `10/12/16`-thread sweep for that repack mode. No isolated per-thread-count `llama.cpp` RSS value exists in the archived data, and no median-of-memory-samples or minimum-RAM measurement was performed.
5. **Unmeasured CPU alternatives:** At the pinned revision, Apple BLAS defaults on; this comparison used a custom C driver with `GGML_BLAS=OFF` and no attached thread pool (upstream `llama-bench` attaches one). The generic GGML CPU BF16 dot path has no explicit ARM NEON implementation, and the project estimates ~`4.89 GB` of BF16 work per decode step. Whether BLAS-on, an attached pool, or vectorized BF16 would narrow the gap is an open question with a defined counterbenchmark protocol; it does not rewrite the archived observation.

---

## 6. Reproduction & Raw Evidence

- Methodology & exact driver details: [`experiments/011a-public-release-engineering/cpu-benchmark-methodology.md`](../experiments/011a-public-release-engineering/cpu-benchmark-methodology.md)
- Authoritative benchmark table: [`experiments/011a-public-release-engineering/public-benchmark-results.md`](../experiments/011a-public-release-engineering/public-benchmark-results.md) *(note: its Section D still carries the retracted `155.3` vs `45.3` pair as historical text; the [011E erratum](../experiments/011e-final-publication-corrections/benchmark-claims-erratum.md) governs)*
- Raw JSON & stage logs: [`experiments/011a-public-release-engineering/cpu-thread-sweep-results.json`](../experiments/011a-public-release-engineering/cpu-thread-sweep-results.json), [`logs/cpu-bench-stage1.log`](../experiments/011a-public-release-engineering/logs/cpu-bench-stage1.log), [`logs/cpu-bench-stage2.log`](../experiments/011a-public-release-engineering/logs/cpu-bench-stage2.log)
- Independent recalculation from raw rows (012B): [`experiments/012b-adversarial-claims-remediation/benchmark-recalculation.json`](../experiments/012b-adversarial-claims-remediation/benchmark-recalculation.json); independent ratio reconciliation (012D/012E): [`experiments/012d-independent-final-verification/benchmark-ratio-reconciliation.json`](../experiments/012d-independent-final-verification/benchmark-ratio-reconciliation.json) and the [012E portable recalculation successor](../experiments/012e-alpha2-release-preparation/probes/recalc_benchmarks.py)
- Decode metric reconciliation (`X2`): [`experiments/011a-public-release-engineering/benchmark-convention-errata.md`](../experiments/011a-public-release-engineering/benchmark-convention-errata.md)
- 0.8B small-model raw record: [`experiments/009i6r-cpu-optimization-closure/independent-performance-results.json`](../experiments/009i6r-cpu-optimization-closure/independent-performance-results.json)
