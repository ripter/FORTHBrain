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
| **FORTHBrain Config** | Opt-in **`--gemm r002 --elem native`**, microbatch **`B = 8`**, `ctx = 4096`, `OPENBLAS_NUM_THREADS=1`, greedy (`temperature=0`), state reuse off. **Note:** Compiled incumbent defaults run slower; `--elem native` SiLU/sigmoid dispatch scalar `libm expf` loops, not SIMD vector intrinsics. |
| **Pinned `llama.cpp` Revision** | `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`GGML_ACCELERATE=ON`, `F32` KV cache, `flash_attn_type=DISABLED`, `n_ctx=4096`, `n_batch=512`, `n_ubatch=512`), tested with `repack=1` (`use_extra_bufts=true`) and `repack=0` (`use_extra_bufts=false`, mmap) |
| **Thread Sweep Range** | `{8, 10, 12, 16}` threads (Stage 1 screening `n=2`; Stage 2 confirmation `n=5` medians after 1 warmup) |
| **Prompt Workloads** | `W3` (`55` tokens) and `CARD` (`185` tokens, synthetic Sera Voss meteorological quartermaster prompt), identical integer token IDs |
| **Greedy Output Parity** | Across all runs of both engines, all `8` generated tokens matched **100% identically** (`W3`: `9,256,2972,10327,7428,770,20675,92217`; `CARD`: `15771,49942,13,561,6331,369,8751,694`) |

---

## 2. Headline Comparison: Best Measured per Engine (Stage 2, `n = 5` Medians)

Each engine is compared using its fastest measured Stage 2 thread count from `{8, 10, 12, 16}` (`12` prefill / `10` decode for FORTHBrain; `16` prefill / `12` decode for `llama.cpp repack=1`). These settings are **not** claimed to be globally optimal across untested flags or hosts.

| Metric | Prompt | FORTHBrain Best (`r002 + elem`, `B=8`) | `llama.cpp` Best (`repack=1`) | Ratio (`FB / llama.cpp`) | Relative Difference |
|---|---|---:|---:|---:|---:|
| **Prefill (tok/s)** | `W3` (`55` tok) | **`20.43`** (`12` threads) | `10.82` (`16` threads, CV `2.09%`) | **`1.89×`** | **`+88.8%`** |
| **Prefill (tok/s)** | `CARD` (`185` tok) | **`19.25`** (`12` threads) | `11.58` (`16` threads, CV `0.40%`) | **`1.66×`** | **`+66.2%`** |
| **Decode `committed_fwd` (tok/s)** | `W3` (`55` tok) | **`4.044`** (`10` threads) | `2.734` (`12` threads) | **`1.48×`** | **`+47.9%`** |
| **Decode `committed_fwd` (tok/s)** | `CARD` (`185` tok) | **`4.004`** (`10` threads) | `2.733` (`12` threads) | **`1.47×`** | **`+46.5%`** |

**Headline summary:** Under these tested 27B CPU-only conditions, opt-in FORTHBrain achieved **66%–89% higher prefill throughput** (`1.66–1.89×`) and **47%–48% higher committed-forward decode throughput** (`1.47–1.48×`) against each engine's best measured configuration in `{8, 10, 12, 16}` threads.

---

## 3. Matched 10-Thread & Memory Footprint Comparison (Stage 2, `n = 5` Medians)

| Prompt | Engine & Config | Threads | Prefill (tok/s) | Decode `committed_fwd` (tok/s) | Decode `committed_e2e` (tok/s) | Peak RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|
| **`W3` (`55` tok)** | FORTHBrain `--gemm r002 --elem native` | `10` | **`19.40`** | **`4.044`** | `4.027` | **`27.72`** |
| **`W3` (`55` tok)** | `llama.cpp` `repack=1` | `10` | `8.19` | `2.504` | `2.502` | `52.47` |
| **`W3` (`55` tok)** | `llama.cpp` `repack=0` (mmap) | `10` | `6.83` | `2.504` | `2.502` | `29.56` |
| **`CARD` (`185` tok)** | FORTHBrain `--gemm r002 --elem native` | `10` | **`18.31`** | **`4.004`** | `3.988` | **`27.72`** |
| **`CARD` (`185` tok)** | `llama.cpp` `repack=1` | `10` | `8.62` | `2.504` | `2.502` | `52.47` |
| **`CARD` (`185` tok)** | `llama.cpp` `repack=0` (mmap) | `10` | `6.70` | `2.503` | `2.501` | `29.56` |

- At matched `10` threads (`W3` / `CARD`), FORTHBrain was `2.37×` (`+136.9%`) / `2.12×` (`+112.4%`) faster in prefill and `1.62×` (`+61.5%`) / `1.60×` (`+59.9%`) faster in `committed_fwd` decode.
- **Peak RSS at matched `10` threads:** FORTHBrain's **`27.72 GiB`** peak RSS was **`47.2%` lower (`24.75 GiB` less, `0.53×`)** than `llama.cpp repack=1` (`52.47 GiB`), and `6.2%` (`1.84 GiB`) lower than `llama.cpp repack=0` (`29.56 GiB`).
- **Configuration separation rule:** Do not combine the `12`-thread prefill peak, `10`-thread decode peak, and matched-`10`-thread RSS reduction into an assertion that all three occurred in a single best-performing run.

![27B Peak RSS and 0.8B Prefill Contrast](../assets/charts/benchmark-27b-memory-and-08b-contrast.svg)

---

## 4. Complete Stage 1 Thread-Screening & Stage 2 `12`-/`16`-Thread Data

### Stage 2 Confirmation (`12` & `16` Threads, `n = 5` Medians)

| Prompt | Engine & Config | Threads | Prefill (tok/s) | `committed_fwd` (tok/s) | Peak RSS (GiB) |
|---|---|---:|---:|---:|---:|
| `W3` | FORTHBrain (`r002 + elem`) | `12` | `20.43` | `4.013` | `27.72` |
| `W3` | `llama.cpp` `repack=1` | `12` | `9.41` | `2.734` | `52.47` |
| `W3` | `llama.cpp` `repack=0` | `12` | `7.54` | `2.730` | `29.56` |
| `W3` | `llama.cpp` `repack=1` | `16` | `10.82` | — *(peaked at `12` in Stage 1)* | `52.47` |
| `CARD` | FORTHBrain (`r002 + elem`) | `12` | `19.25` | `3.965` | `27.72` |
| `CARD` | `llama.cpp` `repack=1` | `12` | `10.24` | `2.733` | `52.47` |
| `CARD` | `llama.cpp` `repack=0` | `12` | `7.89` | `2.731` | `29.56` |
| `CARD` | `llama.cpp` `repack=1` | `16` | `11.58` | — *(peaked at `12` in Stage 1)* | `52.47` |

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

1. **Small-model limitation (`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`):** On smaller `Qwen3.5-0.8B` CPU prefill, `llama.cpp` is **faster** than FORTHBrain; FORTHBrain does **not** claim general superiority over `llama.cpp`. The only archived cross-engine 0.8B comparison is the **historical `009I.4D`** record (`W3` `55`-token prompt, `nw=8`, `B=8`): pinned `llama.cpp` `626.84` vs FORTHBrain `182.75 tok/s` prefill (`~3.4×`, not re-measured). `009I.6.R` measured FORTHBrain 0.8B `CARD` (`185` tok, `nw=8`, `B=8`) prefill at `176.51–276.76 tok/s` (`--gemm r002 --elem native`: `275.89 tok/s`) and decode at `71.56–82.82 tok/s`; that record contains **no** `llama.cpp` 0.8B measurement. See the [`011E benchmark-claims-erratum`](../experiments/011e-final-publication-corrections/benchmark-claims-erratum.md) for the removal of the previously published unsupported `155.3` vs `45.3 tok/s` figures.
2. **GPU, Quantized KV & Flash Attention:** Metal GPU acceleration, quantized KV caches, and newer `llama.cpp` revisions were not tested; Metal GPU execution on `llama.cpp` is dramatically faster than CPU-only execution.
3. **Timing Metric Definitions (`benchmark-convention-errata.md`):**
   - `committed_decode_step_fwd_tok_s` = `7 / decode_fwd_s` (primary cross-engine apples-to-apples metric excluding token `0` already computed during prefill and excluding greedy sampling).
   - `committed_decode_step_e2e_tok_s` = `7 / decode_e2e_s` (CLI `decode_rate`).
   - `sampled_tok_per_decode_s` = `8 / decode_e2e_s` (server `gen_tps`; inflates short `8`-token windows by `+14.3%`).
4. **Memory Measurement Scope:** Peak RSS was measured via `/usr/bin/time -l` (`maximum resident set size`) for each engine process, including mmap-backed model weights and KV/recurrent buffers.

---

## 6. Reproduction & Raw Evidence

- Methodology & exact driver details: [`experiments/011a-public-release-engineering/cpu-benchmark-methodology.md`](../experiments/011a-public-release-engineering/cpu-benchmark-methodology.md)
- Authoritative benchmark table: [`experiments/011a-public-release-engineering/public-benchmark-results.md`](../experiments/011a-public-release-engineering/public-benchmark-results.md)
- Raw JSON & stage logs: [`experiments/011a-public-release-engineering/cpu-thread-sweep-results.json`](../experiments/011a-public-release-engineering/cpu-thread-sweep-results.json)
- Decode metric reconciliation (`X2`): [`experiments/011a-public-release-engineering/benchmark-convention-errata.md`](../experiments/011a-public-release-engineering/benchmark-convention-errata.md)
- 0.8B small-model raw record: [`experiments/009i6r-cpu-optimization-closure/independent-performance-results.json`](../experiments/009i6r-cpu-optimization-closure/independent-performance-results.json)
