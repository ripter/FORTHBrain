# FORTHBrain 011A — Public CPU Benchmark Results (`Qwen3.8-27B`)

**Model:** `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)  
**Host:** Apple M3 Max (`16` cores: `12 P + 4 E`, `128 GiB`, macOS `27.2.1`, AC power, CPU-only execution)  
**FORTHBrain configuration:** Opt-in native ARM64 (`--gemm r002 --elem native`, `B=8`, `ctx=4096`) — **not** compiled incumbent defaults (`--gemm incumbent --elem incumbent`).  
**`llama.cpp` reference:** Pinned `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`GGML_METAL=OFF`, `GGML_BLAS=OFF`, `n_ctx=4096`, `n_batch=512`, `n_ubatch=512`, F32 KV).  
**Token-output equivalence:** Across all runs of both engines, greedy generated sequences matched 100% identically (`W3`: `9,256,2972,10327,7428,770,20675,92217`; `CARD`: `15771,49942,13,561,6331,369,8751,694`). Raw data: `cpu-thread-sweep-results.json`, `logs/cpu-bench-stage{1,2}.log`.

---

## A. Identical Thread-Count Comparison

### Stage 2 Confirmation (`n = 5` timed repetitions per cell; `1` warmup)

| Prompt | Engine & Config | Threads | Prefill Median (ms) | CV (%) | Prefill (tok/s) | Decode Fwd Median (ms, 7 steps) | Primary Decode `committed_fwd` (tok/s) | End-to-End `committed_e2e` (tok/s) | Legacy `sampled` (`8/decode_s`) | Max RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **W3 (55 tok)** | FORTHBrain `--gemm r002 --elem native` | **10** | `2,834.5` | `0.77` | **`19.40`** | `1,730.8` | **`4.044`** | `4.027` | `4.603` | **`27.72`** |
| **W3 (55 tok)** | `llama.cpp` `repack=1` | **10** | `6,716.9` | `0.05` | `8.19` | `2,795.1` | `2.504` | `2.502` | `2.860` | `52.47` |
| **W3 (55 tok)** | `llama.cpp` `repack=0` (mmap) | **10** | `8,057.4` | `0.23` | `6.83` | `2,796.0` | `2.504` | `2.502` | `2.859` | `29.56` |
| **W3 (55 tok)** | FORTHBrain `--gemm r002 --elem native` | **12** | `2,691.5` | `0.41` | **`20.43`** | `1,744.2` | **`4.013`** | `3.997` | `4.568` | **`27.72`** |
| **W3 (55 tok)** | `llama.cpp` `repack=1` | **12** | `5,845.5` | `0.20` | `9.41` | `2,560.3` | `2.734` | `2.732` | `3.122` | `52.47` |
| **W3 (55 tok)** | `llama.cpp` `repack=0` (mmap) | **12** | `7,292.5` | `0.23` | `7.54` | `2,563.8` | `2.730` | `2.728` | `3.118` | `29.56` |
| **CARD (185 tok)** | FORTHBrain `--gemm r002 --elem native` | **10** | `10,106.2` | `0.19` | **`18.31`** | `1,748.1` | **`4.004`** | `3.988` | `4.558` | **`27.72`** |
| **CARD (185 tok)** | `llama.cpp` `repack=1` | **10** | `21,465.3` | `0.37` | `8.62` | `2,796.0` | `2.504` | `2.502` | `2.859` | `52.47` |
| **CARD (185 tok)** | `llama.cpp` `repack=0` (mmap) | **10** | `27,594.3` | `0.95` | `6.70` | `2,796.5` | `2.503` | `2.501` | `2.859` | `29.56` |
| **CARD (185 tok)** | FORTHBrain `--gemm r002 --elem native` | **12** | `9,611.1` | `0.80` | **`19.25`** | `1,765.5` | **`3.965`** | `3.949` | `4.513` | **`27.72`** |
| **CARD (185 tok)** | `llama.cpp` `repack=1` | **12** | `18,072.2` | `0.77` | `10.24` | `2,561.1` | `2.733` | `2.731` | `3.121` | `52.47` |
| **CARD (185 tok)** | `llama.cpp` `repack=0` (mmap) | **12** | `23,438.3` | `0.55` | `7.89` | `2,563.6` | `2.731` | `2.728` | `3.118` | `29.56` |

### Stage 1 Thread-Screening Sweep (`n = 2` per cell; `8, 10, 12, 16` threads)

| Prompt | Engine | 8 thr (Prefill / Fwd-Dec) | 10 thr (Prefill / Fwd-Dec) | 12 thr (Prefill / Fwd-Dec) | 16 thr (Prefill / Fwd-Dec) |
|---|---|---:|---:|---:|---:|
| **W3** | FORTHBrain (`r002 + elem`) | `16.73` / `4.019` | `19.09` / **`4.060`** | **`21.28`** / `4.025` | `13.82` / `3.497` |
| **W3** | `llama.cpp` (`repack=1`) | `6.88` / `2.264` | `8.20` / `2.505` | `9.46` / **`2.724`** | **`10.88`** / `2.250` |
| **W3** | `llama.cpp` (`repack=0`) | `5.66` / `2.258` | `6.95` / `2.499` | `7.49` / **`2.705`** | **`8.69`** / `2.425` |
| **CARD** | FORTHBrain (`r002 + elem`) | `15.89` / `3.974` | `18.23` / `3.979` | **`19.87`** / **`3.998`** | `13.44` / `3.460` |
| **CARD** | `llama.cpp` (`repack=1`) | `7.23` / `2.270` | `8.62` / `2.504` | `9.99` / **`2.739`** | **`11.56`** / `2.397` |
| **CARD** | `llama.cpp` (`repack=0`) | `5.75` / `2.266` | `6.69` / `2.499` | `7.72` / **`2.641`** | **`8.92`** / `2.364` |

**Key thread-scaling observation:** Both engines exhibit workload-dependent thread peaks on Apple M3 Max (`12 P + 4 E`):
- FORTHBrain slows down at `16` threads when spreading work onto the 4 E-cores (`13.82 tok/s` prefill, `3.497 tok/s` decode). Its prefill peaks at `12` threads (`20.43` W3 / `19.25` CARD), and its decode is highest at `10` threads (`4.044` W3 / `4.004` CARD).
- `llama.cpp` (`repack=1` and `repack=0`) scales prefill faster at `16` threads (`10.82` W3 / `11.58` CARD with `repack=1` in Stage 2) and peaks decode at `12` threads (`2.734` W3 / `2.733` CARD).

---

## B. Best Measured Configuration for Each Engine (Non-Matched Thread Counts, Stage 2 `n = 5`)

These comparisons pit each engine's best measured Stage 2 thread count from `{8, 10, 12, 16}` against the other (not globally optimal across untested settings):

| Metric | Prompt | FORTHBrain Best Measured (`r002 + elem`) | `llama.cpp` Best Measured (`repack=1`) | Ratio (`FORTHBrain / llama.cpp`) |
|---|---|---:|---:|---:|
| **Prefill (tok/s)** | W3 (55 tok) | **`20.43`** (`12` threads) | `10.82` (`16` threads, CV `2.09%`) | **`1.89×`** |
| **Prefill (tok/s)** | CARD (185 tok) | **`19.25`** (`12` threads) | `11.58` (`16` threads, CV `0.40%`) | **`1.66×`** |
| **Decode (`committed_fwd`, tok/s)** | W3 (55 tok) | **`4.044`** (`10` threads) | `2.734` (`12` threads) | **`1.48×`** |
| **Decode (`committed_fwd`, tok/s)** | CARD (185 tok) | **`4.004`** (`10` threads) | `2.733` (`12` threads) | **`1.47×`** |
| **Memory Footprint (Max RSS)** | Both | **`27.72 GiB`** | `52.47 GiB` (`29.56 GiB` `repack=0`) | **`0.53×`** (`24.75 GiB` lower) |

Comparing **Section A vs Section B**: fixing `llama.cpp` at `10` threads previously overstated FORTHBrain's advantage as `2.12–2.37×` prefill / `1.60–1.62×` decode; allowing `llama.cpp` to use its faster measured thread counts (`16` prefill / `12` decode) narrows the measured gap to **`1.66–1.89×` prefill** and **`1.47–1.48×` decode** on these tested CPU workloads.

---

## C. Historical Reference Results (Superseded / Context Only)

- **`009I.6.R` (`10` threads, W3 55-tok, `Qwen3.8-27B`, M3 Max CPU):**
  - `llama.cpp repack=1`: `8.21` prefill tok/s, `2.49` `committed_fwd` decode tok/s.
  - `llama.cpp repack=0`: `7.03` prefill tok/s, `2.51` `committed_fwd` decode tok/s.
  - FORTHBrain `--gemm r002 --elem native`: `18.16–18.85` prefill tok/s, `4.05–4.10` `committed_e2e` decode tok/s (Run A JSON also listed `4.68` `sampled_tok_per_decode_s` — see `benchmark-convention-errata.md`).
- **Stale earlier figures removed from active docs:** Older README/docs entries (`2.6 tok/s`, `14.05 tok/s` incumbent prefill, `0.87 -> 4.10 tok/s` cross-milestone narrative) reflect pre-optimization builds and are not cross-engine release benchmarks.

---

## D. Workloads Not Tested (Explicit Boundaries)

This benchmark does **not** establish FORTHBrain superiority outside the measured envelope:

1. **Smaller models (`Qwen3.5-0.8B`):** In `009I.6.R` (`independent-performance-results.json`), pinned `llama.cpp` was **~3.4× faster** than FORTHBrain on 0.8B prefill (`155.3` vs `45.3` tok/s on CARD).
2. **Default (non-opt-in) FORTHBrain execution:** Compiled incumbent defaults run slower (~`13.9–14.0` tok/s prefill, ~`3.72–3.74` tok/s decode on 27B W3 in `009I.6.R`); opt-in `--gemm r002 --elem native` is required for the figures above.
3. **Long context (`2K–32K` tokens):** Only `55` and `185`-token prompts (`ctx=4096`) were tested here.
4. **GPU / Metal / Quantized KV / Newer `llama.cpp`:** Both engines forced CPU-only (`GGML_METAL=OFF`), F32 KV cache, flash-attention disabled, on pinned `llama.cpp` `fe14cad5` (2026-11-13). Metal GPU or quantized KV execution on `llama.cpp` is much faster and was not benchmarked.
5. **Other machines, OSes, and quantizations:** Single host (`Apple M3 Max`, macOS `27.2.1`), single model (`Qwen3.8-27B-UD-Q8_K_XL.gguf`).
