# FORTHBrain — Experiment 009I.4D: Batched Prompt Processing

## 1. Executive Summary & Experiment Metadata

- **Starting Commit:** `79dfd0ae178abe05821c005912a65a324f09a350`
- **Milestone Commits:**
  - **Milestone A (Dependency analysis & batch contract):** `2253d3bac63e92674891d308ac654539c01713ee`
  - **Milestone B (Forth-authored ARM64 NEON batched GEMM):** `2899b803281fac609ea3e2730a472a67397431cb`
  - **Milestone C (Qwen hybrid batched prefill, incremental reuse & CLI):** `d2083b6c3769be5320e699e622a3858865996d73`
  - **Milestone D (27B validation, broad regression & archive):** *recorded in the Milestone D commit wrapping this report*
- **Hardware:** Apple M3 Max (`14` CPU cores: `10` Performance + `4` Efficiency), `128 GB` unified memory, macOS `26.3` (`arm64`)
- **Models & Checksums:**
  - Development Brain: `/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`SHA-256: 167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`)
  - Final Validation Brain: `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`SHA-256: af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`)
  - Regression Brain: `build/models/SmolLM2-135M-Instruct-Q4_0.gguf`
  - Pinned Reference: `llama.cpp` commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (CPU-only `build/pinned-llama-build/bin`)
- **Agent Model Used:** Gemini 4 Carbon (Medium)

### Key Outcomes

1. **Complete-Model 27B Prefill Accelerated `3.29x–3.52x` (`1.73x–2.02x` Faster Than Pinned `llama.cpp` CPU):**
   - On `Qwen3.8-27B` (`10` workers), batched prompt processing at the recommended batch size **`B = 8`** improves prefill throughput from **`3.98–3.99 tok/s`** (`B = 1`) to **`13.11 tok/s`** (`13` tokens, **`0.993 s` TTFT**), **`13.53 tok/s`** (`32` tokens), **`14.05 tok/s`** (`55` tokens, **`3.52x`**), and **`14.00 tok/s`** (`128` tokens, reducing prefill from **`32.12 s` to `9.14 s`**).
   - Against the pinned 10-thread `llama.cpp` CPU reference on the identical `55`-token `W3` prompt, FORTHBrain (`14.05 tok/s`, `29.77 GB` RSS, `0.07 s` load) is **`1.73x` faster on prefill** and **`1.46x` faster on decode** (`3.67` vs `2.51 tok/s`) than repacked `llama.cpp` (`8.12 tok/s`, `56.16 GB` RSS, `9.25 s` load), and **`2.02x` faster on prefill** than `llama.cpp` zero-copy `mmap` (`6.95 tok/s`, `31.54 GB` RSS).
2. **Five-Turn Multi-Turn Conversation Latency Reduced `18.47x` End-to-End (Reuse + Batching):**
   - On the deterministic 5-turn `W5` `"COBALT"` workload (`Qwen3.8-27B`, `514` cumulative prompt tokens, `352` reused, `162` new), combining Experiment `009I.4C` exact-prefix reuse with `B = 8` batched prefill reduces cumulative prefill from **`129.290 s`** (forced `B = 1`) and **`40.820 s`** (incremental `B = 1`) to **`12.259 s`** (**`3.330x`** faster than incremental `B = 1`, **`10.547x`** faster than forced `B = 1`), and drops fifth-turn TTFT from **`42.780 s`** -> **`7.856 s`** -> **`2.316 s`** (**`3.392x`** vs incremental `B = 1`, **`18.470x`** total).
   - On `Qwen3.5-0.8B` (`8` workers), cumulative prefill drops from **`4.939 s`** (forced `B = 1`) -> **`1.556 s`** (incremental `B = 1`) -> **`0.973 s`** (incremental `B = 8`, **`1.599x`** vs incremental `B = 1`, **`5.076x`** total), with fifth-turn TTFT dropping **`1.689 s` -> `0.309 s` -> `0.195 s` (`8.650x` total)**.
3. **Zero-Byte-Difference (`0.0` ULP) Numerical Identity:**
   - Because the Forth-authored ARM64 NEON batched kernels (`gemm_q8_0_q8_0_forth_neon` `MR=2, NR=4` `SDOT` and `gemm_{bf16,f16}_f32_forth_neon` `MR=1, NR=4` binary64 `v.2d`) preserve the exact per-`(row, token)` accumulation and pairwise reduction trees of `fused2` GEMV, batched execution produces **`0` differing bytes (`0.0` ULP, identical SHA-256)** across hidden states, all `248,320` vocabulary logits, full-attention KV caches, Gated DeltaNet recurrent states, causal conv histories, and greedy token sequences across `B in {1, 2, 4, 8, 16}` on both `0.8B` and `27B`.
4. **Zero Decode Regression & Negligible Lazy Scratch Footprint:**
   - Single-token decode remains on the untouched `fb-forward` path (`3.65–3.69 tok/s` on `27B`, `68.5–72.7 tok/s` on `0.8B`).
   - Batch scratch is allocated lazily only when `batch_size >= 2`: **`0 B`** at default `B = 1`, **`610,304 B` (`596 KiB`)** on `0.8B` at `B = 8`, and **`2,477,568 B` (`2.36 MiB`, `+0.008%` RSS)** on `27B` at `B = 8`.
5. **Broad Regression & Archive Integrity:**
   - Broad `unittest discover` passed **`258/258`** tests (`0` failures, `0` errors, `0` skips; up from `251/251`).
   - All **`1,010`** historical archive files under `experiments/` and both pre-existing untracked recovery drafts remain byte-for-byte unchanged.

---

## 2. Dependency Analysis, Numerical Contract & Architecture Integration

Full design details are archived in `dependency-analysis.md`, `batch-operation-contract.md`, and `implementation-design.md`:

- **Reusable Batched Numerical Operations (`src/batch-ops.fs`):**
  - Added `Defer` hooks `op-quant-q8_0-batch`, `op-bf16-prepare-batch`, `op-matmul-q8_0`, `op-matmul-f16`, `op-matmul-bf16`, and `op-matmul-f32` with token-major row-contiguous input `X[B, K]` and output `Y[B, M]`, explicit bounds/overflow validation (`ERR-BATCH-SHAPE = -934`), `B = 1` delegation compatibility, and both `precision` (binary64) and `reference` (GGML-compatible) profile switching.
- **Forth-Authored ARM64 Native Backend (`src/arm64/generate-gemm.fs`, `src/gemm-native.fs`, `backends/apple-arm64/`):**
  - Emits `build/libforth_gemm.dylib` from Forth-authored ARM64 machine code:
    - `gemm_q8_0_q8_0_forth_neon`: `MR = 2` weight rows x `NR = 4` token columns (`8` independent `int32x4_t` `SDOT` accumulators `v16..v23` per `Q8_0` block load), handling arbitrary tail rows (`MR = 1`) and token columns (`NR in {1, 2, 3}`).
    - `gemm_bf16_f32_forth_neon` and `gemm_f16_f32_forth_neon`: `MR = 1` weight row x `NR = 4` token columns widened once to exact IEEE binary64 (`float64x2_t` `v.2d`) across `8` `float64x2_t` accumulators (`v16..v23`).
  - `src/gemm-native.fs` partitions `M` rows across the persistent POSIX worker pool (`src/pool-state.fs`) in single barrier dispatches (`M * K >= 65,536`) and fast-paths `B = 1` directly to single-token `pool-gemv-*`.
- **Hybrid Causal Chunked Prefill (`src/qwen35-recurrent.fs`, `src/qwen35-block.fs`, `src/qwen35-model.fs`, `src/generate-cached.fs`):**
  - For newly processed prompt suffixes `[start_idx .. np - 1]` of length `new_np >= 2`, `cgen-prefill-range` steps in chunks `bc = min(B, rem)`:
    1. All position-independent linear projections across the `64` (`27B`) or `24` (`0.8B`) hybrid layers — `attn_qkv`, `ssm_dt`, `ssm_a`, `ssm_beta`, `ssm_out`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, and `ffn_down` — execute as batched `op-matmul-*` calls sharing each weight matrix across `bc` tokens.
    2. Causal operations (`op-ssm-conv`, `op-ssm-delta` recurrent state update `S_t`, RoPE + KV cache append + causal masked GQA `op-attn-cached` at exact position `pos0 + t`) step strictly in causal order `t = 0 .. bc - 1` within each layer before batched output/FFN projections proceed.
    3. Intermediate vocabulary projections (`output.weight`, `248,320 x d_model` — `1.34 GB` per token on `27B`) are omitted for non-final prompt tokens `[0 .. new_np - 2]` and computed once on the final prompt token `np - 1`, saving `3.6 ms/token` on `0.8B` and `~11 ms/token` (`1.34 GB` DRAM read/tok) on `27B` without altering persistent state or final logits.
  - **Safe Sequential Fallback:** Automatically falls back to token-major `fb-forward` with explicit reason codes (`batch-size-1`, `single-token`, `arch-sequential`, `hook-active`, `custom-op`) whenever `B = 1`, `new_np <= 1`, the loaded architecture has no batched prefill hook (`SmolLM2`), an activation inspection/intervention hook is active, or a user replaces a single-token `op-matvec-*` `Defer` word without a paired batched kernel. Mid-batch exceptions reset `cgen-valid`, `q35-kv`, and `q35r` state atomically (`fb-reset`).

---

## 3. Isolated DRAM-Streaming Kernel Benchmarks

Swept across all real `Qwen3.5-0.8B` (`8` workers) and `Qwen3.8-27B` (`10` workers) layer tensors in token-outer, layer-inner streaming order (`kernel-benchmarks.json`, median of `5` runs on `0.8B`, `3` runs on `27B`):

| Tensor Group | Model & Workers | Shape `[M, K]` | Sweep Bytes | `B=1` (`us/tok`) | `B=2` (`us/tok`, speedup) | `B=4` (`us/tok`, speedup) | `B=8` (`us/tok`, speedup, eff. BW) | `B=16` (`us/tok`, speedup) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `attn_q` (`F16`) | `0.8B` (`8w`, `6` layers) | `[4096, 1024]` | `50.3 MB` | `54.00` | `50.83` (`1.06x`) | `43.71` (`1.29x`) | **`43.77` (`1.27x`, `191.7 GB/s`)** | `43.64` (`1.25x`) |
| `ffn_gate` (`Q8_0`) | `0.8B` (`8w`, `24` layers) | `[3584, 1024]` | `93.1 MB` | `33.28` | `20.72` (`1.29x`) | `19.03` (`1.40x`) | **`16.44` (`1.56x`, `237.1 GB/s`)** | `15.56` (`1.61x`) |
| `attn_q` (`BF16`) | `27B` (`10w`, `16` layers) | `[12288, 5120]` | `2.01 GB` | `1027.50` | `611.38` (`1.63x`) | **`526.75` (`1.93x`)** | **`539.75` (`1.84x`, `233.1 GB/s`)** | `531.92` (`1.88x`) |
| `attn_qkv` (`Q8_0`) | `27B` (`10w`, `48` layers) | `[10240, 5120]` | `2.67 GB` | `517.75` | `270.38` (`1.69x`) | `158.84` (`2.89x`) | **`114.38` (`3.87x`, `487.0 GB/s`)** | `115.05` (`3.82x`) |
| `ffn_gate` (`Q8_0`) | `27B` (`10w`, `64` layers) | `[17408, 5120]` | `6.06 GB` | `818.00` | `423.69` (`1.78x`) | `236.38` (`3.19x`) | **`162.78` (`4.63x`, `581.8 GB/s`)** | `167.05` (`4.52x`) |

Throughput saturates cleanly at **`B = 8`** (`581.8 GB/s` logical weight throughput on `27B` `Q8_0` `ffn_gate`, `4.63x` over sequential `GEMV`); `B = 16` shows slight L2 tile pressure (`4.52x`), confirming no justification to expand beyond `B = 16`.

---

## 4. Complete-Model Performance Benchmarks

Measured back-to-back in controlled processes with greedy decoding (`8` generated tokens) and warmup (`complete-model-benchmarks.json`).

### 4.1 `Qwen3.8-27B` (`10` Workers, `precision` Profile)

| Workload | Prompt Tokens | Batch Size (`cfg / eff`) | Prefill Median (`s`) | Spread (`ms`) | Prefill (`tok/s`) | Speedup vs `B=1` | TTFT (`s`) | Decode (`tok/s`) | Batch Scratch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W2` | `13` | `1 / 1` | `3.268` | `4.7` | `3.98` | `1.00x` | `3.269` | `3.69` | `0 B` |
| `W2` | `13` | `4 / 4` | `1.344` | `0.2` | `9.67` | `2.43x` | `1.345` | `3.70` | `1.18 MiB` |
| **`W2`** | **`13`** | **`8 / 8`** | **`0.992`** | **`3.3`** | **`13.11`** | **`3.29x`** | **`0.993`** | **`3.67`** | **`2.36 MiB`** |
| `len32` | `32` | `1 / 1` | `8.019` | `32.7` | `3.99` | `1.00x` | `8.020` | `3.65` | `0 B` |
| `len32` | `32` | `2 / 2` | `4.524` | `0.6` | `7.07` | `1.77x` | `4.525` | `3.69` | `0.59 MiB` |
| `len32` | `32` | `4 / 4` | `2.873` | `1.4` | `11.14` | `2.79x` | `2.874` | `3.68` | `1.18 MiB` |
| **`len32`** | **`32`** | **`8 / 8`** | **`2.365`** | **`28.4`** | **`13.53`** | **`3.39x`** | **`2.366`** | **`3.69`** | **`2.36 MiB`** |
| `len32` | `32` | `16 / 16` | `2.310` | `11.9` | `13.85` | `3.47x` | `2.311` | `3.67` | `4.73 MiB` |
| `W3` | `55` | `1 / 1` | `13.778` | `16.7` | `3.99` | `1.00x` | `13.779` | `3.67` | `0 B` |
| **`W3`** | **`55`** | **`8 / 8`** | **`3.916`** | **`0.4`** | **`14.05`** | **`3.52x`** | **`3.917`** | **`3.67`** | **`2.36 MiB`** |
| `W3` | `55` | `16 / 16` | `3.888` | `6.6` | `14.15` | `3.54x` | `3.889` | `3.68` | `4.73 MiB` |
| `len128` | `128` | `1 / 1` | `32.120` | `1.4` | `3.99` | `1.00x` | `32.121` | `3.65` | `0 B` |
| **`len128`** | **`128`** | **`8 / 8`** | **`9.144`** | **`10.0`** | **`14.00`** | **`3.51x`** | **`9.145`** | **`3.65`** | **`2.36 MiB`** |

### 4.2 `Qwen3.5-0.8B` (`8` Workers) & `SmolLM2-135M` (`1` Worker Regression)

| Model | Workload | Tokens | `B=1` Prefill (`tok/s`) | `B=2` (`tok/s`) | `B=4` (`tok/s`) | **`B=8` (`tok/s`, speedup)** | `B=16` (`tok/s`) | Decode (`tok/s`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` | `len8` | `8` | `109.51` | `142.47` | `162.69` | **`172.34` (`1.57x`)** | `173.30` (`eff=8`) | `72.54` |
| `Qwen3.5-0.8B` | `len32` | `32` | `114.74` | `150.04` | `156.86` | **`183.36` (`1.60x`)** | `185.99` (`1.62x`) | `72.49` |
| `Qwen3.5-0.8B` | `W3` | `55` | `113.37` | — | — | **`182.75` (`1.61x`)** | `184.33` (`1.63x`) | `69.41` |
| `Qwen3.5-0.8B` | `len128` | `128` | `112.81` | `147.87` | `155.02` | **`180.19` (`1.60x`)** | `182.56` (`1.62x`) | `70.64` |
| `Qwen3.5-0.8B` | `len256` | `256` | `109.51` | `145.73` | `152.98` | **`178.51` (`1.63x`)** | `181.64` (`1.66x`) | `68.45` |
| `SmolLM2-135M` | `len8..128` | `8..128` | `300.91–326.60` | — | — | `300.01–327.37` (`arch-sequential`, `1.00x`) | — | `227.8–268.5` |

### 4.3 Controlled Comparison Against Pinned `llama.cpp` CPU Reference (`fe14cad5`)

| Engine & Mode | Model | Workers / Threads | Load Time | `W2` (`13` tok) Prefill | `W3` (`55` tok) Prefill | Decode (`tok/s`) | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| **FORTHBrain (`B = 8`, `mmap`)** | **`Qwen3.8-27B`** | **`10`** | **`0.072 s`** | **`13.11 tok/s` (`0.992 s`)** | **`14.05 tok/s` (`3.916 s`)** | **`3.67`** | **`29.77 GB`** |
| FORTHBrain (`B = 1`, `mmap`) | `Qwen3.8-27B` | `10` | `0.072 s` | `3.98 tok/s` (`3.268 s`) | `3.99 tok/s` (`13.778 s`) | `3.67` | `29.77 GB` |
| `llama.cpp` CPU (`repack=1`, default) | `Qwen3.8-27B` | `10` | `9.249 s` | `6.82 tok/s` (`1.906 s`) | `8.12 tok/s` (`6.770 s`) | `2.51` | `56.16 GB` |
| `llama.cpp` CPU (`repack=0`, `mmap`) | `Qwen3.8-27B` | `10` | `1.183 s` | `6.63 tok/s` (`1.960 s`) | `6.95 tok/s` (`7.917 s`) | `2.51` | `31.54 GB` |
| **FORTHBrain (`B = 8`, `mmap`)** | `Qwen3.5-0.8B` | `8` | `0.075 s` | — | **`182.75 tok/s` (`0.301 s`)** | `69.41` | `1.25 GB` |
| `llama.cpp` CPU (`repack=1`, default) | `Qwen3.5-0.8B` | `8` | `0.245 s` | `468.55 tok/s` (`0.028 s`) | `626.84 tok/s` (`0.088 s`) | `83.26` | `1.67 GB` |

On the primary `27B` target, FORTHBrain `B = 8` achieves **`1.73x` higher prefill throughput** and **`1.46x` higher decode throughput** than repacked `llama.cpp` while using **`26.39 GB` less resident RAM** (`29.77 GB` vs `56.16 GB`) and **`128x` faster model open** (`0.072 s` vs `9.249 s`). On `0.8B`, where matrix projections fit in cache and take `<2.4 ms/tok`, single-threaded portable Forth elementwise/RMSNorm loops (`~3.0 ms/tok`) bound FORTHBrain to `183 tok/s` vs C++ `llama.cpp`'s `627 tok/s` (documented in `remaining-limitations.md`).

---

## 5. Five-Turn Conversation Validation (Reuse + Batched Prefill)

Deterministic 5-turn `W5` `"COBALT"` conversation (`thinking=off`, `preserve_history_thinking=on`, greedy `temp=0`, `incremental-conversation-benchmarks.json`):

| Brain & Workers | Configuration | Cum. Prompt | Reused | New Processed | Cum. Prefill (`s`) | New-Token `tok/s` | Turn-5 TTFT (`s`) | Turn-5 Reply | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `Qwen3.5-0.8B` (`8w`) | Forced replay, `B = 1` | `529` | `0` | `529` | `4.939` | `107.11` | `1.689` | `COBALT` | `1.251 GB` |
| `Qwen3.5-0.8B` (`8w`) | Forced replay, `B = 8` | `529` | `0` | `529` | `3.118` | `169.65` | `1.055` | `COBALT` | `1.251 GB` |
| `Qwen3.5-0.8B` (`8w`) | Incremental, `B = 1` | `529` | `367` | `162` | `1.556` | `104.13` | `0.309` | `COBALT` | `1.251 GB` |
| **`Qwen3.5-0.8B` (`8w`)** | **Incremental, `B = 8`** | **`529`** | **`367`** | **`162`** | **`0.973` (`1.60x` / `5.08x`)** | **`166.49`** | **`0.195` (`1.58x` / `8.65x`)** | **`COBALT`** | **`1.251 GB`** |
| `Qwen3.8-27B` (`10w`) | Forced replay, `B = 1` | `514` | `0` | `514` | `129.290` | `3.98` | `42.780` | `COBALT` | `29.769 GB` |
| `Qwen3.8-27B` (`10w`) | Incremental, `B = 1` | `514` | `352` | `162` | `40.820` | `3.97` | `7.856` | `COBALT` | `29.769 GB` |
| **`Qwen3.8-27B` (`10w`)** | **Incremental, `B = 8`** | **`514`** | **`352`** | **`162`** | **`12.259` (`3.33x` / `10.55x`)** | **`13.22`** | **`2.316` (`3.39x` / `18.47x`)** | **`COBALT`** | **`29.771 GB`** |

---

## 6. Numerical Correctness & Memory Impact

### 6.1 Byte-Exact (`0`-Byte-Diff) Verification (`numerical-correctness-results.json`)

- **`Qwen3.8-27B` (`10w`):**
  - `W3` (`55` prompt + `8` greedy tokens) at `B = 1`, `B = 8`, and `B = 16`: **`0` differing bytes** (`hidden SHA-256: 6da03cc74961bd78e02f2a0f9e3a3ff05f42d45d5111db3cc03454d6e6d6305e`, `logits SHA-256: 096e63a86f7bb813db39a82019fe7b8406d22e85b14f8732fbe097758e8a1b9e`, greedy IDs `9,256,2972,10327,7428,770,20675,92217`).
  - Five-turn `W5` Turn-5 across Forced `B = 1`, Incremental `B = 1`, and Incremental `B = 8`: **`0` differing bytes** (`hidden SHA-256: f26a972bbdd1de6da1cf8cdce2b1b70621a9f7fe893e78f5736f76f947933800`, `logits SHA-256: f171013e1eb25cb19477e6c36941a2316572a5de870066dfc103f47259062975` — matching Experiment `009I.4C`'s archived hashes byte-for-byte).
  - Automated unit test `tests/batched-prefill-qwen27b-009i4d.fs`: verifies **`0` differing bytes** across all `16` full-attention KV caches, `48` DeltaNet recurrent states, `48` conv histories, hidden states, and `248,320` logits across uneven Turn 1 (`9` tokens = `8 + 1`) and incremental Turn 2 (`reused = 9, new = 5`).
- **`Qwen3.5-0.8B` (`1w` & `8w`, `precision` & `reference`):**
  - `tests/batched-prefill-qwen08b-009i4d.fs` verifies **`0` differing bytes** across intermediate layer outputs (`blk.0` recurrent + `blk.3` full attention), `B in {1, 2, 4, 8, 16}`, uneven prompts (`9, 13, 19`), short prompts (`1, 3`), capacity boundaries (`cap = 16`), nonzero `pos0 = 7`, portable `precision` & `reference` profiles, 5-turn incremental reuse (`hidden SHA-256: 977cc7fd...`, `logits SHA-256: 7cbbeb97...`), pending-token continuation, full-replay fallback, hook/custom-op sequential fallback, and mid-batch exception state invalidation.

### 6.2 Memory Impact (`memory-results.json`, `cap = 256`)

| Brain | Batch Size | Lazy Batch Scratch | Single-Token Scratch | Context State | Max RSS | Peak Footprint |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` | `B = 1` | `0 B` | `8,192 B` | `26,498,048 B` | `1,249,460,224 B` | `62,014,784 B` |
| `Qwen3.5-0.8B` | `B = 8` | `610,304 B` (`596 KiB`) | `8,192 B` | `26,498,048 B` | `1,250,050,048 B` | `62,588,200 B` |
| `Qwen3.5-0.8B` | `B = 16` | `1,220,608 B` (`1.16 MiB`) | `8,192 B` | `26,498,048 B` | `1,250,656,256 B` | `63,178,000 B` |
| `Qwen3.8-27B` | `B = 1` | `0 B` | `40,960 B` | `190,452,736 B` | `29,767,041,024 B` | `241,292,792 B` |
| **`Qwen3.8-27B`** | **`B = 8`** | **`2,477,568 B` (`2.36 MiB`)** | **`40,960 B`** | **`190,452,736 B`** | **`29,769,465,856 B`** | **`243,717,624 B`** |
| `Qwen3.8-27B` | `B = 16` | `4,955,136 B` (`4.73 MiB`) | `40,960 B` | `190,452,736 B` | `29,772,070,912 B` | `246,322,680 B` |

---

## 7. Interactive CLI & Reproducible Benchmark Commands

### 7.1 Interactive CLI Launch (`Qwen3.8-27B`, Recommended `10` Workers + `B = 8`)

```sh
sh tools/cli/ensure-gforth-libcc.sh
PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH" \
FORTHBRAIN_LIBDIR="$PWD/build" \
XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
FORTHBRAIN_WORKERS=10 \
FORTHBRAIN_BATCH_SIZE=8 \
gforth-fast cli.fs
```

Inside `fb>`:
```text
/context 2048
/load-experimental-27b /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
/thinking off
/stats on
/batch          # inspect configured batch size (default 1 if FORTHBRAIN_BATCH_SIZE unset)
/batch 8        # enable 8-token batched prefill
/batch seq      # conservative sequential fallback (batch_size = 1)
```

Turn statistics (`stats:`) report `prompt=N (reused=R new=P ...) batch=EFF/CFG` (or `batch=1/CFG(reason)` when a sequential fallback occurs).

### 7.2 Reproducible Benchmark & Test Commands

```sh
# Build Apple ARM64 native libraries (including libforth_gemm.dylib)
sh backends/apple-arm64/build.sh

# Focused 009I.4D unit & integration suite (7/7 tests: portable contract, native GEMM, SmolLM2, 0.8B, CLI, PTY, 27B)
PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH" \
TERM=xterm-256color FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
python3 -m unittest tests.test_batched_prefill_009i4d -v

# Re-run isolated DRAM-streaming kernel benchmarks
python3 experiments/009i4d-batched-prefill/tools/run_kernel_benchmarks.py

# Re-run complete-model, 5-turn incremental+batched, memory, and pinned llama.cpp benchmarks
python3 experiments/009i4d-batched-prefill/tools/run_milestone_d_benchmarks.py

# Verify historical archive checksums and preserved untracked recovery drafts
python3 experiments/009i4d-batched-prefill/tools/verify_archive_integrity.py

# Full repository regression discovery (258/258 passing)
python3 experiments/009i4d-batched-prefill/tools/run_broad_regression.py
```

---

## 8. Regression & Archive Integrity Summary

- **Focused 009I.4D Suite (`tests.test_batched_prefill_009i4d`):** `7/7` passing (`0` failures, `0` skips).
- **Broad Repository Discovery (`regression-results.json`):** **`258/258` passing** (`0` failures, `0` errors, `0` skips; `1617.719 s`).
- **Historical Archive & Recovery Draft Integrity (`archive-integrity.json`):**
  - All **`1,010`** tracked files under `experiments/` at starting commit `79dfd0ae178abe05821c005912a65a324f09a350` verified byte-for-byte identical (`manifest SHA-256: 67adf175fcef2ffad2a812af96d97945b3ea2a194d5e86ed31d249a50cefe612`).
  - Both untracked recovery drafts (`tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs`) verified untracked and byte-for-byte identical.
