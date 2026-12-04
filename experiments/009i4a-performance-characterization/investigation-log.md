# Investigation Log — Experiment 009I.4A

Chronological engineering log of observations, measurements, root-cause diagnoses, accepted improvements, and preserved negative results.

## 1. Initial State and Model Audit

- Verified starting commit `07a838c45d89864ffcaf0f9031b5a96a563e9797` and preserved both pre-existing untracked recovery drafts (`tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs`).
- Verified `unittest` discovery count at start: **241 tests** (`220` at `009I.3` + `7` in `009I.3A` + `7` in `009I.3A.1` + `7` in `009I.3A.2`).
- Parsed GGUF headers without touching weight pages first so cold demand-paging could be measured cleanly:
  - `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B, `866` tensors, SHA-256 `af36ecb6...`): `26,984,032,256` B (`26.984 GB`) trunk weights per token + `2,542,796,800` B (`2.543 GB`) `BF16` `output.weight` = **`29,526,829,056` B (`29.527 GB`)** per decode token (`83.4%` `Q8_0`, `16.6%` `BF16`, `0%` `FP16`).
  - `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B, `320` tensors, SHA-256 `167183ae...`): `666.92 MB` trunk weights + `508.56 MB` tied `FP16` `token_embd.weight` = **`1,175.48 MB`** per decode token (`FP16` + `Q8_0`, `0%` `BF16`).

## 2. Three Cold/Warm Regimes and `gforth` vs. `gforth-fast`

- **Disk-cold first pass (`27B`, `nw=1`, `gforth`):** `33.82 s` (`1,681,339` hard NVMe page faults, `5.01 s` `sys`).
- **Process-cold / OS-warm (`27B`, `nw=1`):** `2.49–2.85 s` (`23–39` hard faults, `1,817,810` soft `page reclaims`, `1.12 s` `sys` faulting 16 KiB pages into process page tables).
- **In-process warm (`27B`, `nw=1`):**
  - `gforth`: **`876.4 ms/tok`** (`740.0 ms` trunk + `132.3 ms` logits + `3.8 ms` greedy sample).
  - `gforth-fast`: **`804.8 ms/tok`** (`672.5 ms` trunk + `132.3 ms` logits + `0.90 ms` greedy sample).
  - **Finding:** `009I.3/cli-usage.md` launched `gforth cli.fs`, whereas `gforth-fast` accelerates all remaining portable Forth loops (`op-silu-mul` `46.2 -> 11.0 ms`, `op-rmsnorm` `20.5 -> 5.8 ms`, `q35-tid` `11.6 -> 2.6 ms`, `vec-add-f32` `6.4 -> 2.1 ms`, `sample-greedy` `4.1 -> 0.9 ms`) by **`3.5x–4.7x`**, saving `~69 ms/token` immediately.

## 3. Complete-Model Component Profiling Findings

Non-invasive profiling of `Qwen3.8-27B` (`pos = 13`) accounted for `>99.9%` of wall time and uncovered five concrete inefficiencies:

1. **No CLI/engine worker control & pool destruction on reload/switch:** Default startup used `1` worker; `forthbrain-use-native` destroyed any active worker pool on reload or `/profile precision` restoration.
2. **Per-token linear GGUF tensor-directory searches (`q35-tid`):** `1,264` string-format + linear searches across `866` GGUF tensors ran *every token* (`11.58 ms/tok` in `gforth`, `2.56 ms/tok` in `gforth-fast`), including `24` redundant `attn_q_norm.weight` lookups inside the per-head norm loop of every full-attention block.
3. **Redundant activation quantization (`op-quant-q8_0` / `op-bf16-prepare`):** `q35r-block-inner` quantized identical `q35r-b-xnorm` 4 times (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`), and both block types quantized `b-post` twice (`ffn_up`, `ffn_gate`) — `448` `op-quant-q8_0` calls/token instead of `240`, and `49` `op-bf16-prepare` calls instead of `17`.
4. **Tiny-matrix multi-worker dispatch regression:** `ssm_alpha` and `ssm_beta` (`M=48, K=5120` in `27B`, `96` calls/tok; `M=16, K=1024` in `0.8B`, `36` calls/tok) regressed from `0.60 ms` (`1w`) to `2.82–3.84 ms` (`8–12w`) on `27B` and `84 µs -> 833 µs` on `0.8B` due to cross-L2-cluster barrier latency.
5. **Single-threaded SSM kernels + premature `spin=5000` worker sleep:** At `8–10` workers, single-threaded `op-ssm-delta` (`18.1 ms/tok`) and `op-ssm-conv` (`5.2 ms/tok`) became the largest non-GEMV bottlenecks AND created `~590 µs` idle gaps (plus `137 µs` `op-silu-mul` gaps) that exceeded `spin=5000` (`~15 µs`), forcing all worker pthreads into XNU kernel `pthread_cond_wait` over 100 times per token!

## 4. Runtime Hazard Discovered in Gforth 1.0.2 on macOS (`pthread_atfork` `ENOMEM`)

- During initial isolated scaling (when `bench-isolated-scaling.fs` called `pool-init` / `pool-destroy` ~140 times in one process), Gforth threw `uncaught exception: Cannot allocate memory` inside worker startup.
- **Root cause traced in `/Users/<user>/local/gforth-1.0.2/share/gforth/1.0.2/unix/pthread.fs` (lines 242–250):** Gforth's `thread-init` calls `pthread_atfork(...)` inside *every newly spawned thread*. macOS `libsystem_pthread` has a fixed per-process static table of `pthread_atfork` handlers (never reclaimed on `pthread_join`) and returns `ENOMEM` once exhausted (~90–120 thread creations per process).
- **Fix:** Updated `forthbrain-parallel-on` in `backends/apple-arm64/backend.fs` to reuse the already-running persistent worker pool whenever `pool-active @` is non-zero and `pool-nw @ = nw`, avoiding unnecessary thread destruction/re-creation across `/native` and `/profile` transitions.

## 5. Hardware DRAM Ceiling Measurement

- Built standalone NEON read probe (`build/009i4a/dram-bw-ref.c`, `2 GiB` buffer): Apple M3 Max's CPU-only DRAM read bandwidth is **`90.95 GB/s` (`1` thread)**, **`123.45 GB/s` (`2` threads)**, and saturates at **`126.1–127.15 GB/s` (`4–12` threads)** (matching Experiment `003A`'s `125.3–128.3 GB/s`).
- Reading `29.527 GB` of `27B` decode weights + `0.302 GB` of recurrent state once per token establishes a hard physical CPU-only DRAM floor of **`234.6 ms/token` (`4.26 tok/s`)** on this SoC. FORTHBrain's optimized `10`-worker decode (`275.1–277.1 ms/token`) achieves **`84.7%` of the theoretical infinite-compute CPU DRAM floor** end-to-end (and **`91.9%`** inside the GEMV kernels themselves!).

## 6. Evaluated Candidates Kept vs. Rejected

- **Kept (Milestone 1 — `1144eb4`):** Static per-layer tensor ID caches (`q35-ftids`, `q35r-rtids` keyed to `brain-gen-id`) + `q35-gemv-shared` activation reuse. Preserves exact scratch sizes (`650240` / `485440` B) and bit-for-bit outputs; saves `~190 ms` on W2 (`gforth 1w`) and `~48 ms` (`gforth-fast 10w`), plus eliminates `208` redundant `Q8_0` quantizations/token.
- **Kept (Milestone 2 — `5a7b8c8`):** Generic `pool-run-slices` in `src/parallel-gemv-q4_0-q8_0.fs`, head/channel-partitioned `pool-ssm-delta` (`18.1 -> 3.6 ms/tok`, `5.0x`) and `pool-ssm-conv` (`5.2 -> 2.1 ms/tok`, `2.4x`) over unmodified `libforth_ssm.dylib`, `M <= 64` serial fast-path in `pool-gemv-{q8_0,q4_1,f16,bf16}` (`3.40 -> 0.67 ms/tok`), and `spin = 30000` (`~120 µs` hybrid spin bridging `op-silu-mul` gaps, cutting `27B` W2 from `6.33 s -> 5.82 s` and `0.8B` W2 from `418 ms -> 274 ms`!). Bit-for-bit identical (`0` byte diffs).
- **Kept (Milestone 3 — `972f334`):** `fb-set-workers`, `fb-configured-workers`, `FORTHBRAIN_WORKERS`, and CLI `/workers [N]` with Tab/Enter completion and focused regression tests (`tests/test_performance_009i4a.py`).
- **Rejected — Pointer-stepped `silu-mul-f32` in `src/nn-ops.fs`:** Micro-benchmark showed only `6.85 ms -> 6.40 ms` (`-0.45 ms/tok` = `0.16%` on `27B`) because `libm` `fexp` dominates, not Forth address arithmetic. Left `src/nn-ops.fs` untouched.
- **Rejected — Switching `pool-f16-kernel` to `fused4`:** Saved `< 0.06 ms/tok` on `0.8B` at `8` workers (`4.40 -> 4.34 ms`), whereas keeping `fused2` guarantees exact bit-for-bit identity between `1`-worker and multi-worker native execution across all `248,320` logits.
- **Rejected — Partial KV zeroing in `q35-kv-reset`:** Full zeroing costs only `0.72 ms` (`cap=128`) to `2.92 ms` (`cap=4096`) and is required by historical state-reset contracts.
