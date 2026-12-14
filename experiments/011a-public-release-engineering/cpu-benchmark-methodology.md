# FORTHBrain 011A — Bounded Fair CPU Benchmark Methodology (§15)

## 1. Objective & Scope

Addresses the limitation identified in `009I.6.R2`: prior `Qwen3.8-27B` CPU comparisons against pinned `llama.cpp` compared both engines only at `10` threads on a single `55`-token W3 prompt without establishing whether `llama.cpp` or FORTHBrain preferred a different thread count on this 16-core host or on a longer prompt.

This benchmark performs a **bounded, CPU-only, two-stage sequential comparison** across thread counts `8, 10, 12, 16` on two identical integer token prompts (`W3`, `55` tokens; `CARD`, `185` tokens). It does **not** conduct an exhaustive tuning sweep across every runtime flag, quantization format, context length, or model size.

## 2. Software, Hardware & Model Revisions

| Component | Exact Value / Verification |
|---|---|
| **FORTHBrain baseline** | Commit `e285832d22f8950cc5e49d567c7e2bb36575eb87` (011A Milestone 2) |
| **Gforth runtime** | `gforth-fast` `1.0.2` (`/Users/<user>/local/gforth-1.0.2/bin/gforth-fast`) |
| **FORTHBrain execution profile** | Opt-in optimized native ARM64 (`--gemm r002 --elem native`, batch `B = 8`, `n_ctx = 4096`, `OPENBLAS_NUM_THREADS=1`, stream off, greedy, state reuse off) |
| **Pinned `llama.cpp` revision** | `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`build/pinned-llama-build/bin/`, `libllama.1.0.0.dylib` SHA-256 `f6866eb6...`, `libggml-cpu.1.0.0.dylib` SHA-256 `7a2ea1e1...`) |
| **Pinned `llama.cpp` CMake flags** | `CMAKE_BUILD_TYPE=Release`, `GGML_NATIVE=ON`, `GGML_METAL=OFF`, `GGML_BLAS=OFF`, `GGML_ACCELERATE=ON`, `BUILD_SHARED_LIBS=ON` |
| **Pinned `llama.cpp` runtime config** | `n_gpu_layers = 0` (CPU only), `n_ctx = 4096`, `n_batch = 512`, `n_ubatch = 512`, `flash_attn_type = DISABLED`, `type_k = F32`, `type_v = F32`, greedy argmax; evaluated under both `use_extra_bufts = false` (`repack=0`, mmap) and `use_extra_bufts = true` (`repack=1`, CPU weight repacking) |
| **Model artifact** | `Qwen3.8-27B-UD-Q8_K_XL.gguf`, `31,457,991,680` bytes, SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377` (`logs/qwen27b-sha256.txt`) |
| **Hardware & OS** | Mac15,9 (`Apple M3 Max`), `16` CPU cores (`12` Performance + `4` Efficiency), `128 GiB` unified memory, macOS `27.2.1` (`26B131`) |

## 3. Identical Token Sequences & Measurement Boundaries

Both drivers (`probes/forthbrain-bench-011a.fs` and `probes/llama-bench-011a.c`) execute hardcoded identical integer token arrays verified against the model's `248,320`-entry vocabulary tokenizer:

- **`W3` (`55` tokens):** Exact 55-token array from `009I.4A` / `009I.4D` / `009I.6.R`.
- **`CARD` (`185` tokens):** Synthetic Sera Voss meteorological quartermaster prompt from `009I.6`, pre-tokenized via `fb-tokenize` to identical 185 token IDs.

For every iteration (`max_new = 8`, greedy argmax, state cleared via `fb-reset` / `llama_memory_clear`):
- **`prefill_us`**: full prompt forward pass computing token `0` logits (excludes sampling token `0`).
- **`decode_fwd_us`**: sum of ONLY the `fwd_calls = ng - 1 = 7` single-token forward passes (excludes sampling and token `0` already forwarded during prefill).
- **`decode_us` (`decode_e2e_ms`)**: wall clock over sampling token `0` plus `7` decode forward+sample steps.
- **`sample_us`**: greedy argmax overhead across all `8` generated tokens.
- Per `benchmark-convention-errata.md` (X2), primary cross-engine decode throughput is reported as **`committed_decode_step_fwd_tok_s` = `7 / decode_fwd_s`**, alongside **`committed_decode_step_e2e_tok_s` = `7 / decode_e2e_s`** and **`sampled_tok_per_decode_s` = `8 / decode_e2e_s`** (for historical JSON reconciliation).

## 4. Two-Stage Design, Ordering & Host Discipline

- **Stage 1 (Thread screening):** Thread counts `8, 10, 12, 16` (`1` untimed warmup + `2` timed repetitions per prompt).
- **Stage 2 (Confirmation):** Repeated measurements (`1` untimed warmup + `5` timed repetitions per prompt) at matched `10` threads and at each engine's best Stage 1 thread count (deduplicated: FORTHBrain `[10, 12]`; `llama.cpp repack=0` `[10, 12, 16]`; `llama.cpp repack=1` `[10, 12, 16]`).
- **Sequential ordering (`FORTHBrain` -> `llama.cpp repack=0` -> `llama.cpp repack=1`):** Never overlaps two 27B processes and runs FORTHBrain before `llama.cpp repack=1` (`~52.5 GiB` RSS) to prevent macOS memory-compressor carryover observed in `009I.6.R` Run B.
- **Disclosed configuration differences:** FORTHBrain prefills in microbatches of `B = 8` (1940 MB-class working set + 27.7 GiB mmap RSS), whereas `llama.cpp` uses `n_batch = n_ubatch = 512` (evaluating W3/CARD in a single batched pass). FORTHBrain runs 1 process per thread count (minimal reload `0.15 s` mmap), while `llama.cpp` switches threads via `llama_set_n_threads(ctx, nt, nt)` within a single loaded process per mode/stage so `repack=1` does not redundantly repack 31.46 GB four times. All child processes are wrapped with `/usr/bin/time -l` for max RSS and tracked via `tools/bench-pids.py` (`build/tmp/011a/pids/`).

## 5. Host Conditions Observed

- **Pre-benchmark (`logs/host-state-bench-pre.txt`, 23:44 UTC):** AC power 100%, memory free `96%`, `vm.swapusage` used `26.38M`, load `1.95 2.07 2.28`, owner `llama-server` PID `68188` (port 8080, `-ngl 999`) idle at `0.4%` CPU.
- **Post-benchmark (`logs/host-state-bench-post.txt`, 00:30 UTC):** AC power 100%, memory free `87%`, `vm.swapusage` used `26.38M` (zero new swap growth), compressor active `841,396` pages from final `repack=1` phase, owner `llama-server` PID `68188` untouched (`0.0%` CPU). Zero live owned PIDs remain under `build/tmp/011a/pids/`.
