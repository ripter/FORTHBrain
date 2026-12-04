# Dependency Analysis — Experiment 009I.4D: Batched Prompt Processing

## 1. Current Prompt Execution Path & Measured Bottlenecks

In FORTHBrain at starting commit `79dfd0ae178abe05821c005912a65a324f09a350`:
- Public generation entry points (`fb-generate-tokens` and `fb-generate-tokens-incremental` in `forthbrain.fs` / `src/generate-cached.fs`) invoke `arch-prefill ( ids n logits -- )`.
- On `Qwen3.5-0.8B` and `Qwen3.8-27B` (`src/qwen35-model.fs`), `q35m-prefill-exec` loops strictly token-by-token (`i = 0 .. n-1`), calling `q35m-core` through all `n_layer` trunk blocks (`24` on `0.8B`, `64` on `27B`) for each token before computing `q35m-logits` once on token `n - 1`.
- Because `Qwen3.8-27B-UD-Q8_K_XL.gguf` has **`26,981,335,040` bytes (`26.98 GB`)** of trunk weights (`24.625 GB` `Q8_0` + `2.349 GB` `BF16` + `7.86 MB` `F32` conv1d), far exceeding Apple M3 Max's caches (`2 × 16 MiB` P-core L2 + SLC), sequential token-by-token prefill streams the entire `26.98 GB` trunk from unified DRAM **once per prompt token**.
- At `10` workers (`009I.4A`), single-token prefill achieves `106.2 GB/s` end-to-end (`116.8 GB/s` inside GEMVs, `91.9%` of the measured `127.15 GB/s` CPU DRAM read ceiling), capping sequential `27B` prefill at **`3.91–3.94 tok/s`** (`~254–256 ms/token`) vs pinned `llama.cpp` CPU batched prefill at **`8.05 tok/s`** (`W3`, `55` tokens).

### Trunk Weight Traffic Inventory

| Model | Trunk Layers | `Q8_0` Trunk Bytes (`%`) | `BF16` Trunk Bytes (`%`) | `F16` Trunk Bytes (`%`) | `F32` Conv/Norm Bytes (`%`) | Vocab Projection (`1x` / prefill) |
|---|---:|---:|---:|---:|---:|---|
| **`Qwen3.8-27B`** | `64` (`48` rec + `16` full) | **`24,624,660,480 B` (`91.27%`)** | **`2,348,810,240 B` (`8.71%`)** | `0 B` (`0%`) | `7,864,320 B` (`0.03%`) | `output.weight`: `2.543 GB` `BF16` |
| **`Qwen3.5-0.8B`** | `24` (`18` rec + `6` full) | **`374,341,632 B` (`56.15%`)** | `0 B` (`0%`) | **`290,586,624 B` (`43.59%`)** | `1,769,472 B` (`0.27%`) | `token_embd.weight`: `508.56 MB` `F16` |

In `Qwen3.8-27B`:
- Every `ffn_gate`, `ffn_up`, and `ffn_down` (`64 × 3 = 192` matrices, `94.70 MB` each = `18.18 GB`), every recurrent `attn_qkv` (`55.71 MB`), `attn_gate` (`33.42 MB`), `ssm_out` (`33.42 MB`), `ssm_beta` (`0.26 MB`), `ssm_alpha` (`0.26 MB`), and every full-attention `attn_output` (`33.42 MB`) is **`Q8_0`** (`448` matrices/token = **`24.625 GB`**).
- Every full-attention `attn_q` (`125.83 MB`), `attn_k` (`10.49 MB`), and `attn_v` (`10.49 MB`) (`16 × 3 = 48` matrices/token = **`2.349 GB`**) is **`BF16`**.
- Accelerating batched `Q8_0` and `BF16` matrix projections covers **`100.0%` of matrix weight traffic** in the `27B` trunk; adding batched `F16` covers **`99.7%` of trunk weight traffic** in `Qwen3.5-0.8B`.

---

## 2. Dependency Classification Across Prompt Positions

During prompt prefill (full prompt or incremental suffix `ids[0 .. n-1]` starting at committed length `L_0` and position offset `pos0`), all token IDs in a chunk `t = 0 .. B-1` (`B <= n`) are known prior to execution. There is no sampling feedback between layer `N-1` of token `t` and layer `0` of token `t+1`. Therefore, **layer-major chunk execution** (`for blk in 0 .. n_layer-1` over `B` tokens) is mathematically identical to token-major execution (`for t in 0 .. B-1: for blk in 0 .. n_layer-1`), provided causal intra-layer dependencies are respected within each block.

| Stage / Operation | Code Location | Multi-Position Dependency | Batchable Across `B` Positions? | Execution Strategy in Batched Prefill |
|---|---|---|---|---|
| **Token embedding decode** | `q35m-embedding` (`src/qwen35-model.fs`) | Independent per token `ids[t]` | **Yes** (position-independent) | Decode `B` rows into contiguous `[B, d_model]` FP32 buffer `X_a`. |
| **Block input & post-attn RMSNorm** | `op-rmsnorm` (`src/nn-ops.fs`) | Independent per token `t`; shares small F32 weight vector (`4–20 KB`, L1-resident) | **Yes** (position-independent) | Loop `t = 0 .. B-1` calling `op-rmsnorm` into `[B, d_model]` buffer. |
| **Quantized activation prep (`Q8_0`)** | `op-quant-q8_0` -> `op-quant-q8_0-batch` | Independent per token `t` | **Yes** (shared across sibling projections) | Quantize `X[0..B-1, K]` once into `X_q8[0..B-1]` (`B * (K/32)*34` bytes) and share across consecutive `Q8_0` projections (`attn_qkv/gate/beta/alpha`, `attn_q/k/v`, `ffn_up/gate`). |
| **`BF16` activation prep** | `op-bf16-prepare` -> `op-bf16-prepare-batch` | Independent per token `t` | **Yes** (zero-copy no-op in `precision` mode A; batch round in mode B) | Prepare `[B, K]` once per shared input activation group. |
| **Recurrent input projections (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`)** | `q35r-block-inner` (`src/qwen35-recurrent.fs`) | Independent linear maps on `X_norm[0..B-1]` | **Yes — Batched GEMM** | Single weight pass per tensor across all `B` tokens (`op-matmul-q8_0` / `f16` / `bf16` / `f32`). |
| **Recurrent `ssm_beta` sigmoid & `ssm_alpha` softplus gate** | `op-ssm-sigmoid`, `op-ssm-gate` | Independent per token `t` (`n_v = 16` or `48` floats) | **Yes** (tiny elementwise) | Evaluate per token `t` inside or prior to recurrent step loop. |
| **Causal depthwise `conv1d` + SiLU** | `op-ssm-conv` (`q35r-conv-step`) | **CAUSAL**: token `t` reads rolling `kernel-1` window written by `t-1` (`q35r-conv-ptr`) | **No — Strictly Sequential (`t = 0..B-1`)** | Step `t = 0 .. B-1` in causal order using existing worker-parallel `pool-ssm-conv` (`0.045 ms/call` on 27B), updating `q35r-conv-base` at each step. |
| **Recurrent `Q/K` L2 norm & Gated DeltaNet state update** | `op-ssm-l2`, `op-ssm-delta` (`q35r-delta`) | **CAUSAL**: `M_t = exp(g_t) M_{t-1} + k_t (x) ((v_t - M_{t-1} k_t) beta_t)`, `o_t = (M_t q_t)/sqrt(s_k)` | **No — Strictly Sequential (`t = 0..B-1`)** | Step `t = 0 .. B-1` in causal order using existing head-parallel `pool-ssm-delta` (`0.075 ms/call` on 27B), updating `q35r-rec-base` in place and writing `Gated[t, value_dim]`. |
| **Recurrent gated RMSNorm (`ssm_norm * silu(z)`)** | `q35r-gate-out` | Independent per token `t` once `o_t` is produced | **Yes** | Produce `Gated[t, value_dim]` at step `t` so `[B, value_dim]` is contiguous for `ssm_out`. |
| **Recurrent output projection (`ssm_out`)** | `q35r-block-inner` | Independent linear map on `Gated[0..B-1]` | **Yes — Batched GEMM** | Single weight pass across `B` tokens -> `Out[0..B-1, d_model]`. |
| **Full-attention `Q+Gate`, `K`, `V` projections** | `q35-block-inner` (`src/qwen35-block.fs`) | Independent linear maps on `X_norm[0..B-1]` | **Yes — Batched GEMM** | Single weight pass per tensor (`attn_q`, `attn_k`, `attn_v`) across `B` tokens (`2.35 GB` BF16 on 27B). |
| **Per-head `Q`/`K` RMSNorm & NEOX M-RoPE** | `attn_q_norm`, `attn_k_norm`, `q35-rope-neox` | Independent per token `t` using exact position `pos_t = pos0 + L_0 + t` | **Yes** (position-parameterized) | Apply per token `t` at `pos_t = pos0 + L_0 + t`. |
| **KV cache write & Causal GQA Attention** | `q35-write-kv`, `op-attn-cached` | **CAUSAL**: query `t` at `pos_t` must write slot `L_0 + t` and attend strictly to slots `0 .. L_0 + t` (`pos <= pos_t`) | **Causal (`t = 0..B-1`)** | Step `t = 0 .. B-1` in causal order: write `(K[t], V[t], pos_t)` to slot `L_0 + t`, increment `q35-kv-len-v` to `L_0 + t + 1`, run `op-attn-cached` with `nvalid - 1 = L_0 + t`, apply `op-sigmoid-mul` with `Gate[t]` -> `Gated[t, nh*hd]`. |
| **Full-attention output projection (`attn_output`)** | `q35-block-inner` | Independent linear map on `Gated[0..B-1]` | **Yes — Batched GEMM** | Single weight pass across `B` tokens -> `AttnOut[0..B-1, d_model]`. |
| **Feed-forward `ffn_up`, `ffn_gate`, SwiGLU, `ffn_down`** | Both `q35` and `q35r` | Completely position-independent across all `B` tokens | **Yes — Batched GEMM** | Batched `ffn_up` & `ffn_gate` (sharing quantized `Post[0..B-1]`), per-token `op-silu-mul`, batched `ffn_down` (`18.18 GB` Q8_0 on 27B!). |
| **Residual connections (`vec-add-f32`)** | Both `q35` and `q35r` | Elementwise `[B, d_model]` | **Yes** | Per-token `vec-add-f32` (`B * d_model` elements). |
| **Final RMSNorm (`output_norm`) & Vocabulary Projection (`output.weight` / `op-lm-head`)** | `q35m-final-norm`, `q35m-logits`, `model-cached-prefill` | Only final prompt token `n - 1` produces next-token logits and observable `q35m-hidden` | **Avoided for `0 .. n-2`** | **Already avoided for `q35m-logits` (`2.54 GB`) in `q35m-prefill-exec` and `model-cached-prefill`!** Batched prefill additionally runs `q35m-final-norm` only once on the final token `n - 1` (copying `X_cur[last]` into `q35m-x`), preserving exact `q35m-hidden` and `q35m-logits` while skipping redundant `output_norm` passes on `0 .. n-2`. |
| **Worker pool dispatch** | `src/parallel-gemv-q4_0-q8_0.fs` | Static row partitioning of `[0, M)` across `nw` persistent pthreads | **Amortized `B`×** | Partition output rows `[r0, r0+cnt)` across `nw` workers once per batched matrix call; each worker computes its row slice across all `B` token activations before signaling completion (`496` GEMV dispatches/token reduced by `B`×). |

---

## 3. Interaction with Incremental Reuse, Pending Tokens, and Hooks

1. **Incremental Conversation State Reuse (`009I.4C`):**
   - `cgen-from-tokens-incremental` computes `reused` via `cgen-check-reuse` and invokes `arch-prefill` only on the newly appended suffix `init-ids + reused cells` of length `new-np = np - reused`.
   - At `arch-prefill` entry, `q35m-len-v == q35-kv-len-v == q35r-len == L_0` (`L_0 == 0` on full replay, `L_0 == reused` on incremental suffix) and `q35m-pos0-v == pos0` (`0` in standard generation, `>= 0` in `q35m-forward-last`).
   - Chunking `new-np` into chunks of `B_chunk = min(B_cfg, remaining)` (`e.g., 37 = 8 + 8 + 8 + 8 + 5`) naturally handles first-turn prompts, full-replay fallbacks, incremental suffixes, nonzero `pos0`, existing KV/recurrent/conv state, pending-token continuations (where `init-ids[reused]` is the previously uncommitted `cgen-pending-tok`), and uneven final batches.
2. **Failure & Transaction Safety:**
   - All token IDs, capacity bounds (`L_0 + n <= cap`), and context bounds (`pos0 + L_0 + n <= context_length`) are validated before mutating any state.
   - Any exception mid-chunk rolls back committed lengths via `q35m-txn-rollback` and marks `q35m-valid`, `q35-kv-valid`, and `q35r-valid` invalid (`0`), matching `009I.4C` invalidation guarantees.
3. **Activation Hooks, Custom Operations, and Sequential Fallback (Section 9):**
   - Qwen hooks (`q35-attn-gate-hook`, `q35-ffn-act-hook`, `q35r-conv-hook`, `q35m-layer-hook`) execute in token-major order during sequential prefill (`blk = 0..n_layer-1` for token `0`, then `blk = 0..n_layer-1` for token `1`, etc.) and may inspect `q35-cur-blk`, `q35-cur-pos`, or `q35m-x` per token.
   - Therefore, batched prefill checks a strict **batch eligibility predicate** before chunking:
     1. Configured batch size `B_cfg > 1` (`batch-disabled` when `B_cfg == 1`).
     2. Prompt token count `n > 1` (`single-token` when `n == 1`).
     3. Architecture supports batched prefill (`arch-sequential` for SmolLM2, whose existing sequential path is preserved unchanged per Section 11).
     4. All Qwen observation/intervention hooks are at their default no-op XTs (`q35-attn-gate-hook == 2drop`, `q35-ffn-act-hook == 2drop`, `q35r-conv-hook == 2drop`, `q35m-layer-hook == q35m-noop-layer-hook`); otherwise fall back with reason `hook-active`.
     5. Numerical profile / deferred operations match a validated consistent pair (`op-matvec-*` and `op-matmul-*` both native/pool or both portable precision; not `reference` GGML-emulation profile or user-overridden custom `op-matvec-*`); otherwise fall back with reason `reference-profile` or `custom-op`.
   - Whenever any fallback condition triggers, `q35m-prefill` executes the exact sequential `q35m-prefill-seq` path and records `effective_batch = 1` plus the explicit fallback reason.

---

## 4. Implementation Plan (Milestones A–D)

- **Milestone A:** Commit `dependency-analysis.md`, `batch-operation-contract.md`, portable batched operation boundaries in `src/batch-ops.fs`, baseline performance measurements (`baseline-performance.json`), and contract/portable correctness tests.
- **Milestone B:** Implement Forth-authored ARM64 NEON batched GEMM kernels (`src/arm64/generate-gemm.fs` -> `build/libforth_gemm.dylib`, `src/arm64/bind-gemm.fs`, `src/gemm-native.fs`, wired into `backends/apple-arm64/build.sh` and `backends/apple-arm64/backend.fs`) for `Q8_0 × Q8_0`, `BF16 × F32`, and `F16 × F32` with worker-pool row partitioning and exact `fused2` accumulation trees (`0`-byte diff vs sequential GEMV). Benchmark kernel batch sizes `1, 2, 4, 8, 16` (`kernel-benchmarks.json`).
- **Milestone C:** Integrate chunked batched prefill in `src/qwen35-block.fs`, `src/qwen35-recurrent.fs`, `src/qwen35-model.fs`, `src/architectures.fs`, `src/generate-cached.fs`, `forthbrain.fs`, and `tools/cli/cli.fs` (`/batch` command, `FORTHBRAIN_BATCH_SIZE`, stats & fallback observability, accurate progress callbacks). Validate all numerical, incremental, hook, and boundary scenarios on `Qwen3.5-0.8B` and `SmolLM2-135M`.
- **Milestone D:** Run bounded `Qwen3.8-27B` prefill/decode/memory benchmarks and 5-turn incremental conversation validation, compare against pinned `llama.cpp` CPU, run broad `unittest discover` once after stabilization, verify historical archive and recovery draft SHA-256 checksums, and commit the complete `009i4d-batched-prefill` archive.
