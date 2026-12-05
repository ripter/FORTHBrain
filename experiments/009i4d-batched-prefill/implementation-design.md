# Implementation Design — Experiment 009I.4D: Batched Prompt Processing

## 1. Module Boundaries

Batched prompt prefill is implemented across four strictly separated layers without introducing external dependencies, weight repacking, or a second inference engine:

1. **Portable Batch Contracts (`src/batch-ops.fs` & `src/batch-config.fs`):**
   - Defines `op-quant-q8_0-batch`, `op-bf16-prepare-batch`, `op-matmul-q8_0`, `op-matmul-f16`, `op-matmul-bf16`, and `op-matmul-f32`, plus bounds-checked scratch size calculators (`batch-f32-bytes`, `batch-q8-bytes`) and shared batch configuration/fallback state (`arch-prefill-batch-cfg`, `arch-last-eff-batch`, `arch-last-batch-fb`).
2. **Optional Native ARM64 Backend (`src/arm64/generate-gemm.fs`, `src/arm64/bind-gemm.fs`, `src/gemm-native.fs`, `backends/apple-arm64/`):**
   - Forth-authored ahead-of-time ARM64 NEON+SDOT assembly (`build/libforth_gemm.dylib`) exporting:
     - `gemm_q8_0_q8_0_forth_neon`: `MR = 2` weight rows × `NR = 4` token columns in-register (`16` `v.4s` accumulators across `v0..v15`, `NR = 2`/`1` and `MR = 1` tails), sharing each weight load across `4` tokens in registers and across larger `B` (`8, 16`) in the `128 KiB` P-core L1D cache (`2` rows at `K=17408` = `36.1 KiB`). Preserves the exact 2-block-unrolled `v.4s` accumulation and pairwise `faddp` tree of `gemv_q8_0_q8_0_forth_fused2` (`0` ULP difference).
     - `gemm_bf16_f32_forth_neon` & `gemm_f16_f32_forth_neon`: `MR = 1` weight row × `NR = 4` token columns in-register (`16` `v.2d` IEEE binary64 accumulators across `v0..v15`, `NR = 2`/`1` tails), widening weights to exact IEEE binary64 once per `4` tokens and preserving the exact `4 × v.2d` accumulation tree of `gemv_{bf16,f16}_f32_forth_fused2` (`0` ULP difference).
   - `pool-gemm-q8_0`, `pool-gemm-bf16`, and `pool-gemm-f16` partition output rows `[0, M)` across `pool-nw` persistent pthreads using `partition-align4` and pass `ldy = M` so each worker writes `Y[b, r0..r0+cnt-1]` directly in place with zero transpose copies. `B = 1` dispatches directly to `pool-gemv-*`.
3. **Hybrid Architecture Chunking (`src/qwen35-block.fs`, `src/qwen35-recurrent.fs`, `src/qwen35-model.fs`):**
   - `q35m-ensure-batch` lazily allocates one shared model-level batch arena (`~310 KB/token` on `27B`, `~76 KB/token` on `0.8B`; `0` bytes allocated at `B = 1`).
   - `q35m-prefill-batched` processes `ids[0..n-1]` in chunks `bsz = min(bcfg, n - off)`:
     - `bsz == 1` (trailing 1-token tail) invokes `q35m-core` directly.
     - `bsz >= 2` invokes `q35m-chunk-core`: decodes `bsz` embeddings into `q35b-xa`, sweeps layers `0 .. n_layer - 1` (`q35-block-batch` on full-attention blocks, `q35r-block-batch` on Gated DeltaNet recurrent blocks), runs `q35m-final-norm` only on the final chunk (`off + bsz == n`), commits `q35m-toks` and hybrid lengths atomically, and emits `PROGRESS-PREFILL` callbacks at completed chunk boundaries.
   - Within `q35-block-batch`: `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_up`, `ffn_gate`, and `ffn_down` execute as batched GEMMs while per-head Q/K RMSNorm, NEOX M-RoPE, KV slot writes (`q35-write-kv`), and `op-attn-cached` step causally for `t = 0 .. bsz - 1`.
   - Within `q35r-block-batch`: `attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_out`, `ffn_up`, `ffn_gate`, and `ffn_down` execute as batched GEMMs while `op-ssm-conv` (with immediate rolling history commit per token) and `op-ssm-delta` step causally for `t = 0 .. bsz - 1`.
4. **Public Engine & CLI (`forthbrain.fs`, `src/generate-cached.fs`, `tools/cli/cli.fs`):**
   - Exposes `fb-set-batch-size`, `fb-batch-size`, `fb-last-effective-batch`, `fb-last-batch-fallback`, `fb-last-batch-fallback$`, `fb-batch-scratch-bytes`, `FORTHBRAIN_BATCH_SIZE`, and CLI `/batch [N|seq]`.
   - Preserves single-token `arch-step` decode completely untouched.

---

## 2. Sequential Fallback Conditions

`q35m-batch-fallback-reason` and `smollm2-arch-prefill` guarantee safe sequential execution (`effective_batch = 1`) whenever batching is disabled or semantics require token-by-token evaluation:

| Fallback Code | String | Condition |
|---|---|---|
| `ARCH-BATCH-FB-NONE` (`0`) | `none` | Batched execution active (`effective_batch = min(B_cfg, new_prompt) >= 2`). |
| `ARCH-BATCH-FB-SEQUENTIAL` (`1`) | `batch-size-1` | Configured batch size is `1` (`/batch 1` or `/batch seq`). |
| `ARCH-BATCH-FB-SINGLE-TOKEN` (`2`) | `single-token` | Newly processed prompt token count is `1`. |
| `ARCH-BATCH-FB-ZERO-TOKENS` (`3`) | `zero-new-tokens` | `0` new prompt tokens (`100%` exact-prefix cache reuse or `fb-continue`). |
| `ARCH-BATCH-FB-UNSUPPORTED` (`4`) | `arch-sequential` | Selected architecture uses sequential prefill (`SmolLM2-135M`). |
| `ARCH-BATCH-FB-HOOK-ACTIVE` (`5`) | `hook-active` | Any Qwen hook (`q35-attn-gate-hook`, `q35-ffn-act-hook`, `q35r-conv-hook`, `q35m-layer-hook`) is non-default. |
| `ARCH-BATCH-FB-CUSTOM-OP` (`6`) | `custom-op` | Any `op-matvec-*`, `op-matmul-*`, or pool kernel XT does not form a verified consistent pair. |
