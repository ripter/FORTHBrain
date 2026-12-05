# Remaining Limitations — Post-009I.4D

1. **Non-Projection Portable Forth Loops During Prefill (`op-silu-mul`, `op-rmsnorm`, `vec-add-f32`):**
   - At batch size `8` on `Qwen3.8-27B`, batched `Q8_0` (`4.6x`) and `BF16` (`1.9x`) matrix projections drop per-token trunk projection time from `~231 ms/token` down to `~47 ms/token`, bringing end-to-end prefill to `~71 ms/token` (`14.05 tok/s`).
   - Of that remaining `~71 ms/token`, approximately **`~20 ms/token` (`~28%`)** now resides in single-threaded portable Forth elementwise and normalization loops (`silu-mul-f32` `~11.5 ms/tok`, `rms-norm-f32` `~6.3 ms/tok`, `vec-add-f32` `~2.1 ms/tok`). On `Qwen3.5-0.8B`, where projections are tiny (`667 MB` trunk), portable Forth elementwise/normalization accounts for `>55%` of batched prefill time (`~5.4 ms/tok` total, `185 tok/s` vs `621 tok/s` in C++ `llama.cpp`). Native ARM64 NEON elementwise/RMSNorm kernels were intentionally excluded from this bounded projection-batching experiment.
2. **`BF16` Binary64 Widening Compute Bound at Large Batch Sizes:**
   - FORTHBrain's `BF16` precision contract widens both weights and activations to exact IEEE binary64 (`float64x2_t` `v.2d`) to preserve `0`-ULP parity with the portable binary64 contract even at `K = 5120`. On Apple M3 Max P-cores, FP64 SIMD throughput is lower than FP32/INT8 `SDOT`, so `BF16` GEMM saturates around `~239 GB/s` (`1.93x` speedup at `B = 4..8`) compared to `582 GB/s` (`4.63x` speedup at `B = 8`) for `Q8_0` `SDOT`. Because `BF16` represents only `8.7%` of `27B` trunk weights (`2.35 GB` vs `24.62 GB` `Q8_0`), overall `27B` prefill still scales `3.52x` (`14.05 tok/s`, `1.73x` faster than `llama.cpp`).
3. **Conventional Transformer (`SmolLM2` `Q4_0`) Prefill Remains Sequential:**
   - As scoped in Section 11, batched `Q4_0` / `Q4_1` projections and Llama-block chunking were not added in this experiment; `SmolLM2-135M` already runs sequential prefill at `300–328 tok/s` on 1 core and cleanly reports `arch-sequential` when `batch_size > 1`.
4. **Sequential Fallback When Hooks or Custom Single-Token Operations Are Active:**
   - Installing any Qwen activation hook (`q35-attn-gate-hook`, `q35-ffn-act-hook`, `q35r-conv-hook`, `q35m-layer-hook`) or overriding a single-token `op-matvec-*` `Defer` word without a paired batched kernel intentionally falls back to token-major sequential execution (`hook-active` / `custom-op`) to preserve exact hook invocation order and custom operation semantics.
5. **Template History Rewriting Without Turn Checkpoints (`qwen35-0.8b` and `thinking=on`):**
   - Unchanged from Experiment 009I.4C: serializers that strip `<think>...</think>` blocks from earlier assistant turns trigger `prefix-mismatch` full replay, though full replay itself is now accelerated `1.6x–3.5x` by batched prefill.
6. **Long-Context Single-Threaded Cached Attention (`L >= 2048`):**
   - Unchanged from Experiment 009I.4A: `causal-gqa-attn-cached-neon-stages` remains single-threaded with portable `softmax-f32`, which becomes noticeable at context lengths `>= 2048` tokens.
7. **Unchanged Historical Qualifications (`R001` / `F03`):**
   - Per assignment scope, historical `R001` numerical notes and `0.8B` pure-Forth `F03` (`16/19`) were not reopened.
