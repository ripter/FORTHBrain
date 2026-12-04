# Integration Recommendations — Experiment R001

## Recommended Numerical Configurations to Expose to Users

FORTHBrain should explicitly expose **three named, selectable numerical profiles** via its deferred operation boundaries (with all state-invalidation signatures preserved):

1. **`precision-preserving` (DEFAULT — keep as engine default)**
   - Operations: `rms-norm-f32`, `bf16-act-preserve`, `gemv-q8_0-q8_0-scalar` (or native `fused2` when native backend is active), `gemv-f16-f32`, `ssm-delta-f32` (or byte-identical `ssm-delta-f32-native`), `ssm-conv-f32` (or byte-identical `ssm-conv-f32-forth-neon`), `ssm-l2-f32`, `ssm-sigmoid-f32`, `ssm-gate-f32`, `silu-mul-f32`, `sigmoid-mul-f32`.
   - **Justification (R001.1):** Strictly closest to independent 60-digit / exact rational mathematical ground truth on every single operation family (`1.96x–43,300x` lower RMSE than pinned GGML). With native Apple ARM64 kernels, executes 27B at **`2.75 s/token`** (16.5x faster than portable reference-compatible).

2. **`reference-compatible` (`q35m-use-reference-compatible`, OPT-IN)**
   - Operations: `bf16-act-reference`, `rms-norm-f32-ggml-exact`, `gemv-q8_0-q8_0-ggml`, `gemv-f16-f32-ggml`, `ssm-delta-f32-ggml`, `ssm-conv-f32-ggml`, `ssm-l2-f32-ggml`, `ssm-sigmoid-f32-ggml`, `ssm-gate-f32-ggml`, `silu-mul-f32-ggml`, `sigmoid-mul-f32-ggml` (optionally paired with byte-identical native `gemv-bf16-f32-forth-fused2` and `quantize-f32>q8_0-forth-neon`).
   - **Justification (R001.2, R001.4, R001.5):** Achieves **48/48 bit-identical** 27B Stage-C/D layer outputs, **24-layer bit-identical** 0.8B pos-0 logits, and **64-layer bit-identical** 27B pos-0 hidden + 248,320 logits (**Frozen Gate E PASS with `0.000` error**). Ideal for independent cross-engine auditing, debugging, and regression validation against pinned `llama.cpp`.

3. **`fast-hybrid` (OPT-IN performance + BF16-ref profile, matching 009I.2B.4)**
   - Operations: Apple ARM64 native backend + `bf16-act-reference` + `rms-norm-f32-ggml-exact`.
   - **Justification (R001.5):** Retains full **`2.75 s/token`** 27B throughput while eliminating the BF16 activation-truncation discrepancy (`4.1e-3 -> 3.7e-3` TV vs `llama.cpp`).

## Changes Recommended for Integration into `main`
1. **Integrate (`src/nn-ops.fs`, `src/f16.fs`, `src/qwen35-block.fs`, `src/qwen35-recurrent.fs`, `src/qwen35-model.fs`):**
   - Portable selectable reference-compatible primitives (`rms-norm-f32-ggml-exact`, `ggml-v-expf`, `silu-f32-ggml`, `silu-mul-f32-ggml`, `sigmoid-mul-f32`, `sigmoid-mul-f32-ggml`, `dot-f16-f32-ggml`, `gemv-f16-f32-ggml`, `dot-f32-ggml-neon16`, `ssm-delta-f32-ggml`, `ssm-conv-f32-ggml`, `ssm-l2-f32-ggml`, `ssm-sigmoid-f32-ggml`, `ssm-gate-f32-ggml`).
   - Dispatching `q35-block` FFN, `q35r-block` FFN, `q35r-gate-out`, and `q35-sigmoid-mul` through `op-silu-mul` and `op-sigmoid-mul` (closing the 009HR.2 deferred SiLU hook gap with zero change to default bit outputs!).
   - Extended state-validity signatures (`q35-sig` 10 cells, `q35r-sig` 15 cells, `q35m-sig` 22 cells) and `q35m-use-reference-compatible` selector.
   - New focused tests (`tests/r001-2-state-validity.fs`, `tests/test_r001_2_deltanet_contracts.py`).
2. **Do NOT integrate:**
   - Do **not** replace `rms-norm-f32-ggml` in place (keep it preserved for 009H.1/009I.2A.2 historical tests; expose `rms-norm-f32-ggml-exact` alongside it).
   - Do **not** add a C `libm` `expf` shim to `src/` (platform-specific C library inaccuracy; violates portability and mathematical integrity).
   - Do **not** add `exact_stored_scale` or `mse_optimal_scale` Q8_0 activation quantizers (refuted in R001.3: worse perturbation stability or unjustified compute cost).
   - Do **not** remove the public Qwen3.8-27B experimental guard (requires separate engineering authorization and broader multi-token/long-context verification).
