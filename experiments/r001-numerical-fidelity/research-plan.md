# Research Plan — Experiment R001: Numerical Fidelity, Precision and Reference Compatibility

## Scope and Philosophy

FORTHBrain is a programmable neural computer, not a llama.cpp clone. This experiment separates six distinct properties:
1. **Mathematical correctness** (exact rational / arbitrary-precision ground truth).
2. **Floating-point implementation accuracy** (error of an implementation relative to exact ground truth on identical inputs).
3. **Reference execution compatibility** (agreement with pinned CPU llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`).
4. **Numerical stability** (sensitivity to ULP-level perturbations across norms, quantization boundaries, nonlinearities, and depth).
5. **Language-model behavioral quality** (token distributions, margins, greedy generation, and objective task accuracy).
6. **Execution performance** (measured latency cost of selectable numerical contracts).

All existing FORTHBrain numerical implementations remain preserved as defaults or selectable alternatives. No historical archives are modified. No public 27B guard is removed.

## Independent References

- **Exact mathematical oracle:** Python `fractions.Fraction` (exact rational arithmetic for IEEE binary16/bfloat16/binary32 linear algebra) and `decimal.Decimal` at 60 significant decimal digits (~200 bits) for transcendentals (`sqrt`, `exp`, `ln`, `sigmoid`, `silu`, `softplus`). Independent of NumPy, FORTHBrain, and GGML.
- **Pinned execution reference:** CPU-only `llama.cpp` revision `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`, built in isolated worktree `build/pinned-llama-build` with `-DGGML_NATIVE=ON -DGGML_METAL=OFF -DGGML_BLAS=OFF`, 1 thread, `n_batch=n_ubatch=1`, F32 K/V, flash attention disabled.

## Milestones

### R001.1 — Independent Mathematical Ground Truth
- Implement standalone exact oracle (`r001_1_oracle/math_oracle.py`), pinned GGML C harness (`r001_1_oracle/ggml_ops_harness.c`), and Forth harness (`r001_1_oracle/forth_ops_harness.fs`).
- Cover: RMSNorm, Q8_0 activation quantization, Q8_0 GEMV, BF16 GEMV, DeltaNet recurrent update, gated recurrent normalization, SwiGLU, and floating-point reductions.
- Explicitly separate Regimes A (ideal math on original FP32 inputs), B (ideal math on quantized inputs), C (each implementation on identical inputs), and D (composed multi-op pipelines).
- Test on both controlled synthetic vectors (including cancellation, extreme dynamic range, midpoint ties, subnormals) and actual captured 0.8B / 27B activations and weights.

### R001.2 — DeltaNet Execution Contracts & Stage-D Discrepancies
- Independently verify the 009I.2A.2 Layer 30 token 4 and Layer 62 token 7 discrepancies on actual 27B captures.
- Trace exact pinned GGML execution contracts for `ggml_compute_forward_gated_delta_net_one_chunk`, `ggml_compute_forward_rms_norm_f32`, `build_gdn_l2_norm`, `ggml_compute_forward_ssm_conv_f32`, and `ggml_v_silu`.
- Implement selectable portable Forth reference-compatible DeltaNet (`ssm-delta-f32-ggml`) via `op-ssm-delta` (and any causally required portable reference-compatible primitive), preserving binary64 defaults, state validity, hooks, and backend independence.
- Re-evaluate original Stage-D workloads (Layers 0, 30, 62 and full-attention 3, 31, 63) under unchanged bounds (`2e-3` abs, `1e-3` rel, `0.9999` cos).

### R001.3 — Quantization Sensitivity
- Perform controlled substitution experiments on real 0.8B / 27B activations and synthetic blocks to isolate:
  - `amax` perturbation and `fp16(amax/127)` midpoint crossings,
  - scale flips with 0 lane flips vs lane flips without scale flips,
  - quantization threshold proximity,
  - RMSNorm small-norm amplification,
  - nonlinear propagation (SiLU/SwiGLU),
  - multi-layer compounding.
- Evaluate whether a mathematically improved Q8_0 quantizer (e.g., quantizing `qs` using the stored `fp16(d)` rather than unrounded `d_f32`, or MSE-optimal scale) measurably improves Regime-A mathematical accuracy.

### R001.4 — Resolve or Bound F03 (0.8B 19-Position Discrepancy)
- Reproduce exact 0.8B 19-position workload and unchanged F03 criteria (Top-1 19/19, Top-5 19/19, `max_abs <= 0.5`, per-position `max_rel <= 0.03`, `cos >= 0.9995`).
- Trace layer-by-layer error emergence at positions 6, 8, 9, 10, 12, 16.
- Run bounded controlled interventions across RMSNorm, Q8 GEMV, DeltaNet, and other causally implicated primitives.

### R001.5 — Complete-Model Numerical Fidelity (27B)
- Evaluate selected configurations on Qwen3.8-27B single-token (`760`, pos 0) and bounded multi-token (`[760, 3841, 13477]`) workloads.
- Report full metrics: max_abs, MAE, RMSE, normalized L2, cosine, worst elementwise relative error, error percentiles, top-K rankings/margins, stable softmax TV and bidirectional KL, and state comparisons.
- Report frozen Stage-D, frozen Gate-E, and 009I.2B.3A probability-budget metrics separately without relaxing historical gates.

### R001.6 — Behavioral Significance
- Predeclare a held-out prompt and teacher-forced continuation suite (conversation, factual, arithmetic, programming, longer context) with exact prompt serialization, token IDs, and deterministic greedy decoding.
- Compare precision-preserving, reference-compatible, and any mathematically improved configurations on log-probabilities, distributions, greedy trajectories, and objective correctness.

## Acceptance Criteria & Integrity Rules
- Historical gates (Stage D `2e-3`, F03 `0.5 / 0.03 / 0.9995 / 19-19`, Gate E `0.04 / 0.05` elementwise relative) are never retrospectively widened.
- Every causal claim must be backed by a controlled substitution or independent reproduction.
- Raw-byte equality is always reported separately from numerical agreement.
- Historical archives (788 files, baseline digest `0199ef99e2d6ffc66620bb6354725c0acd94e3fb2fee12aec480ac04cb1944b0`) must remain byte-for-byte unchanged.
- Commit each completed and validated milestone before proceeding.
