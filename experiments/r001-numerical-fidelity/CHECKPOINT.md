# Checkpoint — Experiment R001: Numerical Fidelity, Precision and Reference Compatibility

- **Completed milestones:** R001.1 (Oracle), R001.2 (DeltaNet & Stage D resolved 48/48 bit-exact), R001.3 (Quantization sensitivity)
- **Current milestone:** R001.4 — Resolve or bound F03 (0.8B 19-position discrepancy)
- **Latest validated commit:** R001.3 commit (pending commit right after this checkpoint update; R001.2 at `d7100f658b4af02abb1116873987c7ed2bc9c749`)
- **Active hypothesis:** H4 (Testing our newly implemented portable `q35m-use-reference-compatible` contract and controlled subsets on the exact 0.8B 19-position F03 workload will either satisfy all unchanged F03 criteria or pinpoint the exact remaining non-Q8/non-DeltaNet source such as F16 GEMV/attention/RoPE).
- **Tests already performed:**
  - R001.1: 9-suite exact oracle (`194d281`).
  - R001.2: 48/48 bit-exact 27B Stage-C/D + 22/22 focused tests (`d7100f6`).
  - R001.3: 5-part controlled quantization-sensitivity analysis (`r001_3_results.json`).
- **Rejected approaches:**
  - Replacing `op-ssm-delta` alone for Stage D (insufficient without upstream GGML-matched recurrent ops).
  - `exact_stored_scale` Q8_0 quantizer (H3 refuted: worsens perturbation stability up to `7.4x`).
  - `mse_optimal_scale` Q8_0 quantizer (`1%–3%` Regime-A gain at ~30x cost, breaks GGML compatibility).
- **Known blockers:** None.
- **Exact commands needed to resume:**
  ```sh
  cd /Users/<user>/dev/FORTHBrain-r001
  git status
  ```
- **Recommended next action:** Commit R001.3, then evaluate F03 on the exact 0.8B 19-position workload across bounded numerical configurations (R001.4).
