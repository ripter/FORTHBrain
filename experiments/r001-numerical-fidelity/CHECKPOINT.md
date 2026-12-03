# Checkpoint — Experiment R001: Numerical Fidelity, Precision and Reference Compatibility

- **Completed milestones:** R001.1 (Independent mathematical ground truth), R001.2 (DeltaNet execution contracts & Stage-D resolution)
- **Current milestone:** R001.3 — Quantization sensitivity
- **Latest validated commit:** R001.2 commit (pending commit right after this checkpoint update; R001.1 at `194d281095dbca8494f5d0fcc082886f7a361b91`)
- **Active hypothesis:** H3 & quantization-sensitivity propagation mechanisms across Q8_0 boundaries, scale midpoints, integer lane thresholds, RMSNorm amplification, and depth.
- **Tests already performed:**
  - R001.1: 9-suite independent exact Fraction / 60-digit Decimal oracle (`r001_1_results.json`).
  - R001.2: Complete Stage-C & Stage-D 27B re-evaluation (`r001_2_results.json`): **48/48 bit-identical (`0.000e+00`)** token-layer outputs across Layers `0, 3, 30, 31, 62, 63`; `24/24` conv_silu exact; recurrent state `<= 5.96e-8`; state/hook check `R001_2_STATE_FAILS=0`; focused regressions 22/22 passed (`test_r001_2_deltanet_contracts.py`, `test_qwen_recurrent_009f.py`, `test_qwen_ssm_009h1.py`).
- **Rejected approaches:**
  - Replacing `op-ssm-delta` alone (keeping binary64 `ssm-conv`, `ssm-l2`, `ssm-sigmoid`, and non-exact `rms-norm-f32-ggml`): insufficient to resolve Stage D because upstream 1-ULP differences also cross the Layer 30 t4 and Layer 62 t7 binary16 midpoints.
- **Known blockers:** None.
- **Exact commands needed to resume:**
  ```sh
  cd /Users/<user>/dev/FORTHBrain-r001
  python3 -m unittest -v tests/test_r001_2_deltanet_contracts.py
  ```
- **Recommended next action:** Commit R001.2, then conduct Milestone R001.3 (controlled quantization-sensitivity experiments on actual 0.8B/27B activations and synthetic blocks, including scale-only vs lane-only flips, midpoint proximity, normalization amplification, and exact-stored-scale Q8_0 quantizer evaluation).
