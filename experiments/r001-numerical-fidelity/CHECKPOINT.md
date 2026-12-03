# Checkpoint — Experiment R001: Numerical Fidelity, Precision and Reference Compatibility

- **Completed milestones:** R001.1 (Independent mathematical ground truth)
- **Current milestone:** R001.2 — DeltaNet execution contracts
- **Latest validated commit:** R001.1 commit (pending git commit right after this checkpoint update)
- **Active hypothesis:** H2 (Remaining Stage-D Layer 30 token 4 and Layer 62 token 7 discrepancies are causally driven by binary64 vs GGML FP32 DeltaNet / RMSNorm / NEON SiLU contracts, and implementing a selectable portable Forth GGML-compatible DeltaNet contract will resolve or strictly isolate Stage D).
- **Tests already performed:**
  - Verified starting HEAD `b5e57b5c5318a06d4f6043dc75f5ee3031042860` and preserved untracked drafts in main tree.
  - Built all FORTHBrain native libraries and pinned llama.cpp `fe14cad5` reference libraries/tools in isolated worktree `build/`.
  - Independently verified SHA-256 digests of 0.8B and 27B models and 788-file archive manifest.
  - Executed complete R001.1 independent mathematical oracle across 8 operation families + 2 composed Regime-D pipelines (`r001_1_results.json`), proving H1 (FORTHBrain precision-preserving kernels beat pinned GGML on every operation family vs exact rational/60-digit Decimal ground truth).
- **Rejected approaches:** None.
- **Known blockers:** None.
- **Exact commands needed to resume:**
  ```sh
  cd /Users/<user>/dev/FORTHBrain-r001
  python3 experiments/r001-numerical-fidelity/r001_1_oracle/math_oracle.py
  ```
- **Recommended next action:** Commit R001.1, then run controlled Stage-D causal decomposition on Layer 30 token 4 and Layer 62 token 7 and implement selectable portable Forth `ssm-delta-f32-ggml` (R001.2).
