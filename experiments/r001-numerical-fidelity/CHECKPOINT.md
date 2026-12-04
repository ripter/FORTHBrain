# Checkpoint — Experiment R001: Numerical Fidelity, Precision and Reference Compatibility

- **Completed milestones:** R001.1 (Oracle), R001.2 (DeltaNet & Stage D 48/48 bit-exact), R001.3 (Quantization sensitivity), R001.4 (F03 causally resolved & bounded)
- **Current milestone:** R001.5 — Complete-model numerical fidelity (Qwen3.8-27B)
- **Latest validated commit:** R001.4 commit (pending commit right after this checkpoint update; R001.3 at `fecbb17d82ef654bd026af354d520c40692cafeb`)
- **Active hypothesis:** H5 (On actual Qwen3.8-27B single-token `760` pos 0, portable `q35m-use-reference-compatible` — which achieved bit-exactness across all 24 layers on 0.8B pos 0 AND 48/48 bit-exactness on 27B Layers 0, 3, 30, 31, 62, 63 — may achieve near-bit-exactness or even bit-identity across the entire 64-layer 27B trunk and satisfy frozen Gate E + 009I.2B.3A probability budgets!).
- **Tests already performed:**
  - R001.1: 9-suite exact oracle (`194d281`).
  - R001.2: 48/48 bit-exact 27B Stage-C/D + 22/22 focused tests (`d7100f6`).
  - R001.3: 5-part quantization-sensitivity analysis (`fecbb17`).
  - R001.4: F03 19-position evaluation across 5 configurations (`r001_4_results.json`): pos 0 bit-exact in pure portable Forth; pos 0..9 (10/19) bit-exact and 19/19 PASS ALL F03 criteria in controlled `libm expf` diagnostic.
- **Rejected approaches:**
  - Adding a C `libm` `expf` wrapper to `src/` (rejected: platform-specific C library inaccuracy; violates portability and mathematical integrity).
- **Known blockers:** None.
- **Exact commands needed to resume:**
  ```sh
  cd /Users/<user>/dev/FORTHBrain-r001
  python3 experiments/r001-numerical-fidelity/r001_4_f03/evaluate_f03.py
  ```
- **Recommended next action:** Commit R001.4, then run Milestone R001.5 on actual Qwen3.8-27B single-token (`760`, pos 0) and bounded 3-token (`[760, 3841, 13477]`) workloads comparing precision-preserving, fast native, and full portable reference-compatible configurations against pinned `llama.cpp` captures!
