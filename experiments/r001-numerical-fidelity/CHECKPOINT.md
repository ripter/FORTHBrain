# Checkpoint — Experiment R001: Numerical Fidelity, Precision and Reference Compatibility

- **Completed milestones:** R001.1 (Oracle), R001.2 (DeltaNet & Stage D 48/48 bit-exact), R001.3 (Quantization sensitivity), R001.4 (F03 causally resolved), R001.5 (27B complete-model fidelity — **pos 0 bit-exact across 64 layers & 248,320 logits, Frozen Gate E PASS!**)
- **Current milestone:** R001.6 — Behavioral significance
- **Latest validated commit:** R001.5 commit (pending commit right after this checkpoint update; R001.4 at `c7d935fbfdf57d1b6d030ad68c24d08ccd2c405f`)
- **Active hypothesis:** H6 (Precision-preserving binary64 vs reference-compatible GGML modes will show near-identical teacher-forced log-probabilities and largely identical greedy completions on clear-margin prompts, diverging only at low-margin decision points without implying superior general intelligence from a small prompt set).
- **Tests already performed:**
  - R001.1 (`194d281`), R001.2 (`d7100f6`), R001.3 (`fecbb17`), R001.4 (`c7d935f`).
  - R001.5: Complete 64-layer Qwen3.8-27B single-token (`760`) & 3-token (`[760, 3841, 13477]`) evaluation across `A`, `B`, `C` (`r001_5_results.json`); public guard verified (`GUARD_EXC=-2081`).
- **Rejected approaches:**
  - C `libm` `expf` wrapper in `src/` (rejected for portability & math integrity).
  - Exact-scale Q8_0 quantizer (H3 refuted).
- **Known blockers:** None.
- **Exact commands needed to resume:**
  ```sh
  cd /Users/<user>/dev/FORTHBrain-r001
  python3 experiments/r001-numerical-fidelity/r001_5_27b_fidelity/evaluate_27b.py
  ```
- **Recommended next action:** Commit R001.5, then execute Milestone R001.6 (predeclared held-out prompt & teacher-forced behavioral evaluation across conversation, factual, arithmetic, programming, and longer continuation on 0.8B + bounded 27B check), followed by final regression suite, archive integrity check, and complete `REPORT.md`.
