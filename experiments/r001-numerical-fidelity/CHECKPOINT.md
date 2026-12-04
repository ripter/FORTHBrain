# Checkpoint — Experiment R001: Numerical Fidelity, Precision and Reference Compatibility

- **Completed milestones:** R001.1 (Oracle), R001.2 (DeltaNet & Stage D 48/48 bit-exact), R001.3 (Quantization sensitivity), R001.4 (F03 causally resolved), R001.5 (27B complete-model fidelity — pos 0 64-layer bit-exact, Frozen Gate E PASS), R001.6 (Behavioral significance), Final Verification & Archive
- **Current milestone:** Complete
- **Latest validated commit:** Final archive commit on `research/numerical-fidelity-r001` (follows `c6265ef`, `0e177d9`, `c7d935f`, `fecbb17`, `d7100f6`, `194d281`; starting commit `b5e57b5c5318a06d4f6043dc75f5ee3031042860`)
- **Active hypothesis:** None — all hypotheses H1–H6 evaluated and closed with reproducible evidence.
- **Tests already performed:**
  - R001.1–R001.6 complete suites and artifacts committed.
  - Historical archive integrity verified: **788/788** pre-existing files under `experiments/` match starting commit `b5e57b5` byte-for-byte (`archive-integrity.json`, digest `0199ef99e2d6ffc66620bb6354725c0acd94e3fb2fee12aec480ac04cb1944b0`).
  - Public 27B guard verified active (`GUARD_EXC=-2081 SELECTED=none`).
  - Broad unittest discovery: **217 tests in `1,435.775 s` — `OK (skipped=1)`**, plus focused `test_qwen_full_attention_009e.py` (`12/12 OK` verifying the 1 skipped test after building `libggml_q8_gemv_driver.dylib`) -> **217/217 verified passing, 0 failures, 0 errors**.
- **Rejected approaches:**
  - Replacing `op-ssm-delta` alone for Stage D (insufficient without upstream GGML-matched recurrent ops).
  - `exact_stored_scale` and `mse_optimal_scale` Q8_0 activation quantizers (refuted in R001.3).
  - Adding a C `libm` `expf` wrapper to `src/` (rejected for portability & mathematical integrity).
- **Known blockers:** None.
- **Exact commands needed to resume / review:**
  ```sh
  cd /Users/<user>/dev/FORTHBrain-r001
  git log --oneline b5e57b5..HEAD
  python3 -m unittest -v tests/test_r001_2_deltanet_contracts.py
  ```
- **Recommended next action:** Project owner review of `experiments/r001-numerical-fidelity/REPORT.md` and `integration-recommendations.md` before any authorized merge into `main` or initiation of Experiment R002.
