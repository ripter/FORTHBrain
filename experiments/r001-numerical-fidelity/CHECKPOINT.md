# Checkpoint — Experiment R001: Numerical Fidelity, Precision and Reference Compatibility

- **Completed milestones:** R001.1 (Oracle), R001.2 (DeltaNet & Stage D 48/48 bit-exact), R001.3 (Quantization sensitivity), R001.4 (F03 causally resolved), R001.5 (27B complete-model fidelity — pos 0 64-layer bit-exact, Frozen Gate E PASS), R001.6 (Behavioral significance)
- **Current milestone:** Final verification (broad unittest discovery, historical archive integrity, and final `REPORT.md`)
- **Latest validated commit:** R001.6 commit (pending commit right after this checkpoint update; R001.5 at `0e177d9db20956f5ff673634edfc2b826754c81a`)
- **Active hypothesis:** All six hypotheses (H1–H6) evaluated and disposed with reproducible evidence.
- **Tests already performed:**
  - R001.1 (`194d281`), R001.2 (`d7100f6`), R001.3 (`fecbb17`), R001.4 (`c7d935f`), R001.5 (`0e177d9`).
  - R001.6: 5-prompt 0.8B + 3-prompt 27B behavioral evaluation (`r001_6_results.json`).
- **Rejected approaches:**
  - C `libm` `expf` wrapper in `src/` (rejected for portability & mathematical integrity).
  - Exact-stored-scale and MSE-scale Q8_0 activation quantizers (refuted in R001.3).
- **Known blockers:** None.
- **Exact commands needed to resume:**
  ```sh
  cd /Users/<user>/dev/FORTHBrain-r001
  python3 -m unittest discover -s tests -p 'test_*.py' -v
  ```
- **Recommended next action:** Commit R001.6, run broad unittest discovery (`214` tests expected: `210` baseline + `4` new R001 tests) and historical 788-file archive integrity verification, write final `REPORT.md`, and make final archive commit.
