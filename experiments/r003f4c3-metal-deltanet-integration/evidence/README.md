# R003.F.4C.3 Evidence Index

Raw evidence (authoritative) is preserved here; derived summaries are
recalcable from raw logs/rows by the scripts under `../tools/`.

- **Numerical qualification**
  - `rmsnorm-qualification.json` + `rmsnorm-cases/*.json` + `rmsnorm-logs/*.run.log`
  - `rmsnorm-qualification.log`, before/after `ftz-counterexample-*{log,bin}`
  - `exceptional-fidelity.log`
  - `delta-nan/` (11 fixtures, outputs, logs, `summary.json`)
  - `delta-campaign-new-kernel.{json,log}` (R003.F.4C.2 28-case rerun)
  - `recurrent-defects/` (F1 subnormal-residue and F2 signed-zero fixtures for durable regression)
  - `numerical-summary.json` (derived by `tools/summarize_evidence.py`)
- **Whole-model graph=3**
  - `numerical-graph3-{08b,27b}.log` (raw 14-case per-model runs)
  - `graph3-model-summary.json` (derived)
- **State / programmability / faults**
  - `state-units.log`
  - `graph3-interactions/{taps-custom,faults}-{08b,27b}.log`
  - `fault-injection/phase-*.log` + `summary.json`
  - `debug-taps/` supplemental block-0 token-0 CPU-value comparison
  - `programmability-summary.json` (derived)
- **CLI / server demo**
  - `cli-server/cli-27b-graph3.log`
  - `cli-server/server-27b-graph3.{log,err,json}`
  - `cli-server/summary.json` (derived)
- **Benchmarks / chart**
  - `bench-{08b,27b}-{cpu_r002,metal_g2,metal_g3}-{workload}-r{1..3}.log`
  - `cold-*.log`, `warm-*.log` (card185 first-call comparison)
  - `bench-{08b,27b}-raw.json` (runner metadata + host snapshots + fast-path checks)
  - `incremental-27b-graph3-reuse-{on,off}.log` + `incremental-27b-graph3.json`
  - `performance-summary.json` (independent recalculation from raw logs)
  - `performance-chart.svg` / `.png`
- **Verification / integrity**
  - `focused-regressions.{json,log}`
  - `verification-summary.json`
  - `archive-integrity.json`
  - `model-identity.json`
  - `final-main-build.log`, `final-main-smoke.log` (post-merge built `main` smoke)


All files under `experiments/r003f4c3-metal-deltanet-integration/` are new in
this assignment; every older experiment archive is verified byte-for-byte
unchanged against baseline commit `9447007` by
`tools/verify_archive_integrity.py`.
