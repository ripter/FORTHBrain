# Worker-pool flake and broad regression

## Disposition

**A pre-existing invalid test fixture is confirmed; the exact cause of the archived mismatch is not proven.** The failure signature was already recorded in R002's older broad run (`regression-results.json`, discussed in R002.R `regression-assessment.md` §2). That corroborates that this class of failure predates 009I.5A, independently of the absence of a diff in the test file.

[`tests/pool-exception-safety-009i4r3.fs:96–102`](../../tests/pool-exception-safety-009i4r3.fs#L96) allocates `65 * 34 = 2,210` bytes for weights but initializes `65 * 4 * 34 = 8,840` bytes. The 128-column Q8_0 call also consumes four 34-byte blocks per row. The test writes/reads 6,630 bytes past its weight allocation. Overlap or heap layout changes can contaminate either output without any worker concurrency. The exact assertion that failed (`post-failure retry byte-exact`, line 131) runs with a **one-worker pool on the controller**, and calls `pool-gemv-q8_0`, not the changed `pool-gemm-*` dispatcher. The GEMM nested rejection check is later in the probe. 009I.5A can still affect process layout, so the historical failure cannot be attributed or dismissed solely from an unchanged source file.

Bounded replay: two unmodified fresh processes at `b7306a1` and two at `cb98303` passed. A temporary one-line allocation correction ran once at each tip and also passed (no tracked files changed). The separately scoped existing worker-throw test and the new focused GEMM worker/error/retry probe passed. These observations do not establish how the failed run's bytes changed. The fixture defect and exact historical failure are retained; there was no native runtime debugging campaign. The flake does not independently block Step 2 given the existing clean broad run, the invalid fixture, and the separate passing pool evidence. Repair the fixture and rerun its focused test when validating the architecture corrections.

## Archived broad regression

| Run | Observed archive result |
|---|---:|
| Pre-change baseline | 273/273, 0 failures/errors/skips, 1729.544 s |
| First post-change | 275/276, one failure, 0 errors/skips, 1699.207 s |
| Subsequent post-change | 276/276, 0 failures/errors/skips, 1683.821 s |

The logs in [`009i5a/evidence/logs`](../009i5a/evidence/logs/) support the counts, elapsed times, and failure location. The 009I.5A report identifies `TERM=xterm-256color python3 -m unittest discover -s tests`, Apple M3 Max 12P+4E with 128 GiB, and arm64 Gforth 1.0.2. The terse final log does not capture a complete environment, exact executable hashes or reference build provenance. The named local reference runners and libraries were present in this review; no broad run was repeated. Focused exit codes and raw observations are under [evidence](evidence/).
