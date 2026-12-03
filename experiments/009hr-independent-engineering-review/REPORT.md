# Experiment 009H.R — Independent engineering review

**Baseline:** `c3d4cf12729c93259b322ecbc642a56e523a28db` (Experiment 009H.1 archive complete)  
**Disposition:** Archive as an actionable, partial review. Prioritize Qwen35 continuation and rebuild recovery before relying on either operation to recover a live conversation. Scope native numerical and performance claims to the configurations and inputs actually exercised.

## Main results

- **Two public state operations leave callers without a safe retry.** A projection failure during continuation leaves an already-appended token pending and the cache marked valid; retry appends the token again. A rebuild interrupted by an intervention hook propagates the exception but clears the committed context from the live engine. Both were observed on the 0.8B fixture. [F01–F02](findings.md#p1--public-state-recovery-and-parity-claims)
- **Native DeltaNet has a shape-dependent correctness failure.** The finite synthetic update produced wrong state entries at widths 1, 3, 5 and 7, while widths 4, 8 and 128 matched the analytic result. The sampled model-shaped recurrent and convolution states also matched portable execution byte for byte. The evidence supports fixing or guarding the unaligned-width path before exposing it more broadly. [F04](findings.md#p2--backend-boundaries-and-state-invariants)
- **Top-1 agreement masks a known numerical gap.** All four saved 19-position configurations matched the reference top-1 at every position, but all breached the absolute-error and cosine checks used in the capture analysis. At the captured first attention normalization, a CPU-source rounding reconstruction matched every lane; the two alternate rounding variants changed a downstream Q8 scale on one identified block. The saved evidence does not attribute all logit drift to that difference. [F03](findings.md#p1--public-state-recovery-and-parity-claims)
- **The archived timings show a substantial scoped improvement.** At one worker, the median logged forward/decode time fell from 114.18 to 54.23 ms with both native recurrent kernels (2.11×); DeltaNet alone reached 56.51 ms. At four workers it fell from 82.32 to 22.46 ms (3.66×); the baseline has three records and the candidate has five. The four-thread external sequential-prefill reference recorded 12.74 ms per forward/decode step and 110.29 ms prefill, versus 22.46 ms and 209.12 ms for the four-worker candidate. These are comparisons of archived measurements with the stated boundaries. [Performance evidence and limitations](claim-verification-matrix.md#performance)
- **The focused test run had one archived failure, and the separate byte check found no archive changes.** The saved focused run passed 53 of 54 tests. The remaining test listed 32 later 009H.1 archive paths as modifications; the saved byte check found zero mismatches among 588 baseline experiment files and 30 stored 009H.1 hashes. A separate saved backend/architecture run passed all 11 tests. [Integrity evidence](claim-verification-matrix.md#test-and-archive-evidence)

## Review archive

- [Prioritized findings](findings.md) — severity, confidence, remediation priority and acceptance conditions.
- [Claim verification matrix](claim-verification-matrix.md) — what the saved numerical, target, timing, and test evidence supports.
- [Evidence index and incomplete investigations](evidence-index.md) — provenance, replay dependencies and explicit limits of the review.

This closeout used the existing Experiment 009H.R logs, metadata and probe definitions. It collected no new source findings, benchmark measurements or regression test results. The archive contains review documents, saved text/JSON evidence and the probes used to produce it.
