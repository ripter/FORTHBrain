# 009HR.3 — Focused independent remediation verification

**Decision: B — Ready only after specific bounded prerequisites.** Begin the small compatibility and verification work described in [the readiness decision](target-27b-readiness.md). The current engine cannot execute the 27B text trunk correctly as configured: its public package rejects the target, its embedding path does not accept Q8_0 rows, and its layer count does not separate the 64-layer text trunk from the trailing MTP block. No complete 27B model was executed.

The original duplicate-token and lost-history failures are corrected on the tested recovery paths. Native DeltaNet's scalar tail and convolution's AArch64 call boundary are corrected. The recurrent component-reset case now invalidates the whole model; an unchanged hook's mutable policy remains an explicit caller responsibility. [Finding verification](finding-verification.md) lists all nine original findings and the additional 009HR.1 corrections, including where the regression reaches only the helper or normal path.

The corrected evidence supports native versus portable **SSM** byte equality on the sampled 0.8B layers and five-position workload. It does not establish llama.cpp parity. F03 remains unresolved: all four 19-position modes fail absolute and cosine bounds, both native modes fail the per-position relative bound at position 9, and top-5 disagreements remain. The first observed difference is layer-0 RMSNorm; the examined Q8_0 scale change alters dequantized values even with unchanged int8 lanes. Its contribution to the later logit errors is unmeasured. See [numerical evidence assessment](numerical-evidence-assessment.md).

## Provenance and checks

- Actual start: `c529ed9cfa6655ef909a2ab88922fc90edd29a11`, clean `main`, 53 commits ahead of local `origin/main`. Final: the local commit containing this report.
- Reviewed `c14e0469e19b8b86c3fc4c35f597ef056a38e5f5` (original review), `11258d95552268f85d1ef3f65fff713b8b015bbd` (implementation), `a352cfc12086337b237591f63db38dcdf71bb469` (implementation archive), `b7b1d50e35955ce2ed3824706f38e8eee4d44ce5` (test changes), and the 009HR.2 archive at the starting commit.
- Verification model: GPT-6.2 Sol (`openai/gpt-6.2-sol`). Runtime fixture: local Qwen3.5-0.8B-UD-Q8_K_XL on arm64 macOS with Gforth 1.0.2; numerical reference captures identify llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (CPU). The 27B assessment used the saved target inventory.
- Verification session: approximately 7 minutes on 2026-12-03 UTC.
- Nine focused tests passed (109.166 s): public transactions, exception propagation, analytic DeltaNet tail, convolution shape and generated-ABI checks, and the four 009HR.2 oracle/tooling checks. Additional diagnostics injected a second-allocation failure in each component, checked effective A/B/C/D/D4w bindings without a forward pass, and rescored saved logits and reconstructed the position-9 packing example without inference. Details: [diagnostics](diagnostics.txt).
- Historical byte checks: all 666 experiment files at the start match their Git blobs; combined SHA-256 `46683ed918e0e9fa0ff672a2dd5f77745e89c74cff0031807621dfa8e1cca5b9`. The 610- and 630-file subsets reproduce the 009HR.1 and 009HR.2 manifest digests, respectively; all 30 stored 009H.1 SHA-256 values match.

## Limits

This review covers the original findings, remediation diffs, and associated tests and archives. It did not rerun the 175-test suite or the full 009HR.2 capture suite, re-hash the complete target model, audit every recovery path or hook, investigate all later numerical differences, or profile performance. No implementation, existing tests, or historical archives were edited. [Next experiment](next-experiment.md) defines the first limited milestone and stop conditions.
