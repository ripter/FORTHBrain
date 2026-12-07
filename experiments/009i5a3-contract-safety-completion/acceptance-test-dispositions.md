# Pinned R002.C acceptance, all 33 IDs

Specification: R002 `0fc033800f7dcf74cbbf6a8e943dd3211779e384`,
`experiments/r002c-hardware-research-corrections/production-integration-acceptance-tests.md`.
E1–E5 and F7 belong to Steps 2–5.

**Result: 27 passed, 0 applicable failures, 6 deferred.**

| ID | Disposition | Evidence |
|---|---|---|
| A1 | Pass | Public generation, both models and both prompts: batch 8, no fallback, actual compatibility true, workers 8 and 10 respectively. |
| A2 | Pass | All eight incumbent prefill/decode vectors match start and historical archive; bounded 27B forced control separately commits a real decode token and matches before/after. |
| A3 | Pass | Live native pool sentinels execute for all three families; M=67 runs three raw slices; M=64 runs inline. |
| A4 | Pass | Separate raw and inline sentinel words, actual `ldy=67`, per-token/row output pattern and guards, and native retry exactness. |
| B1 | Pass | Original custom BF16 control plus Q8 custom GEMV with 744 actual calls at batch 1; complete logits equal forced sequential. |
| B2 | Pass | Every family × all three unset fields; B=1/custom-op with exact failure diagnostic. |
| B3 | Pass | Experimental record refused even with a numerical profile selected; profile selector still refuses the experimental tier. |
| B4 | Pass | Incumbent-looking diagnostic name does not admit qualified rowloop without the explicit profile. |
| B5 | Pass | Actual rowloop GEMV/raw/inline pairing refuses without the profile, executes B=8 with 186 raw calls under it, matches its full same-profile sequential logits and differs from FUSED2. |
| C1 | Pass | Odd whole M, odd GEMM worker counts and odd B=1 worker counts refused before execution; even controls passed with no stack delta. |
| C2 | Pass | Actual W versus Y, aligned/unaligned worker starts and intact canaries on both GEMV and GEMM. |
| C3 | Pass | Q8_0 K=224 and 288 refused with no work for minimum 256 / 8-block granularity; K=256 allowed in both direct GEMV and GEMM controls. |
| C4 | Pass | Calibrated batch cap throws in direct native and pooled GEMM above the cap; allowed at cap. |
| C5 | Pass | Named qualified ALT-ROWLOOP raw/inline cannot batch with FUSED2 GEMV. Opaque wrappers and hidden GEMV substitutions also refuse. Exact registered forwarders keep batch 8 with equal full logits. |
| D1 | Pass | Active layer hook forced B=1/hook-active; prefill and real decode vectors matched before/after. |
| D2 | Pass | Raw-only qualified, unqualified and independently changed tier configurations; pending rejection, zero prefix reuse, fresh-process byte comparison. Inline, declared `TIER-ALT-BINARY64` and profile-value changes invalidate; compatible prefixes reuse. |
| D3 | Pass | Unsafe gate record refused. Large pooled GEMM and GEMV rejected without entering either kernel. |
| D4 | Pass | Worker-variant gate record refused. Live two-worker GEMM and B=1 GEMV rejected with no work. |
| D5 | Pass | Portable-only, one worker, effective batch 8 and no fallback; full logits before/after and against the serial portable control. |
| D6 | Pass | Independent portable and Apple package load, code identities preserved, native single/pooled selection and portable restoration eligible. Durable model-free assertions plus public engine control. |
| E1 | Deferred | Requires production BF16/FP16 `f2_pw_ldnp` drop-in validation. |
| E2 | Deferred | Requires every shipped candidate's real effective-batch evidence. |
| E3 | Deferred | Requires Q8_0 candidate decode attribution. |
| E4 | Deferred | Requires per-binding isolation of shipped combinations. |
| E5 | Deferred | Requires per-layer, multi-prompt full numerical evidence for candidates. |
| F1 | Pass | Pinned canary normal PASS/0 and both fault injections FAIL/1 in isolated snapshot. |
| F2 | Pass | Pinned runner accepted 4/4 actual statuses and refused both injected status/exit discrepancies. |
| F3 | Pass | 9/9 isolated pinned comparisons emitted both actual binding names. |
| F4 | Pass | 9/9 emitted effective workers and batch, pool-active and pool worker count independently. |
| F5 | Pass | 9/9 verified initialized buffers, `blocks_bad=0`, before timing. |
| F6 | Pass | Final isolated discovery: 280 discovered, 280 executed, 280 passed, zero failures, errors, or skips. |
| F7 | Deferred | Requires regression coverage per shipped candidate configuration. |
| F8 | Pass | Raw-byte integrity for the complete starting tracked archives, both recovery drafts, and unchanged R002 checkout. |

See [production observations](production-path-validation.json), [full vector
comparisons](numerical-parity-results.json), [broad regression](regression-results.json), and
[archive integrity](archive-integrity.json).
