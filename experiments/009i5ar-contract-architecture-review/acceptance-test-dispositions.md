# R002.C acceptance dispositions

The pinned acceptance specification at R002 `0fc0338` enumerates **33** IDs (A4 + B5 + C5 + D6 + E5 + F8), although the assignment refers to 31. All 33 are covered: **19 passed, 8 failed, 6 deferred, 0 insufficient-evidence**. “Passed” can be limited to the specified observation; related failures are called out where they affect integration. Tests of future candidate implementations remain deferred.

| ID | Disposition | Evidence and limits |
|---|---|---|
| A1 | Step 1 passed | Public generation on both local models, w2 and long32, returned B=8, `none`, compatibility true, with 8/10 workers. |
| A2 | Step 1 passed | All eight final vectors matched the archived pre-change bytes and the reported post digests. Independently replayed both 0.8B prompts before/after. 27B long32 stops at the first sample, so its archived “decode” file is a duplicate; a bounded fixed-token production run separately compared one true 27B long32 decode step before/after. |
| A3 | Step 1 passed | Real BF16 raw sentinel at M=67 and inline sentinel at M=64; independent probe also covers Q8_0 and FP16. This corrects the former hardcoded-raw dispatch. |
| A4 | Step 1 passed | Disjoint six-/seven-argument sentinels, exactly one inline call and three worker slices, full per-row/token pattern and guards. |
| B1 | Step 1 passed | Unknown BF16 op gave B=1/`custom-op`. Restoring valid operations gave B=8/`none`; a mismatched top-level pair and changed BF16 activation preparation both fell back. |
| B2 | Step 1 failed | A zero raw token produced a safe B=1 fallback; source rejects any of the three required tokens being zero. The emitted reason is only `custom-op`; no diagnostic identifies the incomplete family/field, as the test requires. |
| B3 | Step 1 passed | Experimental record produced B=1 even with an explicit rowloop profile. Setter rejects selecting the experimental profile itself. |
| B4 | Step 1 passed | Rowloop-tier declaration with the fused2 diagnostic name produced B=1 without the profile. Names are not consulted. This is not a substitute for C5. |
| B5 | Step 1 passed | The same rowloop-tier declaration produced B=8 only when the tier was explicitly selected. Profile changes fail to invalidate state (D2). |
| C1 | Step 1 failed | Outer pooled GEMM rejects odd M=7 and allows even M=8, correcting the checker-level case. An even M=68 reaches two odd raw worker slices, and the B=1 GEMV branch accepts odd M. |
| C2 | Step 1 failed | Pooled GEMM rejects an unaligned base with the output untouched. An aligned base still produced a misaligned Q8_0 worker slice. Zero-alignment permissive checks also divide by zero on checked Gforth. Preserving a future candidate's internal guards is separate. |
| C3 | Step 1 failed | Below-minimum K is refused, but 9 blocks passed a minimum of 8. The record cannot express an eight-block multiple, and the wrapper only enforces Q8's one-block multiple. |
| C4 | Step 1 failed | The pooled wrapper refuses above the cap. A direct op accepted by the gate executes above the same published cap; the test demonstrated both dispatches. |
| C5 | Step 1 failed | Replacing an op without updating its record is caught. Publishing a genuinely different Q8_0 rowloop/fused2 pair as `FUSED2` still makes it eligible; changing a live GEMV under the incumbent wrapper does too. No candidate is needed to demonstrate this. |
| D1 | Step 1 passed | Active layer intervention produced B=1/`hook-active`; 792 calls and byte-identical prefill and true decode logits before/after. Source checks all four named hooks. |
| D2 | Step 1 failed | The literal tier-change example now invalidates. Changing the profile value or selected raw token does not; raw change led to stale prefix reuse and 888,804 differing logit bytes. |
| D3 | Step 1 passed | The specified `q35m-ops-batch-compatible?` check rejects `pool-safe?=false`. The broader requirement that a non-re-entrant kernel never be pooled is still unmet at direct dispatch/B=1; see D4 and the kernel review. |
| D4 | Step 1 failed | Production eligibility refuses `worker-invariant?=false`, but direct batched dispatch with a live pool still invoked all three slices with that flag false. |
| D5 | Step 1 passed | Serial portable backend (no Apple GEMM words) executed B=8/`none`; every captured prefill/decode byte matched the portable starting implementation. Separate B=1 portable run served as the independent numerical reference. |
| D6 | Step 1 passed | Explicit portable package load and native single/pooled selection worked; each selected configuration was eligible, and portable restored successfully. Loading the Apple package prior to selecting it clobbers two portable metadata fields (see lifecycle finding). |
| E1 | Deferred, Steps 2–5 | Requires production BF16/FP16 `f2_pw_ldnp` bindings and candidate model comparisons. |
| E2 | Deferred, Steps 2–5 | Requires actual shipped candidate configurations; the equivalent Q8_0 forwarding pair independently proves Step 1 can accept a compatible alternative. |
| E3 | Deferred, Steps 2–5 | Requires a Q8_0 candidate and separately attributed decode evidence. Prefill is not evidence for its GEMV. |
| E4 | Deferred, Steps 2–5 | Requires candidate combinations and one-binding-at-a-time comparisons. |
| E5 | Deferred, Steps 2–5 | Requires candidate per-layer, full-logit and multi-prompt evidence. |
| F1 | Step 1 passed | Pinned R002.C evidence has canary normal PASS/0; canary and numeric injections both FAIL/1. The compile-only top-level `if` issue is corrected in the research tooling. |
| F2 | Step 1 passed | R002.C runner tests consistency of process exit and emitted status and treats either mismatch as failure; four archived scenario status pairs agree with logs. |
| F3 | Step 1 passed | Nine R002.C A/B comparisons log both actual resolved tokens. Independent model capture also reports the live op and pool bindings. |
| F4 | Step 1 passed | All nine A/B comparisons describe `effective_workers`, `effective_batch`, `pool_active`, and `pool_nw` separately. |
| F5 | Step 1 passed | All nine archived A/B cases report initialization readback, `blocks_bad=0`; runner source rejects a failed scenario. The immutable research fixtures were reviewed without execution in the R002 worktree. |
| F6 | Step 1 passed | Archived subsequent run contains 276 passing tests, zero failures/errors/skips. The earlier one-failure run and uncertainty are preserved in the flake assessment. |
| F7 | Deferred, Steps 2–5 | Requires end-to-end regression coverage for each newly shipped R002 kernel configuration. |
| F8 | Step 1 passed | Verified raw bytes for all 1,341 implementation-start and 1,363 review-start archives; no production changes in this review, both drafts byte-identical/untracked, all 1,747 tracked R002 files verified. |

F1–F5 use the pinned research source and archived diagnostics, not a new execution of the research tooling. The old runner contains an absolute pre-H001 worktree path; repeating it in the read-only worktree is outside this verification. Production observations and exact comparison counts come from the accompanying probes.
