# Prioritized findings

Severity reflects the observed or directly implied impact within the stated scope. Confidence describes the strength of the evidence for the finding; unresolved contracts and root causes are qualified separately. Priority is the recommended remediation order: **P1** before relying on recovery or claiming numerical parity, **P2** for backend and state hardening, **P3** for test and diagnostic follow-up.

| ID | Finding | Severity | Confidence | Priority |
| --- | --- | --- | --- | --- |
| F01 | Continuation retry duplicates an already-appended pending token | High | High | P1 |
| F02 | Failed rebuild clears the committed context | High | High | P1 |
| F03 | Saved 19-position logits breach numerical checks despite top-1 agreement | High for a parity claim | High for the capture; partial attribution | P1 |
| F04 | Native DeltaNet updates are wrong at sampled non-multiple-of-four widths | Medium; broader exposure unverified | High for the probe | P2 |
| F05 | Cache validity stays true after a component reset or a mutable hook policy change | Medium | High for the observations; public contract unresolved | P2 |
| F06 | Low-level model reallocation reports ready with key pointers absent | Medium | High for the probe; call contract unresolved | P2 |
| F07 | Unknown architecture selection changes the reported selected ID | Medium | High for the probe; dispatch impact unresolved | P2 |
| F08 | Legacy archive assertion flags the addition of the later 009H.1 archive | Low | High for the failure; predicate diagnosis inferred | P3 |
| F09 | The sampled generation path makes no calls to the installed SiLU operation hook | Informational | High for one path; coverage unresolved | P3 |

## P1 — Public state recovery and parity claims

### F01 — Failed continuation is unsafe to retry

[Probe output](state.log) and [setup](evidence/state.fs): on the 0.8B fixture, `fb-continue` throws `-777` from an injected output projection failure. Context use advances from 1 to 2, pending token `11` remains set, and `fb-cache-valid?` returns true. With the fault removed, retry yields history `9419 11 11`.

**Remediation:** Make token history, hybrid caches and pending-token accounting commit together, or explicitly invalidate and recover from the last committed position. Acceptance should include an injected projection failure followed by retry and compare token history, pending state and caches against a fault-free continuation.

### F02 — Failed rebuild discards committed history

The same probe calls `fb-rebuild` after configuring the convolution hook to throw `-888`. The original exception is preserved, but context goes from length 3 to 0 and cache validity becomes false. The live engine no longer reports the prior context after the caller catches the failure. [Output](state.log) · [setup](evidence/state.fs)

**Remediation:** Retain the committed token IDs independently of the replay being rebuilt, so a failed rebuild leaves sufficient state for retry. Acceptance should check exception propagation, retained history and successful retry after removing the injected failure.

### F03 — Top-1 agreement does not establish numerical parity

All four saved sequence-19 modes had 19/19 top-1 matches. Peak absolute error ranged from `0.7105584` to `0.8200722`; minimum cosine ranged from `0.9980788` to `0.9984040`. Every mode had at least one position exceeding absolute error `0.5` and at least one below cosine `0.9995`, the checks used in the saved analysis. Separately, a CPU-source RMSNorm arithmetic reconstruction matched the captured first attention normalization exactly; both alternate variants changed the calculated FP16 Q8 scale from `0x25f4` to `0x25f5` at position 9, block 21 (zero-based). The same-input packed-row comparisons found one GGML-versus-portable byte difference at width 1024 and none at width 3584. These are localized differences, with no measured attribution of the later logit error. [Output](captures.log) · [analysis method](evidence/check-captures.py)

**Remediation:** Keep the numerical checks intact and report top-1, absolute error and cosine separately. Before claiming parity, compare the captured rounding modes through the same downstream path and establish whether that accounts for the positions still outside the checks.

## P2 — Backend boundaries and state invariants

### F04 — Native DeltaNet mishandles sampled unaligned widths

An analytic finite probe starts from zero state, with value `2`, key `3` and beta `1`; each corrected state entry should be `6`. The native entry point produced `2` in all entries at widths 1 and 3, and in 5/25 and 21/49 entries at widths 5 and 7 respectively. Widths 4, 8 and 128 agreed with the expected state. The 27B metadata records SSM state size 128; the probe did not show that the normal model path reaches a failing width. [Output](delta.log) · [setup](evidence/delta-tail.py) · [target metadata](target.json)

**Remediation:** Define and enforce the supported widths at the dispatch boundary; use the portable implementation for unsupported widths or correct the native tail if those widths are intended to be supported. Acceptance should cover both aligned and unaligned finite cases through the boundary callers use.

### F05 — Cache validity misses two observed state changes

In the 0.8B probe, `q35r-reset` clears the recurrent length while public context length stays 3 and `fb-cache-valid?` stays true. After a successful rebuild with an installed convolution hook, changing a parameter read by that same hook also leaves the cache marked valid. The probe does not establish whether either mutation is part of the supported public contract or whether validity is intended to track arbitrary hook internals. [Output](state.log) · [setup](evidence/state.fs)

**Remediation:** Define which component and intervention changes invalidate a public context. For supported changes, propagate invalidation or provide an explicit dirty/rebuild operation for callers whose hook behavior changes without replacing the hook.

### F06 — Low-level reallocation leaves ambiguous readiness

After the failed-rebuild scenario, `q35m-alloc` makes `q35m-ready?` report true while `q35m-tok-data` and `q35m-norm-data` are both null. The probe did not demonstrate a failure through a supported public model-open path. [Output](state.log) · [setup](evidence/state.fs)

**Remediation:** Clarify whether readiness means storage allocated or model executable. If callers use this predicate for executable readiness, require the required model pointers before returning true.

### F07 — Failed architecture lookup overwrites the selected ID

With `fixture` selected, `arch-load-package` for `missing` returns false and `arch-selected-id` changes to `missing`. The saved probe covers selection metadata; it does not establish how an active engine dispatches after the error. [Output](registry.log) · [setup](evidence/registry.fs)

**Remediation:** Publish the selected architecture only after successful resolution/registration, or explicitly define and expose an unselected error state. Verify the selected ID and active dispatch agree after a failed load.

## P3 — Test and diagnostic follow-up

### F08 — Legacy archive assertion rejects later archive paths

The one failure in the focused run lists only 32 paths under the later `experiments/009h1-native-recurrent/` archive. The independent saved byte check found no changes against the 009H.R baseline and no mismatches against the 30 stored 009H.1 checksums. This supports a historical-set scoping issue; the closeout did not inspect the assertion implementation. [Failure](focused.log) · [byte-check result](archive-check.json)

**Remediation:** Define the protected set using the older experiment’s baseline or manifest. Verify those bytes and allow subsequent experiment directories, while retaining failures for a change to any protected file.

### F09 — Hook coverage remains unverified

The installed `op-silu-mul` observer received zero calls during the initial sampled 0.8B generation. This establishes that the observer did not see this path; it does not establish that SiLU was omitted or that the hook was promised for all SiLU operations. [Output](state.log) · [setup](evidence/state.fs)

**Remediation:** Document which generation paths use this operation seam if interception coverage matters to backend authors or experiments.
