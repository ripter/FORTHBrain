# 009I.5A.6 — Integration readiness

**Assessment A — F-1 closed; Step 1 verified and ready for qualified Step 2
integration.**

## Basis

The one outstanding Step-1 defect found by the 009I.5A.4 independent review is
closed. All three F-1 numerical configuration changes were independently
reproduced on the current canonical HEAD (`72f8e527`) and each now behaves
correctly:

- Incompatible cached neural state is invalidated.
- Incompatible pending continuation is rejected.
- Incompatible prefix state is not reused.
- Recomputed neural outputs match independent fresh execution under the same
  numerical configuration, byte-for-byte, in every case.
- Unchanged configurations retain incremental reuse.
- Qualified equivalent replacements retain batching.

The archived 009I.5A.5 evidence was independently verified from raw bytes: six
0.8B replay cases, one bounded 27B replay case, ten byte-identical incumbent
numerical captures, 282 discovered/executed/passed broad regression tests with
zero failures, errors or skips, and the +0.47% bounded warm inference
comparison. Historical archive integrity holds.

The previously verified B2, C1, C2 and C5 requirements were not reopened, and
the six deferrals (E1–E5, F7) recorded by 009I.5A.4 are unchanged.

## Authorization

The **qualified strict-parity R002 BF16/FP16 candidates may proceed to a
separate production integration assignment.** That assignment must be scoped
and reviewed on its own; this closure verification does not perform it.

## Not authorized

- No unqualified R002 kernel is authorized.
- No numerical contract change is authorized.
- No numerical profile may be introduced to admit a candidate that does not
  otherwise qualify.
- The corrected state signature must not be redesigned or relaxed to
  accommodate a candidate.

## Constraints carried into Step 2

- The qualification table is at 27 of 48 entries and the forwarder table at 0
  of 8. Both fail closed when exhausted. Plan capacity before adding candidate
  kernels.
- The requested prefill chunk size is not part of the state signature. A
  candidate whose batched path differs numerically from its sequential path
  could mix the two within one sequence if the requested chunk size is changed
  mid-sequence. Strict-parity candidates are unaffected. Any non-strict-parity
  candidate must address this explicitly before integration.
- Configuration changes must be completed between inference calls with an idle
  worker pool. Opaque implementations that change their own arithmetic without
  changing a published identity are outside the configuration interface.
- The historical intermittent worker mismatch and the wider-module native
  SIGILL limitation remain separately documented and unresolved.
- `contract-gate-diagnostic$` still appends into a fixed 64-byte buffer without
  a bounds check; the longest current diagnostic is 56 bytes.

## Evidence

`REPORT.md` · `f1-closure-results.json` · `archive-integrity.json` ·
`probes/README.md` · `evidence/`
