# Remaining Step 1 findings

| Requirement | Reproduction on `88b20f33` | Mechanism corrected | Independent after-control |
|---|---|---|---|
| B2 | Zero Q8 raw or FP16 GEMV fell back but reported `<none>`; zero BF16 inline reported the right last-family diagnostic. | The complete gate stops at its first failing check. BF16 preparation returns its own flag. Diagnostics are reset when a new query starts. | All nine family × missing-token cases reached `B=1/custom-op` and reported the exact family and field. |
| C1 | M=66, two 33-row slices, entered both GEMV workers through B=1. Accepted even-slice GEMM with alignment unset leaked two zeros. | Both GEMV and GEMM use named dimensions and a single controller-side start/count check. Restricted worker paths consume the checked plan under the existing pool lock. | Zero calls and unchanged output on refused odd whole/worker shapes; even inline and worker paths ran with intact guards and zero depth delta. Tested Q8_0, FP16 and BF16, and an empty-slice partition. |
| C2 | Direct GEMV accepted `W+2` when Y was aligned. Aligned Q8 starts `(0,32)` with counts `(32,34)` were refused. | Use actual W and K. Check the address passed to each nonempty worker (`W + r0 * row-bytes`), with a separate count and a zero-alignment fast path. | Misaligned W or worker input refused before any writes; an unaligned Y is legal when W meets the contract. Both workers execute on aligned starts even when counts differ. |
| C5 | Mixed publication and raw mutation used batch 8; the real rowloop raw ran 186 times and changed complete logits. Inline mutation remained eligible without reaching that ABI on this model fixture. | Exact qualified identities are independent of the active record; check live GEMV, raw and inline roles, canonical pool bindings and structural forwarders. | Mixed raw, mixed inline, relabelled GEMV and opaque outer GEMM all refuse. Mixed fallback runs no rowloop GEMM and matches the whole forced-sequential output. A qualified alternative remains batch-eligible and produces its own same-profile sequential logits. |

The B=1 and direct GEMV controls also enforce the actual K restriction. C3,
C4, D2 and D4 remain covered, together with worker exceptions and retry.
The historical findings were reproduced with the unmodified 009I.5A.2 probes.
See [before/after data](before-after-reproductions.json) and the raw logs.
