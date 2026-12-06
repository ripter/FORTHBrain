# R002 integration readiness

**C — Significant architectural or numerical correctness problems. Hold Step 2.**

The trusted milestone reproduced the incumbent vectors and dispatches correctly under the measured configuration. The production gate nevertheless admits undeclared numerical bindings, and the cache can reuse incompatible state after a change to an actual GEMM token. These failures do not require any R002 candidate to reproduce, and a byte-identical candidate or a passing broad run would not correct them.

## Bounded corrections before candidate integration

1. **Validate and select a complete qualified pair.** Keep op, concrete pooled GEMV, inline GEMM, raw GEMM, profile and ABI distinct. Require the live op and underlying dispatch selections to match the validated tuple; accepting the inline ABI as a top-level substitute for a pooled record is too permissive. Validate pair compatibility using an exact tuple from a qualification source, rather than trusting the tier argument on arbitrary registration. Make record publication and activation one quiescent operation, keep native module load separate, and resolve or remove legacy GEMM mirrors. Unknown wrappers can continue to fail closed without altering separately programmable single-token operations.
2. **Record the actual semantics for reuse.** Snapshot the live raw and inline execution tokens and the numerical profile **value**, together with the properties or an activation identity that changes when the selected numerical execution changes. Keep the partition key and pending-token checks. The mutation probe must get `state-invalidated`, zero reuse, rejected pending continuation, and byte identity with a clean replay.
3. **Enforce restrictions at their actual boundary.** Guard zero alignment before taking a remainder; validate the relevant whole-matrix and worker-slice addresses/parities and required K granularity before invoking a restricted kernel. Use a distinct GEMV shape/worker contract for B=1. Enforce a GEMM limit on every eligible entry that can execute it; prohibit unsafe or worker-dependent pooled dispatch. Keep the portable and fully permissive incumbent configurations working on both checked and fast Gforth.

Re-run the archived/review production-path, ABI/canary and pending/replay cases for these corrections, then obtain the clean Step 1 broad gate. A corrected pool-exception fixture should be tested separately with the four-block Q8_0 row size documented.

## Candidate sequence after correction

Step 2 is limited to the strict BF16/FP16 `f2_pw_ldnp` GEMV pair. R002.C's byte-parity evidence is promising, but complete-model benefit and the FP16 paired measurement remain unverified. A GEMV-only selection must pair with the **unchanged, qualified** incumbent GEMM, including its independent B limit: Step 2's written `max-b=1` cannot apply to the overall GEMM record at the same time as the required B=8. Check actual GEMV invocation and decode logits as well as continued batched prefill, by changing one binding at a time. A long32 EOG at the first sample is insufficient decode coverage by itself.

Later tiling, alternate binary64 reduction trees, and Q8_0 choices remain governed by the original R002.C qualifications and restrictions, including explicit profile selection for a semantic change. This review does not qualify their performance or recommend changing the candidate order.
