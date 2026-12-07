# R002 integration readiness — 009I.5A.1

The Step-1 contract architecture now verifies actual execution bindings, records
the actual numerical execution semantics in the persistent-state signature, and
enforces the declared shape/worker restrictions on the actual dispatch path. The
trusted Step-1 milestone remains byte-identical for the incumbent (A2: 0
differing bytes over 7,946,240 logit bytes).

## Safe registration of future R002 kernels (Steps 2–5)

1. **Publish a qualified pair through the record, not a name list.** A future
   candidate publishes its family record via the same qualified publishers the
   incumbent uses. For a pooled candidate the publisher receives the concrete
   GEMV, the raw/single GEMM tokens and the family pool slot; the gate verifies
   the live concrete execution against the published concrete — an unregistered
   or swapped kernel can never inherit wrapper compatibility.
2. **Declare custom forwarders explicitly.** An op-level wrapper that forwards
   to a family slot must call `contract-register-forwarding ( wrapper-xt
   slot-addr -- )`; it is then resolved to the live slot value, exactly like a
   structural pool wrapper, and remains eligible for batched execution.
3. **Set the declared preconditions honestly.** `min-align`, `m-parity`,
   `min-k`, `k-blk`, `max-b`, `pool-safe` and `worker-invariant` are enforced on
   the actual execution path; a candidate that declares a restriction is refused
   (not silently re-dispatched) when an invocation violates it.
4. **Select a numerical profile explicitly** for any tier change that is not
   byte-identical (ALT-ROWLOOP / ALT-BINARY64 semantics); the profile **value**
   is part of the persistent-state signature, so activating or clearing a
   profile invalidates incompatible state conservatively.
5. **Expect per-binding state invalidation.** A change to any actual execution
   token (raw/single/concrete/profile) invalidates cached state and forces a
   full replay; only bindings whose concrete execution is byte-identical keep
   incremental reuse.

## Gate semantics to preserve during integration

- The tier field remains an eligibility criterion; the concrete-binding check
  enforces that the executed concrete GEMV equals the declared concrete. A
  future qualification table may be added without weakening any branch, but must
  not reintroduce the `?do`/locals constructs this Gforth build mis-runs
  (see `review-finding-dispositions.md` §6).
- The inline GEMM ABI cannot substitute for a pooled op-level GEMM; the direct
  native GEMM op words enforce the record preconditions.
- Custom operations still fall back fail-closed (`B=1`/`custom-op`) unless they
  publish a compatible record.

## Candidate sequence unchanged

Step 2 remains limited to the strict BF16/FP16 `f2_pw_ldnp` GEMV pair, paired
with the unchanged qualified incumbent GEMM. A GEMV-only selection must keep the
record's GEMM side qualified and must demonstrate GEMV invocation plus decode
logits in addition to batched prefill, changing one binding at a time. The long32
first-sample-EOG caveat still applies to decode coverage. Later tiling, binary64
reduction-tree and Q8_0 choices remain governed by the original R002.C
qualifications and restrictions.