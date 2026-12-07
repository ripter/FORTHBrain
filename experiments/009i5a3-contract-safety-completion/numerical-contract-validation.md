# Numerical compatibility and dispatch boundaries

An active family record chooses execution tokens and declares a tier. That
publication is distinct from backend qualification. The qualification key is
`(family-record, ABI role, exact execution token)`. It maps to one established
tier; conflicting qualification of the same key is rejected. The family gate
checks the concrete GEMV, raw GEMM (including `ldy` ABI), and inline GEMM.
There is no use of an operation name or a nominal accumulator width in the
decision. Portable scalar and GGML qualifications are installed with
`batch-ops.fs`; ARM64 FUSED2 qualifications and the existing rowloop GEMV
identities are installed by `gemm-native.fs`.

For pooled dispatch, the descriptor anchors the GEMV slot and both canonical
wrapper identities to the actual implementation. The active record must
match this descriptor, the live slot value, and the current op actions. An
opaque routine does not inherit qualification by declaring itself a
forwarder. `contract-forwarder:` constructs an exact forwarding word:

```forth
' pool-gemv-q8_0 contract-forwarder: selected-gemv
' pool-gemm-q8_0 contract-forwarder: selected-gemm
```

Install and publish those new op tokens ordinarily. For genuinely new
concrete implementations, `contract-qualify-kernel` consumes
`( family ABI-role xt validated-tier -- )`; this is a trusted qualification
step following numerical validation, separate from active publication. It is
not a numerical test or a security boundary. Forth callers with arbitrary
dictionary access must respect the definitions' immutable targets and the
contract registration APIs. The old opaque `contract-register-forwarding`
declaration is superseded by the structural form.

The Step 1 qualifications use established family-specific scalar, GGML,
FUSED2 and rowloop references. There is no production qualification here
for an alternate binary64 tree. Before qualifying that tier in a later
assignment, evidence must establish one exact compatible tree for the
GEMV/raw/inline roles; the fact that two implementations both accumulate
in binary64 cannot establish that relationship.

Loading the Apple package establishes native identities without overwriting
the active portable record. The native backend still publishes the existing
direct or pooled choices when selected. Low-level direct pooled calls remain
available for explicit native use and for ABI tests; Qwen production batching
goes through the family gate. The custom fallback keeps the live GEMV op.

## Runtime checks

The GEMV and GEMM front doors enforce shape restrictions with actual
arguments. For a restricted large pooled call, the controller owns the lock
while evaluating each nonempty range. The worker consumes the same recorded
range, including with a custom partitioner. Preflight refusal releases the
lock without dispatching or touching output, and the next operation starts
with no stale plan. The existing error-draining, job-kernel restoration and
caller-slice exception semantics are retained. Validation is at the call and
worker-slice boundaries, outside the arithmetic loops. Alignment constrains
the weight pointer presented to a dispatch unit; kernels with restrictions
on internal row accesses must retain their own guards.

The Qwen signature still fingerprints the operation actions, concrete pool
slots, tier, profile value, and raw/inline tokens. A raw-only qualified
replacement replays at B=8 under its new exact token. The earlier deliberately
perturbed raw-only word now triggers sequential fallback and never executes.
A fully qualified, explicitly profiled rowloop pair is a separate changed
numerical configuration and replays at B=8. Each trial was compared to a
separate fresh process with the same bindings and token IDs.
