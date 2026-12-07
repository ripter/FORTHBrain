# Dispatch-restriction validation

Restrictions now apply to the **actual execution path**: single-vector GEMV,
batched GEMM, small inline execution, worker-dispatched execution, and direct
supported operation invocation.

## Enforcement points

| Restriction | Where enforced |
|---|---|
| `m-parity` (even M) | `contract-check-dispatch` (pooled GEMM wrapper, **before** the B=1 GEMV branch) and `contract-check-gemv` (single-vector GEMV wrappers) |
| worker-slice parity | `?gemm-slices-ok` on the controller before any worker job field is published (uses the same partitioner the workers run) |
| `min-align` (W row alignment) | `contract-check-dispatch` / `contract-check-gemv`, division-by-zero safe (`ma 0<> if …`), plus per-slice W alignment in `?gemm-slices-ok` |
| `min-k` | `contract-check-dispatch` / `contract-check-gemv` |
| Q8 block granularity (`k-blk`) | `contract-check-dispatch` / `contract-check-gemv` (guarded by the extended-layout marker and by `kb 0<>`) |
| `max-b` (batch cap) | the pooled GEMM wrapper, the **direct** native GEMM op words (`gemm-*-forth-neon`), and the B=1 branch (via `contract-check-dispatch`) |
| `pool-safe?` / `worker-invariant?` | the gate, the pooled GEMM wrapper dispatch (via `contract-check-dispatch`), and the pooled GEMV M>64 worker wrappers |

No checks were added inside numerical loops; they run at wrapper/dispatch
boundaries (a bounded number of cell reads per call, worker-slice validation is
O(nw) on the controller).

## Demonstrated failed cases → corrected

The acceptance tool `tools/009i5a1-acceptance.fs` (gforth-fast, live 3-worker
pool) asserts, on the actual execution path:

- C1: odd `M=7` pooled dispatch refused; even `M=12` (even worker slices)
  permitted; the B=1 GEMV branch also runs through the precondition core.
- C2: unaligned `W` (base + 2 bytes) refused; a 16-aligned base with
  mod-8-aligned slices permitted; the shared permissive path no longer divides
  by zero on checked Gforth.
- C3: `k-blk=8`: `K=288` (9 blocks) refused; `K=256` (8 blocks) permitted.
- C4: `max-b=1`: B=2 refused through the pooled wrapper **and** through the
  direct `gemm-q8_0-q8_0-forth-neon` op; B=1 permitted.
- D3/D4: `pool-safe=false` / `worker-invariant=false` on a configured record
  refuse pooled dispatch (no worker slices invoked).

The restriction probe reproductions (odd worker slices with even `M`, aligned
base with a misaligned slice, `B=1` odd `M` executed, direct op above cap, and
the zero-align division-by-zero) are preserved in the before-correction evidence
and documented against the corrected behaviour in
`before-after-reproductions.json`.

## Conservative fallback

For any configuration outside a record's declared supported domain, the engine
either selects the explicitly compatible fallback (the gate's sequential
`custom-op` path at `B=1`, or the un-restricted portable kernels under their own
permissive records) or **rejects safely before invoking the incompatible
kernel**. Custom user operations are never silently bypassed: an undeclared
op falls back to `custom-op`, and a declared-but-incompatible binding is refused
with its diagnostic.

## Compatibility with the incumbent

All Step-1 production records declare permissive values and mark themselves
extended, so every incumbent dispatch passes the checks unchanged (verified by
the A2 byte-identity capture and the six focused pool/batch suites).