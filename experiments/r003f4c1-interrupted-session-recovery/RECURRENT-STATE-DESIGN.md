# R003.F.4C.1 — Recurrent-State Ownership Design (as implemented and qualified)

Scope: the per-context persistent Conv1D history and Gated DeltaNet recurrent
state added by the interrupted session (`d6a0f8b`, `forth/metal-exec-graph.fs`)
and exercised/qualified by this recovery assignment.

## 1. Resources

Per `gx-ctx` (one per model context / execution context):

| Resource | Struct field | Shape | Bytes (27B, all 48 layers) | Bytes (0.8B, 18) |
|---|---|---|---|---|
| Conv1D history | `GX-OFF-REC-CONV-BUF` (+cap) | `[nlin, cdim, nh]` f32 | 5,898,240 | 1,327,104 |
| DeltaNet state | `GX-OFF-REC-STATE-BUF` (+cap) | `[nlin, nv, sk, sk]` f32 | 150,994,944 | 18,874,368 |
| Dimensions | `REC-NLAYER/CDIM/NH/NV/NK/SK` | — | — | — |
| Ownership | `REC-OWNER`, `REC-VALID` | enum + flag | — | — |
| Counters | `REC-UPLOADS/DOWNLOADS`, `CONV-UPLOADS/DOWNLOADS` | bytes | — | — |

Sizes are constant with sequence length (no KV-cache-style growth). Buffers
are owned by the context and released by `gx-ctx-destroy`; nothing is global.
Hazard bits 25/26 (`GX-BIT-REC-CONV-IDX`, `GX-BIT-REC-STATE-IDX`) extend the
RAW/WAR/WAW tracker beyond the 25 arena slots.

## 2. Ownership state machine

```
GX-REC-INVALID (0) ── ensure/alloc ─┐
   ▲                                ▼
   │ invalidate/abort          GX-REC-BOTH-CLEAN (3) ◄── zero / upload / download
   │                                │
   │                                ▼ encode read/write op (conv1d, commit_hist, delta)
   │                          GX-REC-GPU (2)
   └────────────────────────────────┘  (download when owner==GPU; sync first if not idle)
```

- `gx-rec-ensure` (dims, IDLE-only): (re)allocates both buffers when
  dimensions change; marks state INVALID. Early-exits when dims match and the
  state buffer exists (and, when `nh>0`, the conv buffer exists).
- `gx-rec-zero`: zeroes both buffers on the GPU; owner ← BOTH-CLEAN
  (caller must also zero any host mirrors).
- `gx-rec-upload-from-cpu ( conv-host rec-host )`: full-surface host→GPU
  copy at IDLE; owner ← BOTH-CLEAN.
- `gx-rec-download-to-cpu ( conv-host rec-host )`: syncs if not IDLE, then
  copies GPU→host **only when owner == GPU**; owner ← BOTH-CLEAN.
  No-ops on null arguments/missing buffers.
- `gx-rec-invalidate`: owner ← INVALID (called on teardown and on any
  abort/exception that could leave partially written persistent state).
- `gx-abort`: if aborted work had written REC bits, invalidates state so
  partial writes are never reused.
- `gx-ctx-destroy`: abort → release rec buffers → release slots → free ob
  buffer → release queue → free ctx. Verified leak-free: every qualification
  run ends `live_bufs=0 live_grps=0`.

## 3. Recorder interaction (per dispatch)

Recorders (e.g. `gx-rec-ssm-delta`, `gx-rec-ssm-conv1d`,
`gx-rec-ssm-commit-hist`, `gx-rec-ssm-l2`) encode against the persistent
buffers with explicit byte offsets, register read/write masks with the hazard
tracker, and — for writers — set owner ← GPU **at encode time**. The kernel
itself mutates state in place; the encode reads/writes are hazard-checked so
the group encoder inserts buffer-scope barriers iff a real intra-command-buffer
dependency exists. `gx-rec-download-to-cpu` then knows whether the GPU or the
host is authoritative.

This is what the `test-conv1d-seq` / `run-delta-pass` coverage exercises:
multiple sub-batches in separate command buffers, state carried only on the
GPU, then downloaded and compared bit-for-bit against the CPU sequential
reference.

## 4. Repair note (this assignment)

`gx-rec-download-to-cpu` was recovered with an argument-check defect: the
`dup 0= … 2drop drop exit` guard ran **after** `{ ctx ch rh | cb sb }` consumed
the arguments, i.e. against an empty stack. Consequences: silent no-copy
(canaries left in host buffers), a −3 data-stack drift per call, and an
eventual out-of-bounds stack access (SIGSEGV). Repaired in `eca5592` to test
the bound locals; the download path is now also robust to null host pointers.
Evidence: `evidence/diag-pre-fix-owner-trace.log`
(`[pre-rec-dl] owner=2 state=0 depth=0` → `[post-rec-dl] owner=2 depth=-3`).

## 5. Integration requirements for `gx-ctx` (production, not yet done)

For the 27B topology from `OPERATION-INVENTORY.md` (`graph=3`):

1. Per-layer offsets: `state-off = layer_index · nv·sk² · 4` bytes,
   `hist-off = layer_index · cdim·nh · 4` bytes within the single per-context
   buffers (the recorders already take byte offsets and do not assume zero).
2. One `gx-rec-ensure` per model (nlin = 48 / 18) at context setup, then
   upload-once or zero-once; thereafter only `download` at state export
   (e.g. before a CPU fallback or context switch) and `upload` at restore.
3. `op-layer-linear-core` (Metal backend) drives the recorder chain:
   pre-projection outputs (slots PRE0..3) → sigmoid → gate/decay → conv1d →
   commit_hist → l2 → delta → head-wise norm → silu_mul → q8 ssm_out borrow →
   res1/post_norm/FFN → res2, all inside one open group per 4-layer span.
4. Fault paths: any exception mid-group must `gx-abort`, which invalidates
   the persistent state when the aborted group had REC writes pending.
5. State export/import (`op-rec-state-sync`) remains a no-op in CPU mode and
   must transfer the full surface on backend switches via upload/download.

## 6. What is verified vs not

Verified (bit-exact, this assignment): Conv1D history persistence across
sub-batches; DeltaNet state persistence across sub-batches; reset-by-upload
repeatability; canary-framed buffers; zero resource leakage; balanced stacks.

Not yet verified: multi-layer offsets at production widths (unit tests used
single-layer buffers); interaction with the full `gx-ctx` production command
graph; export/import across backend switches with a live model.
