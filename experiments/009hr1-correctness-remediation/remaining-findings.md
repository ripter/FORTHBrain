# Remaining findings and deferrals

The following 009H.R findings were not fully closed in 009HR.1. They are recorded
here so that they are not mistaken for corrected behavior.

## Deferred

### F03 — numerical parity beyond top-1 agreement

Status: deferred. The saved 19-position captures still exceed the absolute-error
and cosine checks used by the capture analysis. This assignment corrected
correctness and memory-safety defects only; it did not attempt to attribute or
eliminate the extended Qwen/llama.cpp numerical differences. The existing checks
and tolerances were not relaxed. The next experiment should compare the captured
rounding modes through the same downstream path and report top-1, absolute error
and cosine separately.

### F09 — SiLU hook coverage

Status: deferred. The sampled public generation path made no calls to the
installed `op-silu-mul` observer. This is an instrumentation-coverage question,
not a demonstrated omission of SiLU. The activation contract should document which
paths use the seam.

### Worker-pool kernel error cleanup

Status: deferred. A kernel exception on the main worker-pool slice can leave
`pool-busy` set, and a worker-thread exception has no shared error protocol. A
correct fix needs a pool-wide error/abort protocol, barrier release and join
semantics; it is not a tightly scoped change. The current assignment did not
exercise worker-pool faults.

### Hook policy changes without hook replacement

Status: deferred. The engine snapshots the installed hook identity and the
operation signatures. It cannot observe a mutable parameter read by an unchanged
hook. Callers that change such a parameter must call `fb-rebuild` explicitly.
This limitation is now documented in the state-transaction contract.

### Full 27B execution and capacity

Status: deferred. The 27B configuration guard remains enabled and rejects the
model before allocation. The 27B metadata and allocation arithmetic were validated
without executing the model. Whole-file identity, complete-model parity, runtime
memory capacity, long-context behavior and end-to-end latency remain open.

### Comprehensive audit

Status: out of scope. This assignment did not repeat the independent engineering
review or audit unrelated assembly generators, unrelated architecture packages or
the full numerical pipeline.
