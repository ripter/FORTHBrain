# Qwen cached-state execution policy

`q35m-reset` snapshots the configuration when it clears the hybrid state.
`q35m-sig-matches?` compares the saved state association with the current
configuration using the same writer for both. The signature is an in-process
tuple of cells compared exactly. It does not execute kernels, consult or
change the batch-gate diagnostics, or observe the qualification-table size.

| Part | Values compared |
|---|---|
| Model | Mapping and load-generation identity |
| Math and hooks | Live deferred operation tokens for sequential and batched math, activation interventions, and pool GEMV/GEMM slots; registered forwarding targets |
| Partition | Partitioner token and target, plus the existing `pool-partition-compat-nw` value |
| Profile | Current `kernel-contract-profile` value |
| Each Q8_0, FP16, BF16 contract | Declared tier; alignment, parity, min-K, max-B and K granularity; batch-capable, worker-invariant and pool-safe predicates; extended-layout predicate; published op binding identities and pool descriptor |
| Each concrete ABI role (`CONTRACT-GEMV`, `CONTRACT-RAW`, `CONTRACT-INLINE`) | Published token, its resolved target, and the target's qualification for this family and role (`TIER-NONE` if absent) |

Truth-valued fields compare by their dispatch predicate. Diagnostic names and
other display metadata do not enter the comparison. Registering an unused
qualification, repeating an active qualification, or defining a dormant
forwarder does not invalidate state. Rebinding to a different exact token
continues to invalidate conservatively, even if the two tokens are qualified
for the same tier and the batch gate stays open. Requested chunk size retains
its existing semantics within a batch-capable configuration.

## Configuration and continuation

Use the engine's `fb-use-native`, `fb-use-portable`, `fb-set-workers`,
`fb-use-precision` and `fb-use-reference` for built-in choices. Backend authors
should bind the `op-*` actions, set live pool selections where applicable, and
publish matching records with the existing `contract-publish-*` words. The
low-level publication words separate tokens (`contract-publish-tokens`),
preconditions (`contract-publish-props`), and the concrete GEMV, pool slot and
K granularity (`contract-publish-actual`). Qualification
with `contract-qualify-kernel` is a separate trusted assertion following
validation, for an exact family, ABI role and implementation. Use
`contract-profile!` / `contract-profile-clear` for profiles and
`contract-forwarder:` for structural forwarding. A forwarder resolves its
target at definition time; its body is immutable under the supported API.
Publish a new word to select a different target. The regression mutates a
body deliberately to reproduce the independent finding.

Complete changes between inference calls with idle workers. Opaque code that
changes its own arithmetic without changing any of these identities must be
published via a new token or explicitly reset by the caller; arbitrary writes
and concurrent reconfiguration are outside this interface.

An incompatible signature makes `fb-cache-valid?` false. `fb-continue`
refuses an already-sampled pending token because it came from stale logits.
`fb-generate-tokens-incremental` with the full prompt then replays every prompt
token under the current configuration using the existing `state-invalidated`
path. After replay, generation and further continuation can use the newly
computed state. The lower-level `q35m-rebuild` remains available for explicit
rebuild from committed history.
