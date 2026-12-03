# State-transaction contract (Experiment 009HR.1)

This document defines the corrected commit, rollback and invalidation contract for
the public Qwen35 hybrid engine. It is the contract implemented by
`src/qwen35-model.fs`, `src/generate-cached.fs` and `forthbrain.fs`.

## 1. Terms

- **Committed token**: a token ID present in the model's token history
  (`q35m-toks[0 .. q35m-len-1]`) and represented in the hybrid numerical state
  (full-attention KV slots and recurrent/convolution state).
- **Pending token**: the last emitted token in `cgen-pending-tok`. It has not yet
  been fed into the model. `-1` means no pending token.
- **Numerical state valid**: `q35m-valid?` is true. This requires:
  - the model is allocated and bound to the open Brain;
  - `q35m-valid`, `q35-kv-valid?` and `q35r-valid?` are all true;
  - the operation/hook signature matches the snapshot;
  - committed lengths agree: `q35m-len == q35-kv-len == q35r-len`;
  - the last recurrent position equals `pos0 + len - 1` when the model has
    recurrent layers.

## 2. Token step (`q35m-step`)

`q35m-step ( tok logits-or-0 -- )` is a transaction over one token.

1. Record the committed length `before`.
2. Run `q35m-core`, which computes all layers and appends the token only after
   the whole text trunk succeeds. If the core fails, `q35m-core` invalidates the
   numerical state and rethrows the original exception. The committed length is
   unchanged.
3. If `logits-or-0` is non-zero, run the vocabulary projection. If it fails:
   - restore `q35m-len`, `q35-kv-len`, `q35r-len` and `q35r-last-pos` to the
     `before` boundary;
   - invalidate `q35m-valid`, `q35-kv-valid` and `q35r-valid`;
   - rethrow the original exception.

A failed projection therefore leaves the token **uncommitted** and the pending
token unchanged. The committed history is exactly the pre-step history, and the
numerical state is explicitly invalid. A direct continuation is rejected until
`fb-rebuild` reconstructs the state from the committed history.

## 3. Prefill (`q35m-prefill`)

`q35m-prefill ( ids n logits-or-0 -- )` is all-or-nothing over the supplied token
sequence.

- Argument, capacity, context and token-ID validation happen before any state
  mutation.
- If execution or the final projection fails, the committed boundary is restored
  to the pre-prefill length and the numerical state is invalidated.
- Success commits all `n` tokens exactly once and computes logits for the last
  token when requested.

## 4. Rebuild (`q35m-rebuild`)

`q35m-rebuild ( logits-or-0 -- )` replays the committed token history.

- The committed token IDs are copied out before the numerical state is reset.
- If replay or projection fails:
  - the original committed token IDs are copied back into the model history;
  - the committed length and position base are restored;
  - the numerical state is invalidated;
  - the original exception is rethrown.
- The caller can retry `fb-rebuild` after removing the fault. A successful retry
  replays the same committed history and restores a valid state.
- A failed rebuild never silently replaces the committed history with an empty or
  partially replayed history.

## 5. Component resets

`q35r-reset` and `q35-kv-reset` remain independently callable low-level operations.
They reset only their own numerical state and mark their own validity true. They do
**not** claim that the whole model is valid.

`q35m-valid?` detects the resulting length/position mismatch and reports false.
`fb-continue` then rejects the state through `?arch-cache-valid`; the caller must
use `fb-rebuild` to reconstruct a consistent state.

The hook-policy case where an installed hook reads a mutable parameter that changes
without replacing the hook is not detectable by the engine. That remains an
explicit caller responsibility and is recorded as a deferred finding.

## 6. Allocation readiness (`q35m-alloc` / `q35m-ready?`)

`q35m-alloc` frees any previous allocation, allocates the model and hybrid state,
and re-binds the token-embedding and output-normalization pointers into the current
Brain mapping. `q35m-ready?` requires those pointers to be non-null in addition to
the bound map/generation IDs.

A failed partial allocation is cleaned up by `q35m-free` (and by `q35-free` /
`q35r-free` for their own partial allocations). Readiness therefore means
"allocated, bound and executable", not merely "some storage exists".

## 7. Public accessors

`fb-last-token-id ( i -- tok-id )` accepts only `0 <= i < fb-last-token-count`.
Out-of-range indices throw instead of reading outside `cgen-out-ids`.

## 8. Exception identity and stack hygiene

Catch sites that restore arguments before rethrowing preserve the original
exception code explicitly. In particular, `q35r-block-token` and `q35-block-token`
move the exception code out of the way, discard the restored arguments, then
rethrow the original code. Recurrent and full-attention block bodies also keep
their locals frames small and move inline diagnostics into helper words, because
Gforth 1.0.2 can corrupt the caught value when a word with a large locals frame
throws through a catch. These are implementation constraints, not numerical
contract changes.
