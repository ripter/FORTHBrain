# Worker-pool flake disposition

## Findings confirmed

Sol's worker-flake assessment confirmed a **pre-existing invalid test fixture**
in `tests/pool-exception-safety-009i4r3.fs`:

- `alloc-fixtures` allocated `M-ROWS 34 *` = `65 × 34 = 2,210` bytes for the Q8_0
  weight buffer, but `fill-q8` (and the M=65/K=128 Q8_0 dispatch) needs
  `M-ROWS × (K-ROWS/32) × 34` = `65 × 4 × 34 = 8,840` bytes — the test wrote and
  read **6,630 bytes past its allocation**. Overlap or heap-layout changes can
  contaminate either output without any worker concurrency, which is exactly the
  class of the archived intermittent mismatch (`post-failure retry byte-exact`).

## Correction

The demonstrated under-allocation is corrected to
`M-ROWS K-ROWS 32 / * 34 * allocate`. This matches the review's own
allocation-corrected control (`run_focused.py` used the identical expression).

## Verification (fixture, isolated)

`tests/pool-exception-safety-009i4r3.fs` now passes on a clean process
(`…_POOL_EXCEPTION_SAFETY_OK`), including:

- the four pooled GEMV inline throw/release/restore checks,
- the dispatch-path kernel-throw check, and
- the previously flaky `post-failure retry byte-exact` assertion.

It is one of the six focused suite results in `regression-results.json`.

## What is NOT claimed

- The fixture correction does **not** establish the exact causal chain of the
  archived intermittent broad-run failure; that remains unresolved and is
  documented separately from the contract remediation.
- Numerical tolerances and meaningful assertions were not altered — only the
  under-allocation.
- No unrestricted worker-runtime debugging campaign was undertaken and none of
  the observed failures were discarded.

## Remaining instability (documented separately)

The `tests/pool-worker-exception-009i4r3.fs` suite (which deliberately loads a
minimal module set to avoid the pre-existing SIGILL instability of the worker
synchronization under the wider native set) continues to pass in its minimal
configuration. The wider-module SIGILL instability predates this remediation and
remains outside its scope, as documented in that test's header and in the
review's worker-flake assessment.