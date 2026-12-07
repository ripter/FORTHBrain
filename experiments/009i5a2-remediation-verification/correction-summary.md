# Correction summary

- **Production:** `src/kernel-contract.fs` now allots the 64-character gate
  diagnostic data field. This restores the load-time stack contract and
  provides the storage its formatter writes to. No explicit stack discard
  or change to arithmetic, state signatures, or kernel selection was needed
  for this regression.
- **Durable regression:** `tests/test_009i5a_acceptance.py` exercises a
  standalone contract include on both checked and fast Gforth, asserting that
  depth and both pre-existing cells are preserved. No assertions were
  weakened. This explains the increase from 276 to 277 discovered tests.
- **Environment:** private native builds and fresh per-checkout libcc caches
  used the existing base-wrapper preflight. Reference dependencies were
  staged locally for the isolated run. Existing caches and native artifacts
  were retained as diagnostic controls.
- **Contract follow-up:** B2/C1/C2/C5 findings are archived with executable
  probes. They are separate from the load-time regression correction and
  remain Step 1 work.
