# Stack-balance diagnosis

`src/model-native.fs` requires `src/kernel-contract.fs`. The first load of
that module at `5649f74` executed:

```forth
Create contract-diagnostic-buf 64 chars
```

The intended contract is `( -- )`: create a named 64-character writable
buffer for `contract-gate-diagnostic$`. `CREATE` defines the word with a data
field address. The literal pushes `64`; `CHARS` converts the character count
to an address-unit count (still `64` here). No word consumed the count or
reserved the writable field. This also left the diagnostic writes without
their intended storage. `ALLOT` performs the missing allocation and consumes
the size.

This was localized by loading each direct prerequisite in order, then
instrumenting a copy of the single suspect line. The instrumented boundaries
are `before <0>`, `after CREATE <0>`, `after 64 <1> 64`, `after CHARS <1> 64`.
The standalone contract include exhibits it without a native library or
any `c-library` in the file. Including the contract before `model-native`
moves the point of first appearance; the guarded second load does not add a
second item. Parent-module preloading varied in the separate order probe.

| Source | Checked `gforth` | `gforth-fast` | Native and cache control |
|---|---:|---:|---|
| Starting `5649f74` | `<1> 64` | `<1> 64` | Existing cache and freshly built libcc bindings; also independently regenerated native libraries |
| Pristine review `af1c6c7` | `<0>` | `<0>` | Fresh native libraries, cold and warm private caches |
| Starting source + `allot` | `<0>` | `<0>` | Same isolated configuration and module dependency order |

The source at `af1c6c7` is identical outside experiments to the archived
passing `cb98303` content and does not have the diagnostic declaration.
This contradicts the earlier attribution of the `64` to pristine source or
the runtime. The prior reversion was described as a sample and is not
archived with a verifiable full source and execution fingerprint.

`tests/test_009i5a_acceptance.py` now seeds two distinct items before a
model-free contract load and verifies the resulting depth and exact items
on both engines. It failed on both engines before the one-word production
change. The archived failure patterns, paired targeted tests and broad run
are tracked in [regression-failure-analysis.md](regression-failure-analysis.md).
The two cells produced when running a restricted GEMM worker path are a
different runtime defect, detailed in [acceptance-test-verification.md](acceptance-test-verification.md).
