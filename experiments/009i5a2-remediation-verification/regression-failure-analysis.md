# Regression failure analysis

The remediation introduced a deterministic production-source defect. Its
contract diagnostic buffer used `64 chars` without `allot`. With equivalently
regenerated native libraries and private Gforth caches, the historical
implementation (`af1c6c7`) loaded cleanly; the remediation source reproduced
the extra `64`; adding `allot` removed it with the same libraries and cache.
The evidence does not support attributing the failure set to persistent
pristine code, libcc artifact drift, or a terminal setting.

## Archived runs and controlled replay

| Run | Discovered | Executed | Passed | Failures | Errors | Skips |
|---|---:|---:|---:|---:|---:|---:|
| 009I.5A passing broad log (`cb98303` source) | 276 | 276 | 276 | 0 | 0 | 0 |
| 009I.5A.1 broad run 1, fresh cache | 276 | 256 | 240 | 16 | 2 class setup | 0 |
| 009I.5A.1 broad run 2, existing cache | 276 | 256 | 240 | 16 | 2 class setup | 0 |
| 009I.5A.2 targeted: pristine review | 3 | 3 | 3 | 0 | 0 | 0 |
| 009I.5A.2 targeted: starting remediation, with new regression | 4 | 4 | 0 | 4 test methods | 0 | 0 |
| 009I.5A.2 targeted: one-word fix | 4 | 4 | 4 | 0 | 0 | 0 |
| 009I.5A.2 corrected broad discovery | 277 | 277 | 277 | 0 | 0 | 0 |

The two old broad runs have the same 16 failed test IDs and two setup
errors. The BF16-activation and block-execution classes stopped on
`FINAL_DEPTH=1` before their 12 and 8 test methods, respectively. Their errors
are not among the 256 tests counted as executed. The 16 executed failures
include stack-depth assertions, stack-clean exception-path invariants, and
Forth exit-1 branches guarded by a nonzero depth (for example,
`test_opt_007a`'s `chk-depth`; that branch prints nothing before exit). The
largely successful numerical/lifecycle output leading up to the failures is
consistent with an already-dirty data stack.

The paired original tests were Qwen exception identity/stack hygiene,
synthetic SSM/backend, and Qwen architecture boundary. They cover different
entry points; their unchanged failures each reported depth 1 at the starting
source and disappeared at the historical and corrected sources. The new
standalone test failed as two `unittest` subtests, hence the pre-fix targeted
runner reports five assertion failures across four test methods.

## Configuration comparison

- The archived 276-pass log does not contain full exported environment,
  compiler or executable checksums, or dynamic-loader provenance. Its report
  records `TERM=xterm-256color`, Gforth 1.0.2 arm64 and the M3 Max. The
  independent review recorded native-library SHA-256 values afterward. Source
  reversion alone would not reconstruct that execution environment.
- Both installed Gforth engines reproduced the source defect. Existing
  `build/gforth-cache-009` and new libcc caches agreed; the fresh-cache
  missing-library messages were cache lookup/compile diagnostics. Installed
  base-wrapper preflight links quiet those messages. The standalone failing
  include does not load libcc or a native dylib.
- All 11 freshly generated assembly outputs and native dylibs in each
  checkout matched the pre-existing canonical copies by SHA-256. The FFI
  wrappers resolve the same relative `build/libforth_*.dylib` install
  names within each checkout. The build manifests distinguish Forth
  production code from separate C/GGML reference dependencies.
- The broad run uses a private source/build snapshot, fresh caches, the
  historical terminal setting, local model inputs and pinned local reference
  tools. The required R001 harness and existing 0.8B reference activation
  fixture are included; historical paths and per-test environment overrides
  are recorded in [environment-comparison.json](environment-comparison.json).

The new broad result passed in 1,734.462 seconds. The one-word fix,
paired controls and disappearance of the full archived failure set in
this run attribute the blocker to the load-time production-source defect.
See [regression-results.json](regression-results.json) for the counts, IDs,
and raw log hashes. The historical logs remain in the original archives.
