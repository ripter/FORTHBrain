# 012D probes — how to reproduce

All probes run from the repository root on the documented environment: Apple
Silicon arm64, Gforth 1.0.2 (`gforth-fast`), `TERM=xterm-256color`,
`OPENBLAS_NUM_THREADS=1`, and the native libraries built by
`sh bench/build-engine.sh` (`FORTHBRAIN_LIBDIR=$PWD/build`).
Model paths are supplied through the public test variables and are deliberately
not written as literal host paths here:

* `FORTHBRAIN_SMOLLM2` — `SmolLM2-135M-Instruct-Q4_0.gguf`
  (the file used by this verification: 91,893,088 bytes, SHA-256
  `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`)
* `FORTHBRAIN_QWEN35_08B` — `Qwen3.5-0.8B-UD-Q8_K_XL.gguf`
  (1,186,443,520 bytes, SHA-256
  `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805`,
  identical to the `SMALL_SHA256`/`SMALL_BYTES` pins in
  `tests/qwen35_generation_ref.py`)
* `XDG_CACHE_HOME` — a populated Gforth libcc cache (this verification used a copy
  of `build/gforth-cache-009`)

| Probe | Command |
|---|---|
| independent contract boundaries (D1–D6) | `gforth-fast experiments/012d-independent-final-verification/probes/independent-contracts.fs` |
| interrupted model initialization (RH-2) | `gforth-fast experiments/012d-independent-final-verification/probes/stranded-load.fs` |
| archive integrity | `python3 experiments/012d-independent-final-verification/probes/archive_integrity.py` |
| benchmark-ratio reconciliation | `python3 experiments/012d-independent-final-verification/probes/reconcile_ratios.py` |
| capture digest verification | `python3 experiments/012d-independent-final-verification/probes/verify_captures.py` |
| regression log recount | `python3 experiments/012d-independent-final-verification/probes/count_log.py <log>` |

## Before/after matrix

The "before" observations in `../runtime-verification.md` were produced by
extracting the pre-remediation source into a scratch root and running the *same*
instruments against it:

```sh
rev=b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4
mkdir -p build/tmp/012d/before-$rev
git archive $rev forthbrain.fs src architectures backends chat tools tests/test-paths.fs \
  | tar -xf - -C build/tmp/012d/before-$rev
# then copy the 012C fixtures, tests/load-catch.fs and these probes into that tree,
# copy $FORTHBRAIN_LIBDIR/libforth*.dylib into its build/, and run the instrument
# with FORTHBRAIN_LIBDIR and XDG_CACHE_HOME pointed at the scratch tree.
```

Nothing is written under `build/tmp/012c/` by any probe in this archive.

## Raw evidence

`raw/probes/*.log` holds the sanitized before/after transcripts of the matrix
(repository and home paths replaced by `<repo>` and `<home>`).
