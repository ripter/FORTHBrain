# Reproduction commands

Run from the repository root with the existing Gforth 1.0.2 ARM64 build.

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1
```

## Corrected independent probes

```sh
gforth-fast tests/performance-remediation-model-free-009i4r1.fs
gforth-fast tests/performance-remediation-smollm2-009i4r1.fs
gforth-fast tests/performance-remediation-cli-rollback-009i4r1.fs
gforth-fast tests/performance-remediation-qwen08b-009i4r1.fs
gforth-fast tests/performance-remediation-qwen27b-009i4r1.fs
```

Expected terminal markers: `009I4R1_MODEL_FREE_OK`, `009I4R1_SMOLLM2_OK`,
`009I4R1_CLI_ROLLBACK_OK`, `009I4R1_QWEN08B_OK`, `009I4R1_QWEN27B_OK`.

## Durable unittest coverage

```sh
python3 -m unittest -v tests.test_performance_remediation_009i4r1
```

Broad discovery (run once after corrections stabilized):

```sh
PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH" \
TERM=xterm-256color FORTHBRAIN_LIBDIR="$PWD/build" \
XDG_CACHE_HOME="$PWD/build/gforth-cache-009" OPENBLAS_NUM_THREADS=1 \
python3 -m unittest discover -s tests -v
```

The raw final capture is `evidence/broad-unittest.log`.

## Performance sanity

```sh
python3 experiments/009i4r1-performance-remediation/tools/bench_sanity.py
```

Writes `performance-sanity-results.json` and compares Qwen0.8B incremental B=8
against the archived 009I.4D endpoint medians.

## Archive integrity

```sh
python3 experiments/009i4r1-performance-remediation/tools/verify_archives.py
```

Read-only. Writes the same JSON shape as `archive-integrity.json`. The historical
population is the set of tracked files under `experiments/` at the remediation
start; ignored artifacts are reported separately.

## Historical before captures

The reviewed revision's independent probes and captures remain in
`experiments/009i4r-performance-review/`. This remediation's own before captures
(at `345fe87`) are in `evidence/before/`; after captures are in `evidence/after/`.
