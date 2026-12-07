# 009I.5A.4 — Reproduction

Independent probes for the final targeted contract-safety verification of
R002.C Step 1. All probes run from the canonical checkout with an
independently regenerated private native build.

## Build

```sh
python3 experiments/009i5a4-final-contract-verification/evidence/native-build/prepare_native.py "$PWD" "$PWD/build/tmp/009i5a4/build"
python3 experiments/009i5a4-final-contract-verification/evidence/native-build/record_provenance.py "$PWD"
```

`prepare_native.py` regenerates every `src/arm64/generate*.fs` assembly file and
compiles the eleven Forth-authored native libraries into
`build/tmp/009i5a4/build/native/`. `record_provenance.py` records SHA-256
digests and compares them against the canonical `build/` outputs. The
regenerated assembly and dylibs are byte-identical to both the canonical build
and the archived 009I.5A.3 build
(`evidence/native-build/native-build-manifest.json`).

## Environment

```sh
export TERM=xterm-256color
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export FORTHBRAIN_LIBDIR="$PWD/build/tmp/009i5a4/build"
export XDG_CACHE_HOME="$PWD/build/tmp/009i5a4/build/gforth-cache"
sh tools/cli/ensure-gforth-libcc.sh
export REVIEW_MODEL=/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
```

## Probe A — model-free worker slices and qualification (C1, C2, C5)

```sh
gforth-fast experiments/009i5a4-final-contract-verification/probes/probe-a-slices-qualification.fs
```

42 assertions, 0 failures, exit status 0. Uses the real production dispatch
entry points (`pool-gemm-q8_0`, `pool-gemm-f16`, `pool-gemm-bf16`,
`pool-gemv-q8_0` via `pool-gemm-q8_0` at B=1) with sentinel kernels on all
three families. Log: `evidence/logs/probe-a.log`.

## Probe B — production path, binding diagnostics and numerical parity

```sh
export PROBE_OUT="$PWD/build/tmp/009i5a4/captures"
mkdir -p "$PROBE_OUT"
gforth-fast experiments/009i5a4-final-contract-verification/probes/probe-b-production-path.fs
```

Exercises `fb-generate-tokens` on the real 0.8B model at effective batch 8,
writes seven full 993,280-byte logit vectors, and asserts B2 diagnostics, B1
fallback and every C5 boundary. Log: `evidence/logs/probe-b.log`.

## Probe C — persistent-state safety

One process per case and order:

```sh
for c in unchanged incompatible gap-batchcapable gap-qualify gap-forwarder; do
  for o in incremental fresh; do
    export TEST_STATE_CASE=$c TEST_STATE_ORDER=$o
    export TEST_LOGITS="$PWD/build/tmp/009i5a4/captures/state-$c-$o.bin"
    timeout 300 gforth-fast \
      experiments/009i5a4-final-contract-verification/probes/probe-c-persistent-state.fs
  done
done
```

Ten runs, all `009I5A4_PROBE_C_OK`. Log: `evidence/logs/probe-c.log`.

## Post-processing

```sh
python3 - <<'PY'   # see evidence/logit-comparison.json and evidence/state-comparison.json
PY
python3 experiments/009i5a4-final-contract-verification/evidence/verify_archive_integrity.py
```

`verify_archive_integrity.py` re-checks every historical tracked experiment
file, the production diff, the R002 worktree and both recovery drafts by raw
bytes. Its output is `evidence/archive-integrity-raw.json`.

## Notes

- Gforth 1.0.2 leaves a data-stack residue on some multi-operand boolean
  expressions in probe A. This reproduces with no production code loaded
  (reproducible with no production code loaded; the scratch script is disposable), so probe A asserts its end state on the
  production-relevant cells (`pool-busy`, `pool-row-plan-active`,
  `pool-active`, `contract-gate-fail-code`, `contract-qualification-count`)
  rather than on `depth 0=`.
- Probe A's sentinels deliberately avoid shared arrays: they mark the output
  buffer with a per-slice byte and bump atomic violation counters, so the
  threaded path is race-free and the controller can reconstruct the exact
  partition that the workers consumed.
