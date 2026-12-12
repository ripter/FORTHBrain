# 009I.5C.R — Reproduction Instructions

All probes in `probes/` were run on an Apple M3 Max (12 P-cores + 4 E-cores),
AC power, with no concurrent owner compute load.

## Environment

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/tmp/009i5cr/gforth-cache"
export OPENBLAS_NUM_THREADS=1
export TERM=xterm-256color
mkdir -p "$XDG_CACHE_HOME"
```

The probes use `require ../../../forthbrain.fs`, which resolves relative to the
probe file's own directory, so they run from the repository root:

```sh
gforth-fast experiments/009i5cr-batched-gemm-verification/probes/<probe>.fs
```

## Probes

| Probe | Purpose | Expected result | Log |
|---|---|---|---|
| `env-probe.fs` | Post-reboot environment availability | `ENV_RESULT status=PASS` | `logs/env-probe.log` |
| `num-probe.fs` | Independent numerical contract verification (8,496 cases) | `V_SUMMARY ... fails=0 ... status=PASS` | `logs/num-probe.log` |
| `num-probe.fs` with `INJECT=1` | Negative self-test: guard canary corruption | `rc=1`, `guard_bad=1`, `status=FAIL` | `logs/num-probe-inject1.log` |
| `num-probe.fs` with `INJECT=2` | Negative self-test: 1-ULP output corruption | `rc=1`, `bytes_differ=1`, `status=FAIL` | `logs/num-probe-inject2.log` |
| `hazard-probe.fs` | Guard-necessity: direct raw-kernel calls outside the dispatcher | `K>16384` → 56 differing bytes; dispatcher → 0 | `logs/hazard-probe.log` |
| `state-probe.fs` | Independent persistent-state / lifecycle verification (10 cases) | `ST_SUMMARY cases=10 fails=0 status=PASS` | `logs/state-probe.log` |
| `prod-08b.fs` | Bounded 0.8B production prefill comparison + LM head | `P8_RUN ... pre_diff=0 dec_diff=0` | `logs/prod-08b.log` |
| `cost-probe.fs` | Per-shape production kernel costs at 27B and 0.8B shapes | `COST ...` lines, `COST_END` | `logs/cost-probe.log` |
| `lmhead-probe.fs` | 27B BF16 LM head cost | `LMHEAD ...`, `LMHEAD_DONE` | `logs/lmhead.log` |
| `gemm-share-08b.fs` | **Failed attempt** — in-production GEMM time share via contract timing proxies | invocation counts only; per-call `utime` delta returned zero | `logs/gemm-share-08b.log` |

## Python helpers

```sh
# GGUF header-only tensor inventory (no tensor data is read)
python3 experiments/009i5cr-batched-gemm-verification/probes/gguf_inventory.py \
  /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  build/tmp/009i5cr/data/inv-27b.json

# Bottom-up prefill cost model and Amdahl projections
python3 experiments/009i5cr-batched-gemm-verification/probes/prefill_model.py
```

`prefill_model.py` writes `build/tmp/009i5cr/data/prefill-profile-model.json`; the
archived copy is `data/prefill-profile-model.json`.

## Focused regression

```sh
PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH" \
FORTHBRAIN_LIBDIR="$PWD/build" \
XDG_CACHE_HOME="$PWD/build/tmp/009i5cr/gforth-cache" \
OPENBLAS_NUM_THREADS=1 TERM=xterm-256color \
python3 -m unittest -v \
  tests.test_009i5c_batched_gemm \
  tests.test_009i5b_acceptance \
  tests.test_009i5a_acceptance \
  tests.test_server_compat_010c1 \
  tests.test_dynamic_context_010c2
```

## Host-resource note

The 27B model was **not** loaded during this assignment. An owner-operated
`llama-server` held ~54 GB resident, and loading a 31.46 GB model would have risked
material interference with the owner's workload. The 27B-shaped measurements in
`cost-probe.fs` and `lmhead-probe.fs` use synthetic buffers at the exact GGUF
tensor shapes; the largest single allocation is 2.54 GB (the BF16 LM head).
