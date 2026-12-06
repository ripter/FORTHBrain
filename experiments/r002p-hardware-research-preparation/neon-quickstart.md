# Neon Quick-Start — R002.P

Exact commands for the overnight research session. The primary target is
**BF16/FP16 projection acceleration on Apple M3 Max preserving binary64
accumulation contracts**; the fallback is **Q8_0 GEMV acceleration with SMMLA
evaluation**.

## 0. Environment (every shell)

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1
```

## 1. Establish the baseline

```sh
# stability gates first (mandatory)
python3 -m unittest -v tests.test_pool_safety_009i4r3
python3 -m unittest -v \
  tests.test_performance_009i4a.TestPerformance009I4A.test_04_target_27b_scratch_and_1w_vs_10w_bit_identity
gforth-fast build/r002s-stability-probe.fs

# baseline complete-model (10 workers, batch 8)
gforth-fast experiments/r002s-m3-max-optimization-spike/tools/bench-27b-decode.fs
gforth-fast experiments/r002s-m3-max-optimization-spike/tools/bench-08b-decode.fs
```

## 2. Build an experimental kernel

Copy the harness working set into your worktree build dir:

```sh
mkdir -p build/r002p
cp experiments/r002p-hardware-research-preparation/tools/r002p-common.fs build/r002p/
cp experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs build/r002p/
```

Write your kernel as a new Forth file, e.g. `build/r002p/my-bf16-kernel.fs`:

```forth
\ Experimental BF16 GEMV. Contract ( W u16 x f32 y f32 M K -- ).
\ You may emit native ARM64 assembly via the src/arm64 generator pattern and
\ bind it with your own c-library block, or write portable Forth for a first
\ correctness check.
: my-gemv-bf16 ( W x y M K -- ) ... ;
' my-gemv-bf16 s" my.bf16.gemv" 0 r002p-register
```

## 3. Register / select it

No production file changes. Selection is by environment:

```sh
FB_R002P_KERNEL_FILE=$PWD/build/r002p/my-bf16-kernel.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=my.bf16.gemv FB_R002P_GATE=byte \
gforth-fast build/r002p/r002p-harness.fs
```

## 4. Compare against the incumbent

The harness runs 19 cases (real dims, tail dims, special values, GEMM
B∈{1,2,4,8}, nw∈{1,8}) and prints PASS/FAIL per case with `bytes_differ`,
`maxabs`, `nan`, median times, and bandwidth. See `USAGE.md` §4–5.

- **Byte gate** (`GATE=byte`): PASS requires `bytes_differ=0`. This is the
  established fused2 contract — required wherever the model signature expects
  byte identity.
- **Oracle gate** (`GATE=oracle`): PASS requires `maxabs ≤ 1e-5` vs the
  portable binary64 reference. Use when a bounded-difference contract applies.

## 5. Independent numerical validation

- Compare against the portable oracle: `REF=bf16.portable`.
- For 0-byte-diff across worker counts and batch sizes, the existing
  regressions still apply:
  `tests/test_batched_prefill_009i4d.py` (27B zero-byte-diff),
  `tests/gemm-native-009i4d.fs`.
- The deliberately incorrect candidates in
  `tools/r002p-wrong-candidates.fs` demonstrate rejection; never ship them.

## 6. Measure representative matrix shapes / worker configurations

Built into the harness matrix: 4096×1024, 3584×1024, 65×1024, 128×1024,
512×33, 1×1024, 8×128, 128×256 special; GEMM B=2/4/8 at nw=1 and nw=8. For
27B-specific shapes (e.g. bf16 attn_q 12288×5120), edit `run-cases` in a
copy of the driver or call `run-gemv-case`/`run-gemm-case` directly.

## 7. Record experimental results

Every case emits a single `R002P ...` line; collect with `grep '^R002P '`.
Log the environment (FB_R002P_* values, commit hash) and the raw captures
under the experiment's `evidence/`. Commit after every milestone.

## 8. Fallback direction (Q8_0 / SMMLA)

Required prep before the fallback research: a Q8_0 registry entry + activation
fill adapter (harness is format-agnostic) and a small SMMLA packing
microbenchmark (see `benchmark-configurations.md` §2). Do not implement a
production SMMLA kernel in this prep.

## 9. If the harness fails

- A nonzero exit, SIGILL, or an unexpected FAIL is a **failed measurement —
  record it, do not discard it** (native stability policy).
- Re-run the stability gates; if they pass and the failure persists, it is a
  genuine harness/kernel issue — report it with the evidence.
