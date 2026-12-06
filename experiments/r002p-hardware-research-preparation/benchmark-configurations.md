# Representative Benchmark Configurations — R002.P

Predefined configurations for the BF16/FP16 comparison harness and the
fallback Q8_0/SMMLA direction. All assume `FORTHBRAIN_LIBDIR=$PWD/build`,
`XDG_CACHE_HOME=$PWD/build/gforth-cache-009`.

## 1. Primary: BF16 projection kernel comparison

### 1.1 Baseline (incumbent vs itself — byte identity)

```sh
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
```

Expected: 19/19 `R002P PASS`, `bytes_differ=0`, `maxabs=0`
(evidence: `evidence/selfcheck-all-cases.log`).

### 1.2 Experimental kernel vs incumbent

```sh
FB_R002P_KERNEL_FILE=$PWD/build/r002p/my-kernel.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=my.bf16.gemv \
FB_R002P_GATE=byte \
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
```

The harness runs all 19 cases (real dims, tails, specials, GEMM B∈{1,2,4,8},
nw∈{1,8}). For a quick focused pass, run the full harness and inspect only
the GEMV nw=1 lines, or call `run-gemv-case` directly from a small driver
(see the wrong-candidate driver pattern in the REPORT §3 note: demonstration
kernels are single-worker only).

### 1.3 Oracle comparison (bounded-difference contract)

```sh
FB_R002P_REF=bf16.portable FB_R002P_CANDIDATE=bf16.fused2 FB_R002P_GATE=oracle \
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
```

Expected: 18/19 PASS; the nw=8 4096×1024 case differs by 3 bytes,
`maxabs=3.7e-3` (documented tree-order note in REPORT.md §3).

## 2. Fallback: Q8_0 GEMV / SMMLA evaluation

Not implemented in this assignment (see REPORT §5). Required before launching
the fallback research:

1. **SMMLA packing microbenchmark** — measure int8 packing + layout conversion
   cost against SDOT throughput. R002.S already established SMMLA user-space
   availability and single-thread throughput (0.406 ns/instr independent, 4×
   MAC density of SDOT); the missing piece is packing cost.
2. **Q8_0 kernel comparison entry** — extend the registry with
   `gemv-q8_0-q8_0-forth-{rowloop,fused2,fused4}` (kind 0) and
   `gemm-q8_0-q8_0-raw` (kind 1) plus a Q8_0 activation fill; the harness's
   u16-based fill and comparison logic are format-agnostic and would work with
   a small adapter.

## 3. Worker / bandwidth scaling

`nw=1` and `nw=8` are built into the matrix. For the 27B research target the
production worker count is 10; the harness pool accepts any 1..32 worker count
via `run-gemv-case`'s `nw` argument (edit `run-cases` or call directly).

## 4. Stability precondition

Before any timed run in a fresh session, re-run the R002.S gates:
- `python3 -m unittest -v tests.test_pool_safety_009i4r3`
- `python3 -m unittest -v tests.test_performance_009i4a.TestPerformance009I4A.test_04_target_27b_scratch_and_1w_vs_10w_bit_identity`
- `gforth-fast build/r002s-stability-probe.fs`
