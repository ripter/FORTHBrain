# Experiment 002 — Investigation Log

Chronological record of design decisions, failed attempts, bugs caught by the independent oracle, and microarchitectural A/B tests.

## 1. Gforth `libcc` Directive Syntax (`\c` vs `c`)
- **Failure**: Initial `src/arm64/bind-q4_0-q8_0.fs` omitted the backslash on `c #include ...` (copying a line from `src/arm64/bind.fs` where a literal backslash had been missing). Gforth rejected `c` as an undefined word.
- **Fix**: Used the documented Gforth `libcc.fs` word `\c` in `src/arm64/bind-q4_0-q8_0.fs`. Verified clean compilation and loading under both `gforth` and `gforth-fast`. Did not modify Experiment 001's `src/arm64/bind.fs`.

## 2. Optimized Forth Stack-Rotation Bug Caught by Block Integer Unit Test
- **Failure**: Initial `q4-q8-step` in `src/q4_0-q8_0.fs` had stack `( acc xq ylo yhi )` and executed `>r rot r> + -rot`, intending to add the per-byte integer product into `acc`. Because `rot` only rotates the top three cells `( xq ylo yhi )`, `acc` remained untouched at depth 3 (returning `0` on `manual_lo_minus1_hi_plus1`), while the product corrupted `xq`.
- **Catch**: Caught immediately on the first run of `test_02_exact_integer_block_dots` (0.2s) before any timing.
- **Fix**: Replaced the stack-juggling helper with a cleanly unrolled 16-byte block body using three Gforth locals `{ xq ylo yhi }` and keeping `acc` on top of the data stack. This also eliminated all inner-loop branch and pointer-update overhead, yielding a 1.60×–1.69× speedup over portable `dot-q4-q8`.

## 3. Portable Forth Extra `swap` Bug Caught by Multi-Fixture Test
- **Failure**: In `dot-q4-q8`, after `2dup q4-q8-block-idot s>f` left `( xb yb )` on the data stack, `u16@ f16>f` consumed `yb` leaving only `( xb )`. A stray `swap` before the second `u16@ f16>f` swapped `xb` with whatever sat beneath it on the stack, passing `manual_exact_single_block` by coincidence (wait: reading a stale address) and immediately failing `all_16_nibbles_lo_and_hi` (`got=340.0` vs `ref=680.0`).
- **Catch**: Caught immediately by `test_03_all_finite_fixtures_and_quantization_error`.
- **Fix**: Removed the stray `swap`. All 45 fixtures (405 candidate checks) then passed with `0.0` error on every FP64 Forth check.

## 4. Intra-Block Cancellation Conditioning Scale in Benchmark-Buffer Validator
- **Failure**: On the first full benchmark-buffer validation run, `n = 32` rotating (`4,096` distinct pairs) reported `76` failures exclusively on `c-neon` and `forth-neon` (38 identical pairs each; e.g., pair 382: `oracle_ref = -0.00444677`, `candidate = -0.00444698`, `abs_error = 2.09e-7`, reported `bound = 1.06e-8`).
- **Root-cause diagnosis**: The kernels were **not** buggy. `bench/run-q4_0-q8_0.py` had called `fp32_error_bound(nb, sum_abs_blocks)` without passing `sum_abs_elems`. For a 1-block vector whose 4 `sdot` lanes nearly cancelled (`sumi = -2`, while individual lanes had magnitude ~`400`, scaled to ~`±0.9`), `sum_abs_blocks = |-0.00445|` hid the true `~3.1` intermediate magnitude inside the block, producing a bound (`1.06e-8`) 10× smaller than 1 FP32 ULP (`~1.2e-7`) of the intermediate lane values. Meanwhile `ggml-cpu` passed at `n = 32` only because its `nb = 1` tail sums all 4 lanes in `int32` (`addv.4s`) before scaling.
- **Fix**: Updated `dot_block_and_abs_np` to compute the exact elementwise Higham conditioning scale `sum_abs_elems = sum |x_i y_i|` (matching Experiment 001's `sum|xy|`) alongside `sum_abs_blocks`, and passed both to `fp32_error_bound` / `fp64_error_bound`. No tolerance constant was loosened. Subsequent validation of all `52,362` distinct pairs (`314,172` native checks) passed with `0` failures and maximum `err/bound = 0.0302`.

## 5. Microarchitectural A/B Test 1: Batched Vector FP16 Scales (`ldurh` + `ins` + `fcvtl` + `fmul.4s`) — Rejected
- **Hypothesis**: Packing four FP16 scales into `v22.4h` and `v23.4h` and executing two `fcvtl.4s` + one `fmul.4s` might reduce SIMD instruction count compared to 8 scalar `fcvt s, h` + 4 scalar `fmul s`.
- **Measured result (warm median)**:
  - `n = 1024`: `31.26 ns` vs `24.16 ns` (baseline scalar `fcvt`) -> **29% slower**.
  - `n = 65536`: `2062.0 ns` vs `1502.8 ns` -> **37% slower**.
  - `n = 1048576`: `33.88 µs` vs `24.09 µs` -> **41% slower**.
- **Cause**: On Apple M3 Max, `ins v.h[k], w` transfers across the GPR-to-SIMD domain with narrow throughput and serializes writes into `v22`/`v23`, whereas `ldur h` + `fcvt s, h` + `fmul s` stays entirely inside the FP/SIMD file and executes across all 4 SIMD pipes in parallel.
- **Decision**: Kept direct `ldur h` + `fcvt s, h` + `fmul s` in `src/arm64/generate-q4_0-q8_0.fs`.

## 6. Microarchitectural A/B Test 2: 2-Block Parallel Tail (`nb % 4 >= 2`) — Accepted (in Both Forth and C)
- **Observation**: In the initial 4-block Forth kernel with a 1-block sequential tail loop, `n = 64` (`nb = 2`) measured `3.14 ns` (or `5.37 ns` in the first diagnostic run) vs `c-neon` `2.46 ns` and `ggml-cpu` `2.54 ns` because both tail blocks accumulated sequentially into `v0` with a `fmla.4s` dependency chain.
- **Change**: Added a 2-block parallel tail step (`emit-block-pair` into `v0` and `v1`, then `fadd v0, v0, v1`) before the optional 1-block tail in `src/arm64/generate-q4_0-q8_0.fs`, and added the equivalent 2-block tail to `reference/q4_0-q8_0.c` so the C reference remained equally strong.
- **Measured result**: `n = 64` dropped to `2.13 ns` (Forth) / `2.34 ns` (C NEON); `n = 96` dropped to `2.72 ns` (Forth) / `2.96 ns` (C NEON).

## 7. Non-Finite Scale Semantics (`+Inf` with Partial Zero Lanes)
- **Observed behavior**: On a block with `d_x = +Inf`, `d_y = 1.0`, `q4 = [1,1,1,1, 0, ..., 0]`, `q8 = [1, ..., 1]`:
  - Total `sumi = +4`, so scalar kernels (`scalar-c-f32`, `scalar-c-f64`, `dot-q4-q8`, `dot-q4-q8-opt`, `ggml-generic`) and `ggml-cpu` at `n = 32` (scalar-reduced tail) return `+Inf`.
  - 4-lane SIMD kernels (`forth-neon`, `c-neon`, and `ggml-cpu` inside its 2-block SDOT loop) produce lanes `[4, 0, 0, 0]` and compute `0.0f * +Inf = NaN`, returning `NaN`.
- **Documentation**: Recorded explicitly in `block-format.md` and `correctness-results.json`.

## 8. GGML `ggml_vec_dot_q4_0_q8_0_generic` Auto-Vectorization
- Disassembly of `libggml-cpu.dylib` confirmed that GGML's `_ggml_vec_dot_q4_0_q8_0_generic` was compiled with `-O3` (without `-fno-vectorize`), causing Clang to auto-vectorize it using `ushll.8h`, `usra.8h`, `smull.8h`, and `saddl.4s` (~4.7× faster than our explicitly unvectorized `scalar-c-f32`, yet ~2.5× slower than explicit `sdot.4s`).
