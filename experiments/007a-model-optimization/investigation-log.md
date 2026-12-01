# Experiment 007A — Investigation Log

Chronological log of engineering decisions, assembly/ABI catches, staged profiling discoveries, and regression findings.

## 1. Reusing Existing Worker Pool via `pool-gemv-ex`
- Instead of duplicating Experiment 003A's threading infrastructure for `Q8_0` and `Q4_1`, a 10-line helper `pool-gemv-ex ( W x y M K blk-bytes kernel-xt -- )` in `src/parallel-gemv-q4_0-q8_0.fs` parameterizes block byte stride (`18`, `20`, `34`) and worker kernel XT while keeping `pool-gemv`, `pool-busy` CAS, `?matvec-quiescent`, and `partition-align4` completely intact.
- On `token_embd.weight` (`49,152 × 576`, `30.08 MiB`), `pool-gemv-q8_0` scaled cleanly from `449.8 µs` (`1T`) → `232.1 µs` (`2T`) → `216.6 µs` (`4T`) → `178.1 µs` (`8T`) → **`151.4 µs` (`12T`, `198.6 GB/s`)**, outperforming pinned GGML `ggml_mul_mat 8T` (`161.9 µs`)!

## 2. Fusion Factor Findings (`fused2` vs `fused4`)
- As warned in Section 8, 4-row fusion is NOT universally optimal:
  - On large streaming `Q8_0` matrices (`49,152 × 576` = `30.08 MiB` and `4096 × 4096` = `17.8 MiB`), **`fused2` (`446.5 µs` / `301.1 µs`) beats `fused4` (`450.1 µs` / `311.6 µs`)** because `fused2` uses 4 independent vector accumulators (`v0..v3` across 2 rows × 2 blocks) while halving concurrent DRAM read streams.
  - On cache-resident matrices (`576 × 576` `Q8_0`: `5.18 µs` vs `5.54 µs`; `1536 × 576` `Q8_0`: `13.87 µs` vs `14.66 µs`; `576 × 1536` `Q4_1`: `19.83 µs` vs `20.66 µs`), **`fused4` edges out `fused2` by `4%–6%`**.
- Both `fused2` and `fused4` outperform pinned GGML `vecdot` and `ggml_mul_mat` at `1T` on every tested shape.

## 3. Issues Caught & Resolved Cleanly During Implementation
- **Duplicate local assembly labels (`Lf2_red`, `Lf4_red`)**: calling `emit-q8-1row-loop` with the same prefix `Lf2`/`Lf4` collided with the fused loop's `_red` label; resolved by passing distinct tail prefixes `Lf2t`/`Lf4t`.
- **`\c` vs `c` and typo (`_forth_` vs `-forth-`) in libcc binding files**: caught immediately on first load; fixed cleanly so all symbols compile and prewarm cleanly on main thread.
- **Experiment 007 test script (`tests/test_model_forward.py`) portable-mode assumption**: running `test_model_forward.py` after switching `model-forward.fs` defaults to `model-use-native` caught two important things: (1) its `scalar_fp64` subtests previously toggled only `matvec-q4-q8` and needed `model-use-portable` to also revert `op-matvec-q4_1` / `op-matvec-q8_0`, and (2) its `tearDownClass` unconditionally rewrote `experiments/007-model-forward/*.json`. We immediately restored `experiments/007-model-forward/` via `git checkout`, updated `test_model_forward.py` to use `model-use-portable` and guard archive writes behind `FORTHBRAIN_UPDATE_007=1`, and verified all earlier archives (`001`–`007`) remain SHA256-identical!

## 4. Unexpectedly Positive Full-Model Numerical Result
- Switching `op-matvec-q4_1` (`blk.0, 1, 10`) from portable FP64 accumulation to native NEON FP32 accumulation (`gemv-q4_1-q8_1-forth-fused2`) **improved** agreement with pinned `llama.cpp` from **`10/11` to `11/11` exact Top-1 token matches** (`seq3_the_capital_of` now matches `4649 [ĠFrance]`; `seq5_france_capital` cosine improved `0.99892 → 0.99969`; `seq5_math_2plus2` cosine improved `0.99789 → 0.99993`) because both FORTHBrain and `llama.cpp` now use FP32 block accumulation on `Q4_1` as well as `Q4_0`. Meanwhile, `model-use-portable` still reproduces the FP64 Python oracle **`max_abs = 0.0` (bit-for-bit)**!

## 5. Worker-Count & Scheduling Discovery (Hybrid `par_lmhead` vs `par_all`)
- At `seq = 1`, `Stage3_4T_LMHead` (`3.155 ms`, 1T blocks + 4T parallel LM head) beats BOTH `1T` (`3.573 ms`) AND `4T_All` (`4.088 ms`) AND even beats `1T` pinned `llama.cpp` (`3.312 ms`)!
- At `seq = 8` and `seq = 32`, `Stage3_4T_All` (`19.46 ms` / `100.06 ms` stage, `105.14 ms` sweep) wins decisively over `1T` (`27.38 ms` / `159.20 ms`) and `4T_LMHead` (`26.52 ms` / `145.70 ms`), while `8T` and `12T` `par_all` regress due to barrier overhead on small per-token block projections.
- At `seq = 32, 4T_All`, **portable Forth quadratic `causal_gqa_attn` (`53.9 ms`, `52.1%`)** and **`swiglu` (`12.4 ms`, `12.0%`)** are now the dominant remaining bottlenecks, alongside token-by-token GEMV vs `llama.cpp`'s batched multi-token GEMM (`13.62 ms`).
