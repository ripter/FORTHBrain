# Experiment 006 — Investigation Log

Chronological log of discoveries, bugs caught by tests, root-cause analyses, and profiling findings.

## 1. Real Model Inspection Caught `Q4_1` `ffn_down` Weights
- Inspecting all `272` tensors of `SmolLM2-135M-Instruct-Q4_0.gguf` revealed that `blk.0.ffn_down.weight`, `blk.1.ffn_down.weight`, and `blk.10.ffn_down.weight` use **`Q4_1`** (`type = 3`, `20 B/block`, `d` + `m` + unsigned nibbles) rather than `Q4_0`.
- Implemented portable Forth `quantize-f32>q8_1-scalar` and `gemv-q4_1-q8_1-scalar` operating directly on mapped `Q4_1` bytes with zero weight conversion/dequantization.

## 2. Quantizer Rounding Mode & FP32 Intermediate Precision Discovery
- Initial `tests/oracle_transformer_block.py` used `round_half_away_from_zero` (matching `quantize_row_q8_0_ref`), yielding `2.16e-3` discrepancy vs pinned `llama.cpp` on `blk.0 q_proj`.
- Root cause: ARM64 `libggml-cpu.dylib` runs NEON `quantize_row_q8_0` (`vcvtnq_s32_f32`, round-half-to-even). Switching to round-half-to-even (`np.rint` / Gforth `fround`) immediately collapsed `blk.0 q_proj` discrepancy from `2.16e-3` to **`9.54e-7`** (1 FP32 ULP)!
- Similarly, initial Forth `quantize-f32>q8_0-scalar` computed `d = amax / 127` and `x * (1/d)` in binary64, causing a 1-LSB tie flip on `blk.0` (`block_out rel_rms = 2.71e-3`). Adding a 2-word binary32 rounding step `>f32` (`sf! sf@`) matched GGML's FP32 quantizer arithmetic bit-for-bit and dropped `blk.0` vs Python oracle across all 14 stages from `2.71e-3` straight down to **`8.29e-9`** (`ffn_down = 0.000e+00` bit-exact!).

## 3. Bugs Caught Immediately During Development
- **`fsincos` stack order in `rope-norm-f32`**: verified via 1-second Gforth probe that `fsincos` returns `( F: -- sin cos )`, fixing `{ F: s F: c }` before running tests.
- **Missing `m` before `fmax` in `softmax-f32`**: caught immediately via `gforth` backtrace (`src/nn-ops.fs:62: fmax`), fixed by pushing `m` before `x[i]`.
- **Nested loop index clarity in `causal-gqa-attn-f32`**: replaced 3-deep `i/j/k` indexing with explicit locals `{ h }`, `{ t }` for readability and safety.
- **Stray `swap` after `0e` in `bench/run-block-bench.py`'s `obs` helper**: `0e` pushes onto the FP stack, not the data stack; removing `swap` fixed the benchmark script immediately.

## 4. Per-Operation Profiling Results (Guided Optimization Priorities)
- **`blk.15` (`Q4_0` everywhere, `seq=1, 1T`)**: **`119.6 µs`** total (`0.120 ms`/block!). Top costs: `gate_up_proj` `28.2%` (`32.1 µs`), portable `act_quantize` `21.2%` (`24.2 µs` — `50×` slower than GGML NEON `quantize_row_q8_0`), `down_proj` `14.5%` (`16.5 µs`), `qkv_proj` `9.0%` (`10.3 µs`), `swiglu` `7.8%` (`8.9 µs`).
- **`blk.15` (`seq=32, 1T`)**: `6.18 ms` total; quadratic portable `causal_gqa_attn` rises from `3.2%` (`seq=1`) to **`35.7%`** (`2.17 ms` at `seq=32`).
- **`blk.0` (`Q4_1` `ffn_down`, `seq=1, 1T`)**: **`1.38 ms`** total — **`93.0%` (`1.34 ms`)** spent in portable scalar `gemv-q4_1-q8_1-scalar` (vs `16.5 µs` for native NEON `Q4_0` `down_proj` on `blk.15`!).
- **Worker-count scaling on small `SmolLM2-135M`**: at `seq = 1`, `T = 1` (`119.6 µs`) is fastest (`T = 2/4/8`: `137 / 156 / 259 µs`) because tiny `6–16 µs` projections sit below multi-thread barrier crossover. At `seq = 8..32`, `T = 2..4` speeds up `blk.15` by `1.15×–1.27×` (`6.18 ms → 4.88 ms`), while `T = 8` regresses (`9.08 ms`).
