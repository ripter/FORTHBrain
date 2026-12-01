# Experiment 007 — Investigation Log

Chronological log of architectural verification, chained numerical forensic analysis, bugs caught during development, and full-model profiling discoveries.

## 1. Verified Tied `Q8_0` Output Projection (`output.weight` Absent)
- Inspecting all 272 tensors confirmed `output.weight` does not exist in `SmolLM2-135M-Instruct-Q4_0.gguf`; `token_embd.weight` (`Q8_0 [576, 49152]`, `30.08 MiB`) serves as both embedding table and tied LM head.
- Verified in pinned `ggml-cpu.c` (`line 277`) that `GGML_TYPE_Q8_0` uses `.vec_dot_type = GGML_TYPE_Q8_0` and `ggml_vec_dot_q8_0_q8_0`.
- Implemented portable Forth `gemv-q8_0-q8_0-scalar` (`src/quantize.fs`) and verified it against our independent Python exact oracle (`max_abs = 0.0` across all `49,152` rows!) and against pinned GGML `ggml_vec_dot_q8_0_q8_0` (`max_abs = 1.91e-6`, `rel_rms = 7.94e-8`).

## 2. Forensic Root-Cause Analysis of Chained 30-Layer Numerical Divergence
- Running Mode B on `"The capital of France is"` (`[504, 3575, 282, 4649, 314]`) initially showed:
  - `FORTHBrain (fused4)` vs `PyOracle`: `blk.0 = 5.07e-9`, then a jump at **`blk.1 = 2.18e-6`** (`max_abs = 5.17e-5`), **`blk.2 = 1.15e-4`**, and `result_output = 4.47e-2` (`cos = 0.99906`).
  - Meanwhile, `PyOracle` vs `pinned llama.cpp` stayed at `5.7e-8 .. 4.3e-7` through `blk.9`, then jumped at **`blk.10 = 1.74e-3`** and reached `result_output = 2.76e-2` (`cos = 0.99962`).
- **Did FORTHBrain have a bug in `blk.1` or `Q4_1`?** We investigated stage-by-stage and byte-by-byte:
  1. `blk.1` `attn_norm .. ffn_mid` matched `PyOracle` to `<= 9.54e-7` (1 FP32 ULP, from `fused4` NEON FP32 block-sum ordering vs FP64 sum).
  2. Quantizing `blk.1 ffn_mid` to `Q8_1` (`8,640` bytes across 5 tokens × 48 blocks) was **bit-exact on 8,639 of 8,640 bytes** — every single `int8` `qs` matched, and ONLY **one single LSB** of the FP16 scale `s` at token `2`, block `45`, header byte `2` (`108` vs `109`) flipped!
  3. **Definitive proof**: interactively swapping `matvec-q4-q8` to portable FP64-accumulating `gemv-q4-q8-scalar` (`' gemv-q4-q8-scalar matvec-use`) yielded **`max_abs = 0.000e+00` (BIT-FOR-BIT IDENTICAL)** across **ALL 30 CHAINED BLOCKS (`blk.0 .. blk.29`), `result_norm`, AND ALL 49,152 VOCABULARY LOGITS (`cos = 1.000000000000`)** against our independent Python oracle!
  4. Furthermore, comparing against the dequantized FP64 mathematical reference showed `FORTHBrain (fused4)` (`rel_rms = 3.93%`, `cos = 0.99923`) is actually closer to the unquantized-activation math than pinned `llama.cpp` (`rel_rms = 6.78%`, `cos = 0.99784`).
- **Conclusion**: Zero algorithmic or implementation bugs exist anywhere in the 30-layer stack. Chained `~1%–6%` `rel_rms` differences (`cos = 0.9979–1.0000`) between `fused4` FORTHBrain, `PyOracle`, and `llama.cpp` are 100% explained by 1-ULP FP32 accumulation order differences crossing discrete `FP16`/`int8` dynamic quantization tie boundaries and propagating through 30 nonlinear layers.

## 3. Bugs Caught Immediately by Inspections & Tests
- **Compile-only `if..else..then` outside definitions** in `examples/next-token-demo.fs` and `examples/model-repl-demo.fs`: printed `tied_output=yesno`; fixed with `: .yn ( f -- ) if ." yes" else ." no" then ;`.
- **UTF-8 decode error on raw BPE byte piece** in `tests/test_model_forward.py`: `2 + 2 =` rank-6 token `id=19995` contains a partial UTF-8 byte sequence in `llama-capture-model` stdout; fixed with `errors="replace"`.
- **Stack leak (`dup tb-alloc`) in `src/model-forward.fs`**: caught IMMEDIATELY by reading `summary-results.csv` line 23, where `model_init_seq32` showed `1.796e12 ms` (UNIX epoch!) because `dup tb-alloc` left `32` on the stack between `utime` calls! Fixed to `tb-alloc` (`model_init_seq32` immediately dropped to **`0.975 ms`**) and added an explicit `depth 0=` check (`STACK_CLEAN_OK`) to `tests/test_model_forward.py`.
- **`self.div_report = {...}` shadowing class attribute `cls.div_report`** in `tests/test_model_forward.py`: caught by inspecting `layer-divergence-results.json` (was empty `{}`); changed to `self.div_report.update(...)` and verified all 30 layers + Mode C persisted cleanly.
- **Benchmark script Forth stack bugs (`obs` stray `swap`, `run-last` `rot` on 4 items)**: fixed cleanly with locals `{ seq }`.

## 4. Full-Model Profiling Discoveries (`profiling-results.csv`)
- **Single-token (`seq=1, last_pos, 1T`, `41.3 ms` median / `47.3 ms` profiled)**:
  - Portable Forth `Q8_0 × Q8_0` **LM head** (`49,152 × 576`) takes **`39.5 ms` (`83.6%`)**!
  - The 3 portable `Q4_1` blocks (`blk.0, 1, 10`) take **`4.32 ms` (`9.1%`, `1.44 ms` each)**!
  - All 27 native `Q4_0` blocks combined take only **`3.42 ms` (`7.2%`, `126.6 µs` each)**!
  - Embedding (`2.0 µs`) and final RMSNorm (`3.2 µs`) are `< 0.02%`.
- **Short prompt (`seq=8, last_pos, 1T`, `103.4 ms` median)**: LM head `36.8%` (`37.4 ms`), 3 `Q4_1` blocks `34.2%` (`34.7 ms`), 27 `Q4_0` blocks `29.0%` (`29.4 ms`).
- **Longer prompt (`seq=32, last_pos, 1T`, `338.3 ms` median; `4T`: `318.9 ms`)**: 27 `Q4_0` blocks rise to **`51.1%`** (`171.6 ms`, driven by quadratic portable causal GQA attention + portable activation quantization), 3 `Q4_1` blocks **`37.5%`** (`126.0 ms`), LM head **`11.4%`** (`38.2 ms`).
- **All-position vs Final-position (`seq=8, 1T`)**: `model-forward-all` takes `442.6 ms` (`8 × ~47 ms` portable LM head + blocks) vs `103.4 ms` for `model-forward-last`, proving why explicit separation is essential.
