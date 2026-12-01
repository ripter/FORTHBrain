# Experiment 007A — Optimization & Benchmarking Methodology

## 1. Disciplined Stage-by-Stage Attribution Protocol

To attribute every millisecond of speedup to an individual change rather than conflating optimizations, Experiment 007A measures six explicit stages on identical input token sequences (`seq in {1, 8, 32}`, `15` uninstrumented samples per configuration):

1. **`Stage0_Exp007_1T`**: Fresh reproduction of Experiment 007 baseline (`Q4_0 fused4`, portable `Q4_1`, portable `Q8_0`, portable `Q8_0/Q8_1` activation quantization).
2. **`Stage1_Q8_only_1T`**: Replaces `op-matvec-q8_0` with Forth-authored ARM64 NEON+SDOT `gemv-q8_0-q8_0-forth-fused2`.
3. **`Stage2_Q8+Q41_1T`**: Additionally replaces `op-matvec-q4_1` with Forth-authored ARM64 NEON+SDOT `gemv-q4_1-q8_1-forth-fused2`.
4. **Reprofiling Gate**: Before implementing Stage 3, Stage 2 was profiled (`profiling-results.csv`), confirming portable activation quantization had risen to **`16.8%` (`720 µs`) at `seq=1`** and **`17.3%` (`5.69 ms`) at `seq=8`** — overwhelmingly justifying Stage 3.
5. **`Stage3_AllNative_1T`**: Additionally replaces `op-quant-q8_0` and `op-quant-q8_1` with Forth-authored ARM64 NEON `quantize-f32>q8_0-forth-neon` and `quantize-f32>q8_1-forth-neon`.
6. **`Stage3_4T_LMHead` & `Stage3_4T_All`**: Applies Experiment 003A's pure-Forth persistent worker pool (`pool-gemv-ex`) either selectively to the `30.08 MiB` tied LM head (`model-parallel-lmhead-on`) or across all GEMV projections (`model-parallel-all-on`).

## 2. Microkernel & Competitor Fairness Rules

- **Identical quantized weight bytes**: all competitors (`Forth NEON`, independent `C NEON+SDOT` compiled with `-O3 -mcpu=native+dotprod -ffp-contract=fast`, pinned `GGML vecdot` loop, and pinned `GGML ggml_mul_mat`) read the exact original `Q8_0` (`token_embd.weight`) and `Q4_1` (`blk.0.ffn_down.weight`) bytes without repacking or requantization.
- **Timing isolation**: microkernels are timed via Experiment 003's measurement shim `libtimer_gemv_q4q8.dylib` (`mach_absolute_time`, observing outputs after every iteration); complete-model timings run with `m-prof-on = 0` and `tb-prof-on = 0`, separated from the profiling pass (`profiling-results.csv`).
- **Independent validation of every timed buffer**: every microkernel shape and competitor output is checked against `tests/oracle_model_forward.py` before timing (`benchmark-buffer-validation.json`, all passed).
- **Comparable `llama.cpp` configuration**: `build/llama-capture-model` runs CPU-only (`n_gpu_layers = 0`), `type_k = type_v = F32`, `flash_attn_type = DISABLED`, uncached full-prompt `llama_decode` (measuring internal decode time excluding model load). Uncached forward latency is explicitly distinguished from cached autoregressive decode throughput.
- **Provenance & Preservation**: all FORTHBrain numerical kernels originate as Forth-generated ARM64 assembly (`src/arm64/generate-{q8_0-q8_0,q4_1-q8_1,quantize}.fs`), verified via `objdump --disassemble` (`native-code-disassembly.txt`). All portable reference words (`model-use-portable`) and all earlier experiment archives (`001`–`007`) remain intact and verified by SHA256 (`environment.json`).
