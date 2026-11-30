# Experiment 006 — Real Transformer Block Execution in Forth (`SmolLM2-135M-Instruct-Q4_0.gguf`)

## 1. Executive Summary

Experiment 006 demonstrates that FORTHBrain executes **complete real Llama-architecture transformer blocks (`blk.0`, `blk.15`, `blk.29`)** of `SmolLM2-135M-Instruct-Q4_0.gguf` directly against its read-only `mmap`'d weights — entirely orchestrated in Forth, with portable Forth `FP32 → Q8_0` / `Q8_1` activation quantization, portable Forth `Q4_1 × Q8_1` GEMV, portable Forth `RMSNorm`, Llama `NORM` RoPE, stable `softmax`, `SwiGLU`, residuals, and multi-token causal GQA self-attention, reusing Experiments 002–005's Forth-authored NEON+SDOT `Q4_0 × Q8_0` GEMV and `mmap` Brain layer.

Key measured outcomes on Apple M3 Max (`gforth 1.0.2 arm64`, AC power, zero thermal throttling):

1. **Exact Primitive & Intermediate Agreement**:
   - Portable Forth `quantize-f32>q8_0-scalar` matches pinned ARM64 GGML NEON `quantize_row_q8_0` **bit-for-bit** across all test blocks (including zero blocks and `.5` tie boundaries).
   - Across **all 15 intermediate stages** (`attn_norm` through `block_out`), **all sequence lengths (`1, 2, 3, 8, 16, 32`)**, **nonzero `pos0 = 5`**, and **three real blocks (`blk.0` [Q4_1 down], `blk.15`, `blk.29`)**, FORTHBrain agrees with our independent execution-matched Python oracle to **`worst rel_to_max <= 2.31e-7`** and **`worst rel_rms <= 1.34e-7`** (`blk.0 block_out rel_rms = 6.17e-9..8.48e-9`).
2. **Direct Validation Against Actual Pinned `llama.cpp` (`cb_eval`, commit `fe14cad5`)**:
   - On real token sequences `[1, 450, 338, 263]` (`seq=4`) and `[1, 450, 338, 263, 198, 279, 892, 311]` (`seq=8`), under both `1T` and `4T` parallel workers:
     - **`blk.15`**: `rel_to_max = 2.90e-10`, `rel_rms = 5.92e-10` (`seq=4`) / `7.39e-10` (`seq=8`)!
     - **`blk.29`**: `rel_to_max = 1.88e-8`, `rel_rms = 4.37e-8` (`seq=4`) / `5.24e-8` (`seq=8`)!
     - **`blk.0`**: `rel_to_max = 3.68e-3`, `rel_rms = 6.44e-3` (`seq=4`) / `6.40e-3` (`seq=8`) — completely traced to a single `1.19e-7` (1 FP32 ULP) difference between FP64 and FP32 `RMSNorm` crossing one discrete `Q8_0` tie boundary (see [reference-methodology.md](reference-methodology.md)).
   - Strict causal masking proved: mutating future token `t=4` leaves outputs `t=0..3` **bit-identical**.
3. **Zero-Restart Interactive Block Programmability**:
   - Replacing `op-silu-mul` live inside a single Gforth session with `scaled-silu-mul` (`0.5×` FFN middle activation) shifts `blk.0` output by `max_abs = 20.12` (matching our independent Python prediction to `rel_rms = 9.42e-9`), and restoring `silu-mul-f32` reproduces the baseline output **bit-for-bit** ([repl-transcript.txt](repl-transcript.txt)).
4. **Honest Block Performance & Bottleneck Profile**:
   - **`blk.15` (pure `Q4_0`, representative of 27/30 blocks)**: **`119.6 µs`** (`0.120 ms`) at `seq=1, 1T`; **`4.88 ms`** (`152.6 µs/token`) at `seq=32, 4T` (`1.27×` over `1T`).
   - **`blk.0` (`Q4_1` `ffn_down`, 3/30 blocks)**: **`1.38 ms`** at `seq=1, 1T` — **`93.0%` (`1.34 ms`)** spent in portable scalar `gemv-q4_1-q8_1-scalar`, pinpointing the #1 optimization target for Experiment 007.
   - Reusable scratch memory: **`1,255,232` B (`1.20 MiB`)** for `max_seq = 32` (`315,104` B for `max_seq = 8`); `tb-alloc + tb-free` takes `2.0 µs`.
5. **Reproducibility & Preservation**: All 4 unit test suites pass; all earlier experiment archive checksums (`001`–`005`) are verified unchanged (`environment.json`).

---

## 2. Implementation Architecture & Provenance

| File | Role | Language / Provenance |
|---|---|---|
| `src/quantize.fs` | IEEE `f>f16`, `quantize-f32>q8_0-scalar`, `quantize-f32>q8_1-scalar`, `dequant-q8_0-row`, `dot-q4_1-q8_1`, `gemv-q4_1-q8_1-scalar`, `Defer` `op-quant-q8_0`, `op-quant-q8_1`, `op-matvec-q4_1` | 100% portable Forth |
| `src/nn-ops.fs` | `rms-norm-f32`, `rope-norm-f32` (Llama NORM), `softmax-f32`, `silu-mul-f32`, `vec-add-f32`, `causal-gqa-attn-f32`, `Defer` `op-rmsnorm`, `op-rope`, `op-silu-mul`, `op-attn` | 100% portable Forth |
| `src/transformer-block.fs` | `tb-alloc`, `tb-free`, `brain-embed-tokens`, `transformer-block-forward`, `Defer op-transformer-block`, inspectable intermediate buffers, off-by-default per-stage profiling | 100% portable Forth orchestrating Exp 002–005 Forth-authored GEMV & `mmap` Brain |
| `reference/llama-capture-block.c` | Independent `llama.cpp` `cb_eval` intermediate capture driver (`build/llama-capture-block`, zero edits to pinned `llama.cpp`) | Independent C validation competitor only |
| `tests/oracle_transformer_block.py` | Independent execution-matched quantized + dequantized FP64 Python oracle | Independent Python validation only |
| `tests/test_transformer_block.py` | Independent correctness, intermediate, `llama.cpp`, safety & intervention test suite | Python `unittest` |
| `examples/block-repl-demo.fs` | Runnable interactive single-session REPL demonstration | Forth script |
| `bench/run-block-bench.py` | 15-sample latency, scaling, standalone quantizer, and per-stage profiler harness | Python orchestration |

No C/GGML/Accelerate numerical kernels are wrapped as Forth kernels; `libllama.dylib` and `libggml-cpu.dylib` are used exclusively as independent validation and benchmark baselines.

---

## 3. Numerical Correctness & Validation Results

### 3.1 Primitive Validation (`numerical-correctness-results.json`)

| Primitive | Test Coverage | Max Abs Error | Rel RMS | Status |
|---|---|---:|---:|:---:|
| `f>f16` | 175 cases (normals, subnormals, `.5` ties, overflow, underflow, `±0`, `±Inf`, `NaN`) | **0 (bit-exact)** | **0.0** | PASS |
| `quantize-f32>q8_0` & `q8_1` | 6 blocks (zero, neg, normal, large, small, exact `.5` ties) vs ARM64 GGML NEON & Python | **0 (bit-exact)** | **0.0** | PASS |
| `gemv-q4_1-q8_1` | Real `blk.0.ffn_down.weight` (`576 × 1536`) | **`0.0`** | **`0.0`** | PASS |
| `rms-norm-f32` | `n = 576, eps = 1e-5` | **`0.0`** | **`0.0`** | PASS |
| `rope-norm-f32` | `9 × 64`, `pos in {0, 7, 31}`, `freq_base = 100000` | **`0.0`** | **`0.0`** | PASS |
| `softmax-f32` | Large logits `[1000, 999, 998, -1000, 1000.5, 990]` | `2.98e-8` | `4.77e-8` | PASS |
| `silu-mul-f32` | `n = 128` | **`0.0`** | **`0.0`** | PASS |
| `causal-gqa-attn-f32` | `seq=5, 9/3 heads, hd=64` + future-token mutation causal proof (`t=0..3` bit-identical) | `5.96e-8` | `3.72e-8` | PASS |

### 3.2 All-Stage Intermediate Validation Across Sequence Lengths & Blocks (`intermediate-activation-results.json`)

Every one of the 15 intermediate stages (`attn_norm`, `q_proj`, `k_proj`, `v_proj`, `q_rope`, `k_rope`, `attn_ctx`, `attn_out`, `ffn_inp`, `ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_mid`, `ffn_down`, `block_out`) was checked against the independent execution-matched Python oracle:

| Configuration | Block | `pos0` | `seq_len` | Input Source | Worst Stage `rel_to_max` | Worst Stage `rel_rms` | `block_out` `rel_rms` |
|---|---:|---:|---:|---|---:|---:|---:|
| `blk0_seq1_real_embd` | 0 (`Q4_1`) | 0 | 1 | Real `token_embd` | `1.31e-7` | `1.18e-7` | `6.17e-9` |
| `blk0_seq2_real_embd` | 0 (`Q4_1`) | 0 | 2 | Real `token_embd` | `1.31e-7` | `1.08e-7` | `8.19e-9` |
| `blk0_seq3_real_embd` | 0 (`Q4_1`) | 0 | 3 | Real `token_embd` | `2.31e-7` | `1.34e-7` | `7.91e-9` |
| `blk0_seq8_real_embd` | 0 (`Q4_1`) | 0 | 8 | Real `token_embd` | `2.31e-7` | `1.14e-7` | `8.48e-9` |
| `blk0_seq16_synth` | 0 (`Q4_1`) | 0 | 16 | Synthetic normal | `1.16e-7` | `1.02e-7` | `6.69e-9` |
| `blk0_seq32_synth` | 0 (`Q4_1`) | 0 | 32 | Synthetic normal | `1.46e-7` | `1.05e-7` | `6.28e-9` |
| `blk0_pos5_seq4_synth` | 0 (`Q4_1`) | **5** | 4 | Synthetic normal | `1.28e-7` | `9.86e-8` | `5.01e-9` |
| `blk15_seq4_synth` | 15 (`Q4_0`) | 0 | 4 | Synthetic normal | `1.77e-7` | `1.02e-7` | `9.44e-8` |
| `blk29_seq4_synth` | 29 (`Q4_0`) | 0 | 4 | Synthetic normal | `2.01e-7` | `1.22e-7` | `9.27e-8` |

### 3.3 Direct Comparison Against Pinned `llama.cpp` (`transformer-block-results.json`)

Both `1T` and `4T` parallel Forth runs produced identical error metrics against pinned `llama.cpp` (`cb_eval`, FP32 KV) on real token sequences:

| Sequence | Block | Workers | vs. Pinned `llama.cpp` `rel_to_max` | vs. Pinned `llama.cpp` `rel_rms` | vs. Dequantized FP64 Ref `rel_rms` |
|---|---:|---:|---:|---:|---:|
| `seq4` `[1,450,338,263]` | `blk.0` | `1T` & `4T` | `3.68e-3` *(1-ULP tie flip)* | `6.44e-3` | `1.14e-2` |
| `seq4` `[1,450,338,263]` | `blk.15` | `1T` & `4T` | **`2.90e-10`** | **`5.92e-10`** | `3.85e-5` |
| `seq4` `[1,450,338,263]` | `blk.29` | `1T` & `4T` | **`1.88e-8`** | **`4.37e-8`** | `6.90e-3` |
| `seq8` `[1,450,...,311]` | `blk.0` | `1T` & `4T` | `3.68e-3` *(1-ULP tie flip)* | `6.40e-3` | `1.11e-2` |
| `seq8` `[1,450,...,311]` | `blk.15` | `1T` & `4T` | **`2.90e-10`** | **`7.39e-10`** | `5.76e-5` |
| `seq8` `[1,450,...,311]` | `blk.29` | `1T` & `4T` | **`1.88e-8`** | **`5.24e-8`** | `7.29e-3` |

Safety guards verified: invalid block indices (`-1`, `30`) and invalid sequence lengths (`0`, `> max_seq`) throw cleanly; 64-byte `0xA5` sentinel bands remain intact; input hidden-state buffer SHA256 is unchanged.

---

## 4. Performance, Scaling & Per-Operation Profiling

All latency measurements use **15 independent samples** per configuration with profiling disabled (`tb-prof-on = 0`); per-operation percentages come from the separate profiling pass (`profiling-results.csv`).

### 4.1 Standalone Activation Quantization & Scratch Allocation (`summary-results.csv`)

| Benchmark | Implementation | Median | IQR | Ratio vs. GGML NEON |
|---|---|---:|---:|---:|
| `quantize_q8_0` (`K = 576`) | GGML ARM64 NEON (`libggml-cpu`) | `79.0 ns` | `0.86 ns` | `1.0×` |
| `quantize_q8_0` (`K = 576`) | Portable Forth (`quantize-f32>q8_0-scalar`) | `3,966 ns` | `43.3 ns` | `50.2×` slower |
| `quantize_q8_0` (`K = 1536`) | GGML ARM64 NEON (`libggml-cpu`) | `211.8 ns` | `3.42 ns` | `1.0×` |
| `quantize_q8_0` (`K = 1536`) | Portable Forth (`quantize-f32>q8_0-scalar`) | `10,613 ns` | `102.0 ns` | `50.1×` slower |
| `quantize_q8_1` (`K = 1536`) | Portable Forth (`quantize-f32>q8_1-scalar`) | `11,772 ns` | `659.5 ns` | — |
| `tb-alloc + tb-free` (`max_seq=32`) | Portable Forth (`1,255,232 B` scratch) | `2,000 ns` | `0.0 ns` | — |

### 4.2 Complete Transformer Block Median Latency (`summary-results.csv`, `fused4`)

| Block | `seq_len` | `1T` Median | `2T` Median | `4T` Median | `8T` Median | Best `µs / token` |
|---|---:|---:|---:|---:|---:|---:|
| **`blk.15` (`Q4_0`)** | 1 | **`119.6 µs`** | `137.0 µs` | `156.0 µs` | `259.5 µs` | `119.6 µs` (`1T`) |
| **`blk.15` (`Q4_0`)** | 4 | `503.9 µs` | **`472.8 µs`** | `516.6 µs` | `1,010.4 µs` | `118.2 µs` (`2T`) |
| **`blk.15` (`Q4_0`)** | 8 | `1,089.2 µs` | **`947.4 µs`** | `972.2 µs` | `1,995.7 µs` | `118.4 µs` (`2T`) |
| **`blk.15` (`Q4_0`)** | 16 | `2,511.7 µs` | `2,100.7 µs` | **`2,098.2 µs`** | `4,254.6 µs` | `131.1 µs` (`4T`) |
| **`blk.15` (`Q4_0`)** | 32 | `6,178.7 µs` | `5,022.2 µs` | **`4,882.6 µs`** | `9,078.9 µs` | `152.6 µs` (`4T`) |
| **`blk.0` (`Q4_1` down)** | 1 | **`1,380.5 µs`** | `1,445.7 µs` | `1,413.0 µs` | `1,519.2 µs` | `1,380.5 µs` (`1T`) |
| **`blk.0` (`Q4_1` down)** | 8 | **`10,377.5 µs`** | `11,438.0 µs` | `11,222.4 µs` | `12,631.5 µs` | `1,297.2 µs` (`1T`) |
| **`blk.0` (`Q4_1` down)** | 32 | `47,241.3 µs` | `46,945.3 µs` | **`46,864.0 µs`** | `50,450.3 µs` | `1,464.5 µs` (`4T`) |

(`rowloop` vs `fused4` on `blk.15, seq=1, 1T`: `140.7 µs` vs `119.6 µs`, confirming `fused4` saves `21.1 µs` / `15%` per block.)

### 4.3 Per-Operation Breakdown (`profiling-results.csv`, `1T`)

| Operation Stage | `blk.15, seq=1` (`114.0 µs`) | `blk.15, seq=32` (`6,060 µs`) | `blk.0, seq=1` (`1,439 µs`) |
|---|---:|---:|---:|
| `attn_rmsnorm` + `ffn_rmsnorm` | `6.1 µs` (`5.3%`) | `245.8 µs` (`4.1%`) | `6.1 µs` (`0.4%`) |
| `act_quantize` (4× per token, portable Forth) | **`24.2 µs` (`21.2%`)** | `806.8 µs` (`13.3%`) | `26.3 µs` (`1.8%`) |
| `qkv_proj` + `o_proj` (Forth NEON `Q4_0`) | `16.4 µs` (`14.4%`) | `549.6 µs` (`9.1%`) | `16.9 µs` (`1.2%`) |
| `rope` (portable Forth) | `2.6 µs` (`2.3%`) | `108.0 µs` (`1.8%`) | `2.6 µs` (`0.2%`) |
| `causal_gqa_attn` (portable Forth) | `3.6 µs` (`3.2%`) | **`2,165.0 µs` (`35.7%`)** | `3.8 µs` (`0.3%`) |
| `gate_up_proj` (Forth NEON `Q4_0`) | **`32.1 µs` (`28.2%`)** | `1,079.4 µs` (`17.8%`) | `32.4 µs` (`2.3%`) |
| `swiglu` (portable Forth) | `8.9 µs` (`7.8%`) | `439.0 µs` (`7.2%`) | `9.4 µs` (`0.7%`) |
| `down_proj` (`Q4_0` NEON vs `Q4_1` scalar) | `16.5 µs` (`14.5%`) | `542.0 µs` (`8.9%`) | **`1,337.4 µs` (`93.0%`)** |
| `res1_add` + `res2_add` | `3.6 µs` (`3.1%`) | `124.8 µs` (`2.1%`) | `3.9 µs` (`0.3%`) |

### 4.4 Clear Bottleneck Interpretation

1. **On the 3 `Q4_1` blocks (`blk.0, 1, 10`)**, scalar portable `gemv-q4_1-q8_1-scalar` consumes **`93.0%`** (`1.34 ms` vs `16.5 µs` for native `Q4_0` `down_proj`). A Forth-authored NEON+SDOT `Q4_1 × Q8_1` kernel will eliminate `~1.32 ms/block` (~`80×` speedup on `down_proj`).
2. **On the 27 `Q4_0` blocks at `seq=1`**, `gate_up + down + qkv + o` take `65.0 µs` (`57%`), while **portable Forth activation quantization alone takes `24.2 µs` (`21.2%`)** (`50×` slower than GGML NEON `quantize_row_q8_0`). A Forth-authored NEON `Q8_0`/`Q8_1` quantizer will cut single-token block time by `~20%` immediately (`120 µs → ~96 µs`).
3. **At `seq = 32`**, quadratic portable `causal-gqa-attn-f32` grows to **`35.7%` (`2.17 ms`)** because its inner loop uses scalar `dot-f32` and scalar `V` accumulation.
4. **Thread scaling on `SmolLM2-135M`**: Because each weight matrix is small (`576×576` = `186 KiB`, `1536×576` = `498 KiB`), single-token `1T` (`119.6 µs`) outperforms `2T/4T/8T` (`137/156/259 µs`) where pthread dispatch overhead exceeds per-projection compute (`6–16 µs`). Multi-token `seq=8..32` sees modest `1.15×–1.27×` gains at `2T–4T`, while `8T` regresses due to synchronization overhead.

---

## 5. Archived Evidence & Next Step

All required Experiment 006 artifacts are archived in `experiments/006-transformer-block/`:
`REPORT.md`, `environment.json`, `architecture.md`, `operation-contracts.md`, `reference-methodology.md`, `numerical-correctness-results.json`, `intermediate-activation-results.json`, `transformer-block-results.json`, `raw-results.csv`, `summary-results.csv`, `profiling-results.csv`, `investigation-log.md`, `repl-transcript.txt`, `next-experiment.md`.

See [next-experiment.md](next-experiment.md) for the concrete proposal for **Experiment 007** (profile-driven NEON `Q4_1 × Q8_1`, `FP32 → Q8_0/Q8_1`, and `Q8_0 × Q8_0` kernels + complete 30-block `SmolLM2-135M` forward pass validated against pinned `llama.cpp` logits).
