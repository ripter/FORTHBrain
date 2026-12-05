# Existing Kernel Inventory — R002.S

Inventory of the current native and portable numerical kernels, their
contracts, and the operation boundaries they serve. Source files are in
`src/` and `src/arm64/`.

## 1. Operation registry and current bindings (Qwen3.5-0.8B, verified)

Verified at R002.S with `forthbrain-ops-info` (`evidence/active-ops.log`):

| Operation | Active implementation | Source |
|---|---|---|
| op-quant-q8_0 | quantize-f32>q8_0-forth-neon | src/arm64/generate-quantize.fs |
| op-matvec-q8_0 | pool-gemv-q8_0 | src/model-native.fs + pool-state.fs |
| op-matmul-q8_0 | pool-gemm-q8_0 | src/gemm-native.fs |
| op-f16-row>f32 | f16-row>f32-forth-neon | src/arm64/generate-f16.fs |
| op-matvec-f16 | pool-gemv-f16 | src/model-native.fs + f16-native.fs |
| op-matmul-f16 | pool-gemm-f16 | src/gemm-native.fs |
| op-bf16-row>f32 | bf16-row>f32-forth-neon | src/arm64/generate-bf16.fs |
| op-bf16-prepare | bf16-prepare-f32 | src/bf16.fs |
| op-matvec-bf16 | pool-gemv-bf16 | src/model-native.fs + bf16-native.fs |
| op-matmul-bf16 | pool-gemm-bf16 | src/gemm-native.fs |
| op-matvec-f32 | gemv-f32-f32 | src/interactive-gemv.fs (portable) |
| op-matmul-f32 | matmul-f32-f32 | src/batch-ops.fs (portable) |
| op-attn-cached | causal-gqa-attn-cached-neon-stages | src/arm64/generate-attn-cached.fs |
| op-ssm-delta | pool-ssm-delta | src/ssm-native.fs |
| op-ssm-conv | pool-ssm-conv | src/ssm-native.fs |
| op-ssm-l2 | ssm-l2-f32 | src/qwen35-recurrent.fs (portable) |
| op-ssm-sigmoid | ssm-sigmoid-f32 | src/qwen35-recurrent.fs (portable) |
| op-ssm-gate | ssm-gate-f32 | src/qwen35-recurrent.fs (portable) |
| op-rmsnorm | rms-norm-f32 | src/nn-ops.fs (portable, binary64) |
| op-rope | rope-norm-f32 | src/nn-ops.fs (portable) |
| op-sigmoid-mul | sigmoid-mul-f32 | src/qwen35-recurrent.fs (portable) |
| op-silu-mul | silu-mul-f32 | src/nn-ops.fs (portable, binary64) |

## 2. Native kernels (Forth-authored ARM64, AOT assembly via src/arm64/generate-*.fs)

### Q8_0 GEMV (src/arm64/generate-q8_0-q8_0.fs, ~340 lines)
- Candidates: scalar, rowloop, fused2, fused4. Pool uses **fused2**
  (`pool-q8-kernel !`).
- Uses `sdot` (int8→int32), block scale multiply `d_w*d_x`, binary32 FMA
  accumulators with pairwise faddp tree. Exact arithmetic tree preserved in
  `gemm-q8_0-q8_0-forth-neon` (0-byte diff across batch sizes).
- Fused2 = 2 rows in flight; fused4 = 4 rows (available, not default for pool).

### Q4_1 GEMV (src/arm64/generate-q4_1-q8_1.fs) — used by SmolLM2
- pool-q41-kernel = fused2.

### BF16 (src/arm64/generate-bf16.fs, ~360 lines)
- `bf16_row_to_f32_forth_neon`, `dot_bf16_f32_forth_neon`,
  `gemv_bf16_f32_forth_{rowloop,fused2,fused4}`.
- **Binary64 accumulation contract:** widened IEEE binary64 weight vectors,
  exact 4× v.2d binary64 FMA accumulation tree (matches portable reference
  byte-for-byte; R001). This is the binding constraint for candidate B.
- Uses `ushr`/widening (bf16 u16 → f64) not the BF16 FMA instructions
  (which accumulate in FP32 and would violate the contract).

### FP16 (src/arm64/generate-f16.fs) — same binary64 contract.

### Batched GEMM (src/arm64/generate-gemm.fs, ~732 lines)
- Q8_0 (MR=2×NR=4), BF16 and FP16 (MR=1×NR=4, binary64 accumulation),
  exact match to the fused2 GEMV trees; worker-partitioned via pool.

### Quantize (src/arm64/generate-quantize.fs)
- `quantize_f32_q8_0_forth_neon`, `quantize_f32_q8_1_forth_neon` (NEON).

### Cached attention (src/arm64/generate-attn-cached.fs, ~330 lines)
- Candidates: dotnative (reuses 001 dot), neon-stages (per-head QK^T + V-sum,
  Q hot in v16..v31, portable softmax), neon-gqa3 (3:1 GQA shared loads).
- Pool default: neon-stages. Single-threaded per head.

### SSM native (src/arm64/generate-ssm.fs, ~342 lines)
- `ssm_delta_f32_forth_neon` (Gated DeltaNet), `ssm_conv_f32_forth_neon`
  (causal conv), with head/channel-partitioned pool wrappers
  (`pool-ssm-delta`, `pool-ssm-conv`).

## 3. Portable kernels (candidates for native acceleration / fusion)

### nn-ops.fs (src/nn-ops.fs, 260 lines)
- `rms-norm-f32` — binary64 accumulation of x², single sqrt/div, one FP32
  rounding of y (default op-rmsnorm). Per-head and d_model variants.
- `silu-mul-f32` — binary64 silu (sigmoid via libm exp) × up, FP32 store.
- `vec-add-f32` — residual add, FP32.
- GGML-matched variants exist for reference-compatible profiles only
  (rms-norm-f32-ggml/-exact, silu-mul-f32-ggml); default precision profile
  uses the binary64 versions.

### qwen35-recurrent.fs (src/qwen35-recurrent.fs)
- `ssm-l2-f32` (norm + scale), `ssm-sigmoid-f32`/`ssm-gate-f32`,
  `sigmoid-mul-f32`, `rope-norm-f32` — all portable FP32 (binary64 helpers).

## 4. Worker pool (src/pool-state.fs, src/parallel-gemv-q4_0-q8_0.fs)
- Persistent POSIX pthread pool (1..32 workers), hybrid spin+blocking
  (Dekker protocol), single-barrier dispatches, worker-side catch (009I.4R.3),
  byte-identical row partitioning (align4/uniform), partition-compat token.
- Dispatch thresholds: M ≤ 64 inline single-slice; M > 64 partitioned.

## 5. Backend packaging
- `backends/apple-arm64/` registers the native candidates under stable
  operation contracts; deployable as an independent, detachable package.
- Portable backend (backends/portable/) provides scalar/portable Forth ops.

## 6. Historical experiment provenance
- 001/001A: NEON dot products. 002: quantized block dots. 003/003A: GEMV +
  parallel execution + concurrency probes. 004: replaceable ops. 007A/007D:
  native kernels + cached attention. 009H/009H.1: Qwen native acceleration +
  native SSM. 009I.4D: batched GEMM kernels + pool dispatch. 009I.4R.3: pool
  safety. R001: numerical fidelity (binary64 contracts, reference-compatible
  profiles). These establish the operation boundaries and contracts that any
  new candidate must preserve.
