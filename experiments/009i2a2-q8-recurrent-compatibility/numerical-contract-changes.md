# Numerical Contract Changes (009I.2A.2)

## Summary

No existing default numerical behavior was silently redefined. All historical defaults (`gemv-q8_0-q8_0-scalar`, `rms-norm-f32`, `bf16-act-preserve`) remain unchanged.

## Additions

1. **`src/quantize.fs`**:
   - Added `dot-q8_0-q8_0-ggml ( w x n -- ) ( F: -- result )`: portable binary64-hosted Forth implementation matching pinned GGML's per-block FP32 scale product (`d_w * d_x` rounded to binary32) and per-block FP32 FMA accumulation (`f* f+ >f32`).
   - Added `gemv-q8_0-q8_0-ggml ( W x-q8 y-f32 M K -- )`: portable GEMV wrapper over `dot-q8_0-q8_0-ggml` for explicit assignment to `op-matvec-q8_0`.
   - Default `op-matvec-q8_0` remains `gemv-q8_0-q8_0-scalar`.

2. **`src/qwen35-model.fs`**:
   - Added explicit selectors `q35m-use-q8-portable` and `q35m-use-q8-ggml` (parallel to `q35m-use-rmsnorm-portable` and `q35m-use-rmsnorm-ggml`).
   - `op-matvec-q8_0` is already tracked in `q35-sig`, `q35r-sig`, and `q35m-sig`, so switching modes automatically invalidates persistent KV, recurrent, and model state.

3. **`tests/qwen27b-block-009i2a.fs`**:
   - Added opt-in environment selectors `FB_RMSNORM=ggml|portable` and `FB_Q8_GEMV=ggml|portable` (defaulting to existing behavior when unset) and printed `OP_RMSNORM=...`.
