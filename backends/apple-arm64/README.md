# Apple ARM64 backend package

Registers the Forth-authored ARM64/NEON/SDOT implementations in `src/` against
stable operation contracts (`gemv.q4_0.q8_0`, `gemv.q8_0.q8_0`, `gemv.q4_1.q8_1`,
`quant.q8_0.f32`, `quant.q8_1.f32`, `decode.f16.f32`, `dot.f16.f32`, `gemv.f16.f32`,
`decode.bf16.f32`, `dot.bf16.f32`, `gemv.bf16.f32`, and `attn.cached.f32`).
Build the FP16 and BF16 native libraries with `sh backends/apple-arm64/build.sh`
(or `sh bench/build-all.sh`). This package is compatible only with
arm64 Darwin + Gforth + 64-bit cells. Loading it loads the existing model/native
dependency stack via `requires` in `backend.meta`. It does not apply any operation.
