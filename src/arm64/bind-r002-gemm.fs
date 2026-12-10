\ FORTHBrain 009I.5C — libcc ABI glue for the qualified R002 BF16/FP16
\ batched GEMM candidates.
\
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylibs (`libforth_r002_gemm_bf16.dylib`,
\ `libforth_r002_gemm_f16.dylib`), built by `backends/apple-arm64/build.sh`
\ from `emit-r002-gemm-{bf16,f16}.fs`.
\
\ Candidate ABI ( W X Y B M K ldy -- ), identical to `gemm-{bf16,f16}-f32-raw`:
\   W    weights, row-major u16 (BF16 or FP16), M rows x K columns
\   X    activations, token-major f32, B x K elements
\   Y    outputs, token-major f32, B x ldy elements
\   B    batch token count
\   M    row count
\   K    column count
\   ldy  output leading dimension (floats per token)
\
\ `_r002_{bf16,f16}_gemm_f64x` is an internal callee of `b4_pw` only and is
\ intentionally not exposed as a standalone Forth word.

require libcc.fs

c-library fb-r002-gemm
\c #include <stddef.h>
\c extern void r002_bf16_gemm_b4_pw  (const void *, const float *, float *, size_t, size_t, size_t, size_t);
\c extern void r002_bf16_gemm_l1tile (const void *, const float *, float *, size_t, size_t, size_t, size_t);
\c extern void r002_f16_gemm_b4_pw   (const void *, const float *, float *, size_t, size_t, size_t, size_t);
\c extern void r002_f16_gemm_l1tile  (const void *, const float *, float *, size_t, size_t, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_r002_gemm_bf16" add-lib
s" forth_r002_gemm_f16"  add-lib
c-function r002-bf16-gemm-b4-pw-raw  r002_bf16_gemm_b4_pw  a a a u u u u -- void
c-function r002-bf16-gemm-l1tile-raw r002_bf16_gemm_l1tile a a a u u u u -- void
c-function r002-f16-gemm-b4-pw-raw   r002_f16_gemm_b4_pw   a a a u u u u -- void
c-function r002-f16-gemm-l1tile-raw  r002_f16_gemm_l1tile  a a a u u u u -- void
end-c-library
