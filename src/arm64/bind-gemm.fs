\ Optional Gforth-interface binding for Experiment 009I.4D batched GEMM native kernels.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_gemm.dylib).
require libcc.fs
c-library fb-gemm-native
\c #include <stddef.h>
\c extern void gemm_q8_0_q8_0_forth_neon(const void *, const void *, float *, size_t, size_t, size_t, size_t);
\c extern void gemm_bf16_f32_forth_neon (const void *, const float *, float *, size_t, size_t, size_t, size_t);
\c extern void gemm_f16_f32_forth_neon  (const void *, const float *, float *, size_t, size_t, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_gemm" add-lib
c-function gemm-q8_0-q8_0-raw gemm_q8_0_q8_0_forth_neon a a a u u u u -- void
c-function gemm-bf16-f32-raw  gemm_bf16_f32_forth_neon  a a a u u u u -- void
c-function gemm-f16-f32-raw   gemm_f16_f32_forth_neon   a a a u u u u -- void
end-c-library
