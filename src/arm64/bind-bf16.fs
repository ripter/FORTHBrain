\ Optional Gforth-interface binding for Experiment 009H BF16 native kernels.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_bf16.dylib).
require libcc.fs
c-library fb-bf16-native
\c #include <stddef.h>
\c extern void  bf16_row_to_f32_forth_neon  (const void *, float *, size_t);
\c extern float dot_bf16_f32_forth_neon     (const void *, const float *, size_t);
\c extern void  gemv_bf16_f32_forth_rowloop (const void *, const float *, float *, size_t, size_t);
\c extern void  gemv_bf16_f32_forth_fused2  (const void *, const float *, float *, size_t, size_t);
\c extern void  gemv_bf16_f32_forth_fused4  (const void *, const float *, float *, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_bf16" add-lib
c-function bf16-row>f32-forth-neon      bf16_row_to_f32_forth_neon  a a u -- void
c-function dot-bf16-f32-forth-neon      dot_bf16_f32_forth_neon     a a u -- r
c-function gemv-bf16-f32-forth-rowloop  gemv_bf16_f32_forth_rowloop a a a u u -- void
c-function gemv-bf16-f32-forth-fused2   gemv_bf16_f32_forth_fused2  a a a u u -- void
c-function gemv-bf16-f32-forth-fused4   gemv_bf16_f32_forth_fused4  a a a u u -- void
end-c-library
