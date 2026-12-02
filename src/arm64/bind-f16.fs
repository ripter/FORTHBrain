\ Optional Gforth-interface binding for Experiment 009H FP16 native kernels.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_f16.dylib).
require libcc.fs
c-library fb-f16-native
\c #include <stddef.h>
\c extern void  f16_row_to_f32_forth_neon  (const void *, float *, size_t);
\c extern float dot_f16_f32_forth_neon     (const void *, const float *, size_t);
\c extern void  gemv_f16_f32_forth_rowloop (const void *, const float *, float *, size_t, size_t);
\c extern void  gemv_f16_f32_forth_fused2  (const void *, const float *, float *, size_t, size_t);
\c extern void  gemv_f16_f32_forth_fused4  (const void *, const float *, float *, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_f16" add-lib
c-function f16-row>f32-forth-neon      f16_row_to_f32_forth_neon  a a u -- void
c-function dot-f16-f32-forth-neon      dot_f16_f32_forth_neon     a a u -- r
c-function gemv-f16-f32-forth-rowloop  gemv_f16_f32_forth_rowloop a a a u u -- void
c-function gemv-f16-f32-forth-fused2   gemv_f16_f32_forth_fused2  a a a u u -- void
c-function gemv-f16-f32-forth-fused4   gemv_f16_f32_forth_fused4  a a a u u -- void
end-c-library
