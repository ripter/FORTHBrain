\ Optional Gforth-interface binding for 009I.6 native ARM64 elementwise & norm kernels.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_elementwise.dylib).
require libcc.fs
c-library fb-elementwise-native
\c #include <stddef.h>
\c extern void rms_norm_f32_forth_neon    (const float *, const float *, float *, size_t, double);
\c extern void silu_mul_f32_forth_neon    (const float *, const float *, float *, size_t);
\c extern void sigmoid_mul_f32_forth_neon (const float *, const float *, float *, size_t);
\c extern void vec_add_f32_forth_neon     (const float *, const float *, float *, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_elementwise" add-lib
c-function rms-norm-f32-forth-neon-raw    rms_norm_f32_forth_neon    a a a u r -- void
c-function silu-mul-f32-forth-neon-raw    silu_mul_f32_forth_neon    a a a u -- void
c-function sigmoid-mul-f32-forth-neon-raw sigmoid_mul_f32_forth_neon a a a u -- void
c-function vec-add-f32-forth-neon-raw     vec_add_f32_forth_neon     a a a u -- void
end-c-library
