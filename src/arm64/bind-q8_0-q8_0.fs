\ Optional Gforth-interface binding for Experiment 007A Q8_0 x Q8_0 native kernels.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_q8_0.dylib).
require libcc.fs
c-library fb-q8_0-native
\c #include <stddef.h>
\c extern float dot_q8_0_q8_0_forth_neon    (const void *, const void *, size_t);
\c extern void  gemv_q8_0_q8_0_forth_rowloop(const void *, const void *, float *, size_t, size_t);
\c extern void  gemv_q8_0_q8_0_forth_fused2 (const void *, const void *, float *, size_t, size_t);
\c extern void  gemv_q8_0_q8_0_forth_fused4 (const void *, const void *, float *, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_q8_0" add-lib
c-function dot-q8_0-q8_0-forth-neon     dot_q8_0_q8_0_forth_neon     a a u -- r
c-function gemv-q8_0-q8_0-forth-rowloop gemv_q8_0_q8_0_forth_rowloop a a a u u -- void
c-function gemv-q8_0-q8_0-forth-fused2  gemv_q8_0_q8_0_forth_fused2  a a a u u -- void
c-function gemv-q8_0-q8_0-forth-fused4  gemv_q8_0_q8_0_forth_fused4  a a a u u -- void
end-c-library
