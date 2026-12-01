\ Optional Gforth-interface binding for Experiment 007A Q4_1 x Q8_1 native kernels.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_q4_1.dylib).
require libcc.fs
c-library fb-q4_1-native
\c #include <stddef.h>
\c extern float dot_q4_1_q8_1_forth_neon    (const void *, const void *, size_t);
\c extern void  gemv_q4_1_q8_1_forth_rowloop(const void *, const void *, float *, size_t, size_t);
\c extern void  gemv_q4_1_q8_1_forth_fused2 (const void *, const void *, float *, size_t, size_t);
\c extern void  gemv_q4_1_q8_1_forth_fused4 (const void *, const void *, float *, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_q4_1" add-lib
c-function dot-q4_1-q8_1-forth-neon     dot_q4_1_q8_1_forth_neon     a a u -- r
c-function gemv-q4_1-q8_1-forth-rowloop gemv_q4_1_q8_1_forth_rowloop a a a u u -- void
c-function gemv-q4_1-q8_1-forth-fused2  gemv_q4_1_q8_1_forth_fused2  a a a u u -- void
c-function gemv-q4_1-q8_1-forth-fused4  gemv_q4_1_q8_1_forth_fused4  a a a u u -- void
end-c-library
