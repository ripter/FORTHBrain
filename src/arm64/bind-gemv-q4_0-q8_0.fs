\ Optional Gforth-interface binding for Experiment 003.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_gemv_q4q8.dylib).
require libcc.fs
c-library fb-gemv-q4q8-native
\c #include <stddef.h>
\c extern void gemv_q4_0_q8_0_forth_rowloop(const void *, const void *, float *, size_t, size_t);
\c extern void gemv_q4_0_q8_0_forth_fused2 (const void *, const void *, float *, size_t, size_t);
\c extern void gemv_q4_0_q8_0_forth_fused4 (const void *, const void *, float *, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_gemv_q4q8" add-lib
c-function gemv-q4-q8-forth-rowloop gemv_q4_0_q8_0_forth_rowloop a a a u u -- void
c-function gemv-q4-q8-forth-fused2  gemv_q4_0_q8_0_forth_fused2  a a a u u -- void
c-function gemv-q4-q8-forth-fused4  gemv_q4_0_q8_0_forth_fused4  a a a u u -- void
end-c-library
