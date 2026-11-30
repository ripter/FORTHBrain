\ Optional Gforth-interface binding for Experiment 002.
\ libcc generates only ABI glue; numerical computation remains in the
\ Forth-generated ARM64 assembly dylib (libforth_q4q8.dylib).
require libcc.fs
c-library fb-q4q8-native
\c #include <stddef.h>
\c extern float dot_q4_0_q8_0_forth_neon(const void *, const void *, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_q4q8" add-lib
c-function dot-q4-q8-forth-native dot_q4_0_q8_0_forth_neon a a u -- r
end-c-library
