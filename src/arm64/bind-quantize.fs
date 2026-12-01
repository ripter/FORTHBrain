\ Optional Gforth-interface binding for Experiment 007A native NEON quantizers.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_quantize.dylib).
require libcc.fs
c-library fb-quantize-native-v2
\c #include <stddef.h>
\c extern void quantize_f32_q8_0_forth_neon(const float *, void *, size_t);
\c extern int  quantize_f32_q8_1_forth_neon(const float *, void *, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_quantize" add-lib
c-function quantize-f32>q8_0-forth-neon         quantize_f32_q8_0_forth_neon a a u -- void
c-function quantize-f32>q8_1-forth-neon-checked quantize_f32_q8_1_forth_neon a a u -- n
end-c-library

: quantize-f32>q8_1-forth-neon ( src-f32 dst-q8_1 n -- )
  quantize-f32>q8_1-forth-neon-checked ?q8_1-status ;
