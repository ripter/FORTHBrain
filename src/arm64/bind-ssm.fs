\ Optional Gforth-interface binding for Experiment 009H.1 SSM native kernels.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_ssm.dylib).
require libcc.fs
c-library fb-ssm-native
\c #include <stddef.h>
\c extern void ssm_delta_f32_forth_neon(const float *, const float *, const float *, const float *, const double *, const float *, float *, const size_t *);
\c extern void ssm_conv_f32_forth_neon (const float *, const float *, float *, float *, const float *, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_ssm" add-lib
c-function ssm-delta-f32-forth-neon ssm_delta_f32_forth_neon a a a a a a a a -- void
c-function ssm-conv-f32-forth-neon  ssm_conv_f32_forth_neon  a a a a a u u -- void
end-c-library
