\ Optional Gforth-interface binding for Experiment 007D native cached attention kernels.
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylib (libforth_attn_cached.dylib).
require libcc.fs
c-library fb-attn-cached-native
\c #include <stddef.h>
\c extern void attn_scores_1h_forth_neon  (const float *, const float *, float *, size_t, size_t, size_t, float);
\c extern void attn_vsum_1h_forth_neon    (const float *, const float *, float *, size_t, size_t, size_t);
\c extern void attn_scores_gqa3_forth_neon(const float *, const float *, float *, float *, float *, size_t, size_t, size_t, float);
\c extern void attn_vsum_gqa3_forth_neon  (const float *, const float *, const float *, const float *, float *, size_t, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_attn_cached" add-lib
c-function attn-scores-1h-forth-neon   attn_scores_1h_forth_neon   a a a u u u r -- void
c-function attn-vsum-1h-forth-neon     attn_vsum_1h_forth_neon     a a a u u u -- void
c-function attn-scores-gqa3-forth-neon attn_scores_gqa3_forth_neon a a a a a u u u r -- void
c-function attn-vsum-gqa3-forth-neon   attn_vsum_gqa3_forth_neon   a a a a a u u u -- void
end-c-library
