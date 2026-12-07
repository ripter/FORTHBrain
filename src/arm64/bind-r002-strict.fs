\ FORTHBrain 009I.5B — libcc ABI glue for the qualified strict-parity
\ R002 BF16/FP16 GEMV candidates.
\
\ libcc generates only ABI glue; all numerical computation resides in the
\ Forth-authored ARM64 assembly dylibs (`libforth_r002_strict_bf16.dylib`,
\ `libforth_r002_strict_f16.dylib`), built by
\ `backends/apple-arm64/build.sh` from `emit-r002-strict-{bf16,f16}.fs`.
\
\ Candidate ABI (W x y M K -- ), identical to the production fused2 GEMV:
\   W  weights, row-major u16 (BF16 or FP16), M rows x K columns
\   x  activations, f32, K elements
\   y  outputs, f32, M elements
\   M  row count
\   K  column count
\
\ Registration of numerical identity is separate (kernel-contract.fs
\ `contract-qualify-kernel`); this file only exposes the callable tokens.

require libcc.fs

c-library fb-r002-strict
\c #include <stddef.h>
\c extern void r002_bf16_f2_pw_ldnp (const void *, const float *, float *, size_t, size_t);
\c extern void r002_f16_f2_pw_ldnp  (const void *, const float *, float *, size_t, size_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forth_r002_strict_bf16" add-lib
s" forth_r002_strict_f16"  add-lib
c-function r002-bf16-f2-pw-ldnp r002_bf16_f2_pw_ldnp a a a u u -- void
c-function r002-f16-f2-pw-ldnp  r002_f16_f2_pw_ldnp  a a a u u -- void
end-c-library