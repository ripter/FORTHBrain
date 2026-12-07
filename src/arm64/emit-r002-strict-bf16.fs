\ FORTHBrain 009I.5B — Production emit driver for the qualified strict-parity
\ BF16 GEMV candidate `_r002_bf16_f2_pw_ldnp` only.
\
\ The generator `generate-r002-strict.fs` is a byte-for-byte copy of the R002
\ research generator (`experiments/r002-m3-max-hardware-optimization/kernels/
\ generate-r002-u16-gemv.fs`). Only the strict fused2 pre-widened LDNP kernel is
\ emitted here; the other suite members are never built into production. The
\ emitted function is instruction-identical to the research build, verified by
\ objdump comparison against the archived `libforth_r002_bf16.dylib`.

require generate-r002-strict.fs

s" .text" line

true  true  s" _r002_bf16_f2_pw_ldnp" s" Lbf2ld" emit-f2-pw-clean

bye