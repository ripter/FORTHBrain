\ Apple Silicon ARM64 backend package — registers existing native candidates.
\ Loading this package loads the existing Apple/Gforth/POSIX implementation stack.

: apple-register { xt ida idu opa opu rank }
  xt ida idu opa opu s" arm64" rank backend-register ;

' gemv-q4-q8-scalar        s" apple.q4.scalar"        s" gemv.q4_0.q8_0" 3 apple-register
' gemv-q4-q8-forth-rowloop s" apple.q4.rowloop"       s" gemv.q4_0.q8_0" 2 apple-register
' gemv-q4-q8-forth-fused2  s" apple.q4.fused2"        s" gemv.q4_0.q8_0" 1 apple-register
' gemv-q4-q8-forth-fused4  s" apple.q4.fused4"        s" gemv.q4_0.q8_0" 0 apple-register

' gemv-q8_0-q8_0-scalar        s" apple.q8.scalar"    s" gemv.q8_0.q8_0" 3 apple-register
' gemv-q8_0-q8_0-forth-rowloop s" apple.q8.rowloop"   s" gemv.q8_0.q8_0" 2 apple-register
' gemv-q8_0-q8_0-forth-fused2  s" apple.q8.fused2"    s" gemv.q8_0.q8_0" 0 apple-register
' gemv-q8_0-q8_0-forth-fused4  s" apple.q8.fused4"    s" gemv.q8_0.q8_0" 1 apple-register

' gemv-q4_1-q8_1-scalar        s" apple.q41.scalar"   s" gemv.q4_1.q8_1" 3 apple-register
' gemv-q4_1-q8_1-forth-rowloop s" apple.q41.rowloop"  s" gemv.q4_1.q8_1" 2 apple-register
' gemv-q4_1-q8_1-forth-fused2  s" apple.q41.fused2"   s" gemv.q4_1.q8_1" 0 apple-register
' gemv-q4_1-q8_1-forth-fused4  s" apple.q41.fused4"   s" gemv.q4_1.q8_1" 1 apple-register

' causal-gqa-attn-cached-f32          s" apple.attn.portable"   s" attn.cached.f32" 3 apple-register
' causal-gqa-attn-cached-dotnative    s" apple.attn.dotnative"  s" attn.cached.f32" 2 apple-register
' causal-gqa-attn-cached-neon-stages  s" apple.attn.neon"       s" attn.cached.f32" 0 apple-register
' causal-gqa-attn-cached-neon-gqa3    s" apple.attn.gqa3"       s" attn.cached.f32" 1 apple-register

." APPLE_BACKEND_LOADED" cr
