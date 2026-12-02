\ Apple Silicon ARM64 backend package — registers existing native candidates.
\ Loading this package loads the existing Apple/Gforth/POSIX implementation stack.

: apple-register { xt ida idu opa opu rank }
  xt ida idu opa opu s" arm64" rank backend-register ;

' gemv-q4-q8-scalar        s" apple.q4.scalar"        s" gemv.q4_0.q8_0" 3 apple-register drop
' gemv-q4-q8-forth-rowloop s" apple.q4.rowloop"       s" gemv.q4_0.q8_0" 2 apple-register drop
' gemv-q4-q8-forth-fused2  s" apple.q4.fused2"        s" gemv.q4_0.q8_0" 1 apple-register drop
' gemv-q4-q8-forth-fused4  s" apple.q4.fused4"        s" gemv.q4_0.q8_0" 0 apple-register drop

' gemv-q8_0-q8_0-scalar        s" apple.q8.scalar"    s" gemv.q8_0.q8_0" 3 apple-register drop
' gemv-q8_0-q8_0-forth-rowloop s" apple.q8.rowloop"   s" gemv.q8_0.q8_0" 2 apple-register drop
' gemv-q8_0-q8_0-forth-fused2  s" apple.q8.fused2"    s" gemv.q8_0.q8_0" 0 apple-register drop
' gemv-q8_0-q8_0-forth-fused4  s" apple.q8.fused4"    s" gemv.q8_0.q8_0" 1 apple-register drop

' gemv-q4_1-q8_1-scalar        s" apple.q41.scalar"   s" gemv.q4_1.q8_1" 3 apple-register drop
' gemv-q4_1-q8_1-forth-rowloop s" apple.q41.rowloop"  s" gemv.q4_1.q8_1" 2 apple-register drop
' gemv-q4_1-q8_1-forth-fused2  s" apple.q41.fused2"   s" gemv.q4_1.q8_1" 0 apple-register drop
' gemv-q4_1-q8_1-forth-fused4  s" apple.q41.fused4"   s" gemv.q4_1.q8_1" 1 apple-register drop

' quantize-f32>q8_0-forth-neon s" apple.quant.q8_0"   s" quant.q8_0.f32" 0 apple-register drop
' quantize-f32>q8_0-scalar     s" apple.quant.q8_0.scalar" s" quant.q8_0.f32" 1 apple-register drop
' quantize-f32>q8_1-forth-neon s" apple.quant.q8_1"   s" quant.q8_1.f32" 0 apple-register drop
' quantize-f32>q8_1-scalar     s" apple.quant.q8_1.scalar" s" quant.q8_1.f32" 1 apple-register drop

\ When SmolLM2's KV core is present, use its existing native attention module;
\ otherwise register the architecture-independent cached-attention candidates.
s" kv-alloc" find-name 0<> [IF]
s" ../../src/kv-cache-native.fs" included
[ELSE]
s" op-attn-cached" find-name 0<> [IF]
s" ../../src/attn-cached-native.fs" included
[THEN]
[THEN]

s" forthbrain-use-native" find-name 0= [IF]
: forthbrain-use-native ( -- )
  ?matvec-quiescent
  model-use-native
  s" quant.q8_0.f32"  s" op-quant-q8_0"   backend-activate-op drop
  s" gemv.q8_0.q8_0"  s" op-matvec-q8_0"  backend-activate-op drop
  s" decode.f16.f32"  s" op-f16-row>f32"  backend-activate-op drop
  s" dot.f16.f32"     s" op-dot-f16"      backend-activate-op drop
  s" gemv.f16.f32"    s" op-matvec-f16"   backend-activate-op drop
  s" decode.bf16.f32" s" op-bf16-row>f32" backend-activate-op drop
  s" dot.bf16.f32"    s" op-dot-bf16"     backend-activate-op drop
  s" gemv.bf16.f32"   s" op-matvec-bf16"  backend-activate-op drop
  s" attn.cached.f32" s" op-attn-cached"  backend-activate-op drop
  1 native-backend-active ! ;
[THEN]
