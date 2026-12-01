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


\ Attention candidates live in kv-cache-native.fs; load it only if the KV core is
\ already present. This keeps model-only use free of KV/native-attention load.
s" kv-alloc" find-name 0<> [IF]
s" ../../src/kv-cache-native.fs" included
[THEN]
