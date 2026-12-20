\ Apple Silicon ARM64 backend package — registers existing native candidates.
\ Loading this package loads the existing Apple/Gforth/POSIX implementation stack.

s" apple-register" find-name 0= [IF]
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

s" ../../src/f16-native.fs" included
' f16-row>f32-forth-neon       s" apple.f16.decode"   s" decode.f16.f32" 0 apple-register drop
' f16-row>f32                  s" apple.f16.decode.scalar" s" decode.f16.f32" 1 apple-register drop
' dot-f16-f32-forth-neon       s" apple.f16.dot"      s" dot.f16.f32"    0 apple-register drop
' dot-f16-f32                  s" apple.f16.dot.scalar" s" dot.f16.f32"  1 apple-register drop
' gemv-f16-f32                 s" apple.f16.scalar"   s" gemv.f16.f32"   3 apple-register drop
' gemv-f16-f32-forth-rowloop   s" apple.f16.rowloop"  s" gemv.f16.f32"   2 apple-register drop
' gemv-f16-f32-forth-fused2    s" apple.f16.fused2"   s" gemv.f16.f32"   0 apple-register drop
' gemv-f16-f32-forth-fused4    s" apple.f16.fused4"   s" gemv.f16.f32"   1 apple-register drop

s" ../../src/bf16-native.fs" included
' bf16-row>f32-forth-neon      s" apple.bf16.decode"  s" decode.bf16.f32" 0 apple-register drop
' bf16-row>f32                 s" apple.bf16.decode.scalar" s" decode.bf16.f32" 1 apple-register drop
' dot-bf16-f32-forth-neon      s" apple.bf16.dot"     s" dot.bf16.f32"   0 apple-register drop
' dot-bf16-f32                 s" apple.bf16.dot.scalar" s" dot.bf16.f32" 1 apple-register drop
' gemv-bf16-f32                s" apple.bf16.scalar"  s" gemv.bf16.f32"  3 apple-register drop
' gemv-bf16-f32-forth-rowloop  s" apple.bf16.rowloop" s" gemv.bf16.f32"  2 apple-register drop
' gemv-bf16-f32-forth-fused2   s" apple.bf16.fused2"  s" gemv.bf16.f32"  0 apple-register drop
' gemv-bf16-f32-forth-fused4   s" apple.bf16.fused4"  s" gemv.bf16.f32"  1 apple-register drop
[THEN]

\ When SmolLM2's KV core is present, use its existing native attention module;
\ otherwise register the architecture-independent cached-attention candidates.
s" kv-alloc" find-name 0<> [IF]
s" ../../src/kv-cache-native.fs" included
[ELSE]
s" op-attn-cached" find-name 0<> [IF]
s" ../../src/attn-cached-native.fs" included
[THEN]
[THEN]

s" ../../src/ssm-native.fs" included
' ssm-delta-f32-native   s" apple.ssm.delta" s" ssm.delta.f32" 0 apple-register drop
' ssm-conv-f32-forth-neon  s" apple.ssm.conv"  s" ssm.conv.f32"  0 apple-register drop

s" ../../src/elementwise-native.fs" included
' rms-norm-f32-forth-neon    s" apple.rmsnorm.neon"        s" rmsnorm.f32"     0 apple-register drop
[defined] rms-norm-f32 [IF]
' rms-norm-f32               s" apple.rmsnorm.portable"    s" rmsnorm.f32"     1 apple-register drop
[THEN]
' silu-mul-f32-forth-neon    s" apple.silumul.neon"        s" silu_mul.f32"    0 apple-register drop
[defined] silu-mul-f32 [IF]
' silu-mul-f32               s" apple.silumul.portable"    s" silu_mul.f32"    1 apple-register drop
[THEN]
' sigmoid-mul-f32-forth-neon s" apple.sigmoidmul.neon"     s" sigmoid_mul.f32" 0 apple-register drop
[defined] sigmoid-mul-f32 [IF]
' sigmoid-mul-f32            s" apple.sigmoidmul.portable" s" sigmoid_mul.f32" 1 apple-register drop
[THEN]
' vec-add-f32-forth-neon     s" apple.vecadd.neon"         s" vecadd.f32"      0 apple-register drop
[defined] vec-add-f32 [IF]
' vec-add-f32                s" apple.vecadd.portable"     s" vecadd.f32"      1 apple-register drop
[THEN]

s" ../../src/r002-strict-native.fs" included

s" ../../src/gemm-native.fs" included
s" ../../src/r002-gemm-native.fs" included
' gemm-q8_0-q8_0-forth-neon s" apple.q8.gemm"   s" gemm.q8_0.q8_0" 0 apple-register drop
' matmul-q8_0-q8_0-scalar   s" apple.q8.gemm.scalar" s" gemm.q8_0.q8_0" 1 apple-register drop
' gemm-f16-f32-forth-neon   s" apple.f16.gemm"  s" gemm.f16.f32"   0 apple-register drop
' matmul-f16-f32            s" apple.f16.gemm.scalar" s" gemm.f16.f32" 1 apple-register drop
' gemm-bf16-f32-forth-neon  s" apple.bf16.gemm" s" gemm.bf16.f32"  0 apple-register drop
' matmul-bf16-f32           s" apple.bf16.gemm.scalar" s" gemm.bf16.f32" 1 apple-register drop

s" (forthbrain-bind-native-single)" find-name 0= [IF]
: (forthbrain-bind-native-single) ( -- )
  s" mt-group-abort" find-name ?dup if name>interpret catch drop then
  s" mt-uninstall-group-hooks" find-name ?dup if name>interpret execute then
  op-backend-hooks-reset
  s" metal-backend-active" find-name ?dup if 0 swap name>interpret execute ! then
  contract-clear-metal-profile
  model-use-native
  s" attn-use-neon-stages" find-name ?dup if name>interpret execute then
  s" quant.q8_0.f32"  s" op-quant-q8_0"   backend-activate-op drop
  s" gemv.q8_0.q8_0"  s" op-matvec-q8_0"  backend-activate-op drop
  s" gemm.q8_0.q8_0"  s" op-matmul-q8_0"  backend-activate-op drop
  s" decode.f16.f32"  s" op-f16-row>f32"  backend-activate-op drop
  s" dot.f16.f32"     s" op-dot-f16"      backend-activate-op drop
  s" gemv.f16.f32"    s" op-matvec-f16"   backend-activate-op drop
  s" gemm.f16.f32"    s" op-matmul-f16"   backend-activate-op drop
  s" decode.bf16.f32" s" op-bf16-row>f32" backend-activate-op drop
  s" dot.bf16.f32"    s" op-dot-bf16"     backend-activate-op drop
  s" gemv.bf16.f32"   s" op-matvec-bf16"  backend-activate-op drop
  s" gemm.bf16.f32"   s" op-matmul-bf16"  backend-activate-op drop
  s" attn.cached.f32" s" op-attn-cached"  backend-activate-op drop
  s" ssm.delta.f32"   s" op-ssm-delta"     backend-activate-op drop
  s" ssm.conv.f32"    s" op-ssm-conv"     backend-activate-op drop
  s" rms-norm-f32"    find-name ?dup if name>interpret s" op-rmsnorm"     find-name ?dup if name>interpret defer! else drop then then
  s" silu-mul-f32"    find-name ?dup if name>interpret s" op-silu-mul"    find-name ?dup if name>interpret defer! else drop then then
  s" sigmoid-mul-f32" find-name ?dup if name>interpret s" op-sigmoid-mul" find-name ?dup if name>interpret defer! else drop then then
  s" vec-add-f32"     find-name ?dup if name>interpret s" op-vec-add"     find-name ?dup if name>interpret defer! else drop then then
  1 native-backend-active !

  \ 009I.5A / R002.C Step 1 — publish TIER-FUSED2 kernel-contract records for the
  \ native single-worker binding set (production-integration-architecture.md 2.3).
  kernel-contract-q8   ['] gemv-q8_0-q8_0-forth-fused2 ['] gemm-q8_0-q8_0-raw  ['] gemm-q8_0-q8_0-forth-neon
  s" gemv-q8_0-q8_0-forth-fused2" s" gemm-q8_0-q8_0-forth-neon" contract-publish-fused2
  kernel-contract-f16  ['] gemv-f16-f32-forth-fused2  ['] gemm-f16-f32-raw   ['] gemm-f16-f32-forth-neon
  s" gemv-f16-f32-forth-fused2" s" gemm-f16-f32-forth-neon" contract-publish-fused2
  kernel-contract-bf16 ['] gemv-bf16-f32-forth-fused2 ['] gemm-bf16-f32-raw  ['] gemm-bf16-f32-forth-neon
  s" gemv-bf16-f32-forth-fused2" s" gemm-bf16-f32-forth-neon" contract-publish-fused2 ;
[THEN]

s" forthbrain-use-native" find-name 0= [IF]
: forthbrain-use-native ( -- )
  ?matvec-quiescent
  pool-active @ if pool-destroy then
  (forthbrain-bind-native-single) ;
[THEN]

s" forthbrain-parallel-on" find-name 0= [IF]
: forthbrain-parallel-on ( nw -- )
  { nw }
  ?matvec-quiescent
  nw 1 <= if
    forthbrain-use-native exit
  then
  (forthbrain-bind-native-single)
  30000 pool-set-spin
  pool-active @ if
    pool-nw @ nw <> if
      pool-destroy
      nw pool-init
    then
  else
    nw pool-init
  then
  ['] gemv-q4-q8-forth-fused4     pool-set-kernel
  ['] gemv-q8_0-q8_0-forth-fused2 pool-q8-kernel !
  ['] gemv-q4_1-q8_1-forth-fused2 pool-q41-kernel !
  ['] gemv-f16-f32-forth-fused2   pool-f16-kernel !
  ['] gemv-bf16-f32-forth-fused2  pool-bf16-kernel !
  ['] gemm-q8_0-q8_0-forth-neon   pool-q8-gemm-kernel !
  ['] gemm-f16-f32-forth-neon     pool-f16-gemm-kernel !
  ['] gemm-bf16-f32-forth-neon    pool-bf16-gemm-kernel !
  ['] pool-gemv      is matvec-q4-q8
  ['] pool-gemv-q8_0 is op-matvec-q8_0
  ['] pool-gemv-q4_1 is op-matvec-q4_1
  s" op-matmul-q8_0" find-name ?dup if ['] pool-gemm-q8_0 swap name>interpret defer! then
  s" op-matvec-f16"  find-name ?dup if ['] pool-gemv-f16  swap name>interpret defer! then
  s" op-matmul-f16"  find-name ?dup if ['] pool-gemm-f16  swap name>interpret defer! then
  s" op-matvec-bf16" find-name ?dup if ['] pool-gemv-bf16 swap name>interpret defer! then
  s" op-matmul-bf16" find-name ?dup if ['] pool-gemm-bf16 swap name>interpret defer! then
  s" op-ssm-delta"   find-name ?dup if ['] pool-ssm-delta swap name>interpret defer! then
  s" op-ssm-conv"    find-name ?dup if ['] pool-ssm-conv  swap name>interpret defer! then

  \ 009I.5A / R002.C Step 1 — publish TIER-FUSED2 pooled contract records. The
  \ op-level tokens are the pool wrappers; dispatch tokens the concrete kernels
  \ (architecture section 2.4). Sanity assertion: the pool GEMM kernel slots must
  \ agree with the declared single-call tokens.
  pool-q8-gemm-kernel @ ['] gemm-q8_0-q8_0-forth-neon <>
  abort" 009I.5A: q8 pooled record / pool kernel mismatch"
  pool-f16-gemm-kernel @ ['] gemm-f16-f32-forth-neon <>
  abort" 009I.5A: f16 pooled record / pool kernel mismatch"
  pool-bf16-gemm-kernel @ ['] gemm-bf16-f32-forth-neon <>
  abort" 009I.5A: bf16 pooled record / pool kernel mismatch"

  kernel-contract-q8
  ['] pool-gemv-q8_0 ['] gemm-q8_0-q8_0-raw pool-q8-gemm-kernel @ ['] pool-gemm-q8_0 pool-q8-kernel
  s" pool-gemv-q8_0" s" pool-gemm-q8_0" contract-publish-pooled-fused2
  kernel-contract-f16
  ['] pool-gemv-f16 ['] gemm-f16-f32-raw pool-f16-gemm-kernel @ ['] pool-gemm-f16 pool-f16-kernel
  s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  kernel-contract-bf16
  ['] pool-gemv-bf16 ['] gemm-bf16-f32-raw pool-bf16-gemm-kernel @ ['] pool-gemm-bf16 pool-bf16-kernel
  s" pool-gemv-bf16" s" pool-gemm-bf16" contract-publish-pooled-fused2 ;

: forthbrain-parallel-off ( -- )
  ?matvec-quiescent
  pool-active @ if pool-destroy then
  forthbrain-use-native ;
[THEN]

s" forthbrain-use-r002-strict" find-name 0= [IF]
\ 009I.5B / R002.C Step 2 — explicit selection of the qualified strict-parity
\ BF16/FP16 GEMV candidates (`r002-bf16-f2-pw-ldnp`, `r002-f16-f2-pw-ldnp`).
\
\ Selection is explicit and reversible; the incumbent binding words
\ (`forthbrain-use-native`, `forthbrain-parallel-on`) remain the production
\ defaults and are never modified by these words. The batch gate, signature and
\ dispatch preconditions are untouched: selection changes only the two op GEMV
\ bindings (single mode) or the two pool GEMV slots (pooled mode), then
\ republishes the contract records so the declared concrete token matches the
\ live binding (R002.C E2). The GEMM tokens of both records remain the
\ incumbent fused2 pair, so prefill batching is retained and the GEMV/GEMM
\ execution pair stays numerically compatible.

: (r002-strict-publish-single) ( -- )
  kernel-contract-f16 ['] r002-f16-f2-pw-ldnp  ['] gemm-f16-f32-raw  ['] gemm-f16-f32-forth-neon
  s" r002-f16-f2-pw-ldnp" s" gemm-f16-f32-forth-neon" contract-publish-fused2
  kernel-contract-bf16 ['] r002-bf16-f2-pw-ldnp ['] gemm-bf16-f32-raw  ['] gemm-bf16-f32-forth-neon
  s" r002-bf16-f2-pw-ldnp" s" gemm-bf16-f32-forth-neon" contract-publish-fused2 ;

: (r002-strict-publish-pooled) ( -- )
  kernel-contract-f16
  ['] pool-gemv-f16 ['] gemm-f16-f32-raw pool-f16-gemm-kernel @ ['] pool-gemm-f16 pool-f16-kernel
  s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  kernel-contract-bf16
  ['] pool-gemv-bf16 ['] gemm-bf16-f32-raw pool-bf16-gemm-kernel @ ['] pool-gemm-bf16 pool-bf16-kernel
  s" pool-gemv-bf16" s" pool-gemm-bf16" contract-publish-pooled-fused2 ;

: forthbrain-use-r002-strict ( -- )
  ?matvec-quiescent
  pool-active @ if pool-destroy then
  (forthbrain-bind-native-single)
  ['] r002-f16-f2-pw-ldnp is op-matvec-f16
  ['] r002-bf16-f2-pw-ldnp is op-matvec-bf16
  (r002-strict-publish-single) ;

: forthbrain-parallel-r002-strict ( nw -- )
  dup 1 <= if drop forthbrain-use-r002-strict exit then
  forthbrain-parallel-on
  ['] r002-f16-f2-pw-ldnp pool-f16-kernel !
  ['] r002-bf16-f2-pw-ldnp pool-bf16-kernel !
  (r002-strict-publish-pooled) ;
[THEN]

s" forthbrain-use-r002-gemm" find-name 0= [IF]
\ 009I.5C / R002.C Step 3 — explicit selection of the qualified R002 BF16/FP16
\ batched GEMM optimizations (`r002-gemm-{f16,bf16}-raw` / `-forth-neon`),
\ standalone (`*-r002-gemm`) or composed with 009I.5B strict GEMV
\ (`*-r002-strict-gemm`).
\
\ Production defaults (`forthbrain-use-native`, `forthbrain-parallel-on`) and
\ 009I.5B strict GEMV selection (`*-r002-strict`) are untouched. All selection
\ words call `?matvec-quiescent` and republish TIER-FUSED2 contract records so
\ the batch gate and state signature reflect the live bindings.

: (r002-gemm-publish-single) ( strict? -- )
  { strict? }
  kernel-contract-f16
  strict? if ['] r002-f16-f2-pw-ldnp else ['] gemv-f16-f32-forth-fused2 then
  ['] r002-gemm-f16-raw ['] r002-gemm-f16-forth-neon
  strict? if s" r002-f16-f2-pw-ldnp" else s" gemv-f16-f32-forth-fused2" then
  s" r002-gemm-f16-forth-neon" contract-publish-fused2
  kernel-contract-bf16
  strict? if ['] r002-bf16-f2-pw-ldnp else ['] gemv-bf16-f32-forth-fused2 then
  ['] r002-gemm-bf16-raw ['] r002-gemm-bf16-forth-neon
  strict? if s" r002-bf16-f2-pw-ldnp" else s" gemv-bf16-f32-forth-fused2" then
  s" r002-gemm-bf16-forth-neon" contract-publish-fused2 ;

: (r002-gemm-publish-pooled) ( -- )
  kernel-contract-f16
  ['] pool-gemv-f16 ['] r002-gemm-f16-raw pool-f16-gemm-kernel @ ['] pool-gemm-f16 pool-f16-kernel
  s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  kernel-contract-bf16
  ['] pool-gemv-bf16 ['] r002-gemm-bf16-raw pool-bf16-gemm-kernel @ ['] pool-gemm-bf16 pool-bf16-kernel
  s" pool-gemv-bf16" s" pool-gemm-bf16" contract-publish-pooled-fused2 ;

\ Select bounded R002 BF16/FP16 batched GEMM in single-worker mode (incumbent GEMV).
\   Data stack:  ( -- )
\   FP stack:    ( -- )
\   Exceptions:  throws if worker pool is busy (?matvec-quiescent).
: forthbrain-use-r002-gemm ( -- )
  ?matvec-quiescent
  pool-active @ if pool-destroy then
  (forthbrain-bind-native-single)
  ['] r002-gemm-f16-forth-neon  is op-matmul-f16
  ['] r002-gemm-bf16-forth-neon is op-matmul-bf16
  false (r002-gemm-publish-single) ;

\ Select bounded R002 BF16/FP16 batched GEMM in pooled mode (incumbent GEMV).
\   Data stack:  ( nw -- )
\   FP stack:    ( -- )
\   Exceptions:  throws if worker pool is busy (?matvec-quiescent).
: forthbrain-parallel-r002-gemm ( nw -- )
  dup 1 <= if drop forthbrain-use-r002-gemm exit then
  forthbrain-parallel-on
  ['] r002-gemm-f16-forth-neon  pool-f16-gemm-kernel !
  ['] r002-gemm-bf16-forth-neon pool-bf16-gemm-kernel !
  (r002-gemm-publish-pooled) ;

\ Select 009I.5B strict GEMV + 009I.5C bounded GEMM in single-worker mode.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
\   Exceptions:  throws if worker pool is busy (?matvec-quiescent).
: forthbrain-use-r002-strict-gemm ( -- )
  forthbrain-use-r002-strict
  ['] r002-gemm-f16-forth-neon  is op-matmul-f16
  ['] r002-gemm-bf16-forth-neon is op-matmul-bf16
  true (r002-gemm-publish-single) ;

\ Select 009I.5B strict GEMV + 009I.5C bounded GEMM in pooled mode.
\   Data stack:  ( nw -- )
\   FP stack:    ( -- )
\   Exceptions:  throws if worker pool is busy (?matvec-quiescent).
: forthbrain-parallel-r002-strict-gemm ( nw -- )
  dup 1 <= if drop forthbrain-use-r002-strict-gemm exit then
  forthbrain-parallel-r002-strict
  ['] r002-gemm-f16-forth-neon  pool-f16-gemm-kernel !
  ['] r002-gemm-bf16-forth-neon pool-bf16-gemm-kernel !
  (r002-gemm-publish-pooled) ;
[THEN]

s" forthbrain-elem-on" find-name 0= [IF]
\ 009I.6 — Composable opt-in selection of Forth-authored ARM64 NEON elementwise
\ and normalization kernels (`op-rmsnorm`, `op-silu-mul`, `op-sigmoid-mul`,
\ `op-vec-add`). Default bindings remain portable incumbent until selected.

\ Restore portable incumbent elementwise and normalization bindings.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
\   Exceptions:  throws if worker pool is busy (?matvec-quiescent).
: forthbrain-elem-off ( -- )
  ?matvec-quiescent
  s" rms-norm-f32"    find-name ?dup if name>interpret s" op-rmsnorm"     find-name ?dup if name>interpret defer! else drop then then
  s" silu-mul-f32"    find-name ?dup if name>interpret s" op-silu-mul"    find-name ?dup if name>interpret defer! else drop then then
  s" sigmoid-mul-f32" find-name ?dup if name>interpret s" op-sigmoid-mul" find-name ?dup if name>interpret defer! else drop then then
  s" vec-add-f32"     find-name ?dup if name>interpret s" op-vec-add"     find-name ?dup if name>interpret defer! else drop then then ;

\ Select qualified native ARM64 NEON elementwise and normalization kernels,
\ composing cleanly with single-worker, pooled, /strict, and /gemm r002 modes.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
\   Exceptions:  throws if worker pool is busy or native backend is inactive.
: forthbrain-elem-on ( -- )
  ?matvec-quiescent
  native-backend-active @ 0= if
    s" elementwise: native backend is not active" exception throw
  then
  s" op-rmsnorm"  find-name ?dup if ['] rms-norm-f32-forth-neon swap name>interpret defer! then
  s" op-vec-add"  find-name ?dup if ['] vec-add-f32-forth-neon  swap name>interpret defer! then
  pool-active @ 0<> if
    s" pool-silu-mul" find-name ?dup if
      name>interpret s" op-silu-mul" find-name ?dup if name>interpret defer! else drop then
    else
      s" op-silu-mul" find-name ?dup if ['] silu-mul-f32-forth-neon swap name>interpret defer! then
    then
    s" pool-sigmoid-mul" find-name ?dup if
      name>interpret s" op-sigmoid-mul" find-name ?dup if name>interpret defer! else drop then
    else
      s" op-sigmoid-mul" find-name ?dup if ['] sigmoid-mul-f32-forth-neon swap name>interpret defer! then
    then
  else
    s" op-silu-mul"    find-name ?dup if ['] silu-mul-f32-forth-neon    swap name>interpret defer! then
    s" op-sigmoid-mul" find-name ?dup if ['] sigmoid-mul-f32-forth-neon swap name>interpret defer! then
  then ;
[THEN]
