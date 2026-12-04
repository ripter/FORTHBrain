\ FORTHBrain Experiment R001.2 — State validity, invalidation, replay, and hook check
\ for the selectable reference-compatible DeltaNet and recurrent primitives.
\ Uses Qwen3.5-0.8B (fast) and verifies:
\   1. Default precision-preserving bindings are untouched at startup.
\   2. Switching each deferred boundary invalidates q35r-valid? and q35m-valid?.
\   3. Invalid state rejects execution; reset restores validity and deterministic replay.
\   4. Hooks (q35r-conv-hook, q35-ffn-act-hook) fire and intervene under reference-compatible mode.
\   5. Switching back to portable restores bit-identical default outputs.

require ../src/qwen35-model.fs

: env-req ( ca u -- ca2 u2 )
  getenv dup 0= if s" missing env" exception throw then ;

Variable fails 0 fails !
: check ( flag ca u -- )
  rot if 2drop else ." FAIL: " type cr 1 fails +! then ;

Variable conv-hook-calls 0 conv-hook-calls !
Variable ffn-hook-calls  0 ffn-hook-calls !
: count-conv-hook ( addr n -- ) 2drop 1 conv-hook-calls +! ;
: count-ffn-hook  ( addr n -- ) 2drop 1 ffn-hook-calls +! ;
: perturb-conv-hook ( addr n -- )
  drop dup sf@ 1.0e f+ sf! 1 conv-hook-calls +! ;

: buf= ( a b n -- flag )
  0 ?do over i + c@ over i + c@ <> if 2drop false unloop exit then loop
  2drop true ;

: main ( -- )
  s" FB_SMALL_MODEL" env-req brain-open
  q35m-init
  8 q35m-alloc

  \ 1. Default bindings check
  action-of op-ssm-delta   ['] ssm-delta-f32 =   s" default op-ssm-delta"   check
  action-of op-ssm-conv    ['] ssm-conv-f32 =    s" default op-ssm-conv"    check
  action-of op-ssm-l2      ['] ssm-l2-f32 =      s" default op-ssm-l2"      check
  action-of op-ssm-sigmoid ['] ssm-sigmoid-f32 = s" default op-ssm-sigmoid" check
  action-of op-ssm-gate    ['] ssm-gate-f32 =    s" default op-ssm-gate"    check
  action-of op-rmsnorm     ['] rms-norm-f32 =    s" default op-rmsnorm"     check
  action-of op-silu-mul    ['] silu-mul-f32 =    s" default op-silu-mul"    check

  \ Step one token in default mode and save hidden
  q35-d-model @ 4 * allocate throw { h-def1 }
  q35-d-model @ 4 * allocate throw { h-def2 }
  q35-d-model @ 4 * allocate throw { h-ref1 }
  q35-d-model @ 4 * allocate throw { h-ref2 }
  q35-d-model @ 4 * allocate throw { h-pert }

  760 0 q35m-step
  q35m-hidden drop h-def1 q35-d-model @ 4 * move
  q35m-valid? s" valid after default step" check

  \ 2. Verify EACH new deferred boundary invalidates both q35r-valid? and q35m-valid?
  q35m-use-delta-ggml
  q35r-valid? 0= s" op-ssm-delta invalidates q35r" check
  q35m-valid? 0= s" op-ssm-delta invalidates q35m" check
  \ Stepping while invalid must throw
  760 0 ['] q35m-step catch 0<> s" invalid state rejects q35m-step" check
  2drop
  q35m-reset
  q35m-valid? s" reset restores validity after delta switch" check

  q35m-use-conv-ggml
  q35r-valid? 0= s" op-ssm-conv invalidates q35r" check
  q35m-valid? 0= s" op-ssm-conv invalidates q35m" check
  q35m-reset

  q35m-use-l2-ggml
  q35r-valid? 0= s" op-ssm-l2 invalidates q35r" check
  q35m-valid? 0= s" op-ssm-l2 invalidates q35m" check
  q35m-reset

  q35m-use-ssm-gates-ggml
  q35r-valid? 0= s" op-ssm-sigmoid/gate invalidates q35r" check
  q35m-valid? 0= s" op-ssm-sigmoid/gate invalidates q35m" check
  q35m-reset

  q35m-use-rmsnorm-ggml-exact
  q35r-valid? 0= s" op-rmsnorm ggml-exact invalidates q35r" check
  q35m-valid? 0= s" op-rmsnorm ggml-exact invalidates q35m" check
  q35m-reset

  q35m-use-silu-ggml
  q35r-valid? 0= s" op-silu-mul ggml invalidates q35r" check
  q35m-valid? 0= s" op-silu-mul ggml invalidates q35m" check
  q35m-reset

  q35m-use-sigmoid-mul-ggml
  q35-kv-valid? 0= s" op-sigmoid-mul ggml invalidates q35-kv" check
  q35m-valid? 0= s" op-sigmoid-mul ggml invalidates q35m" check
  q35m-reset

  \ 3. Full reference-compatible mode deterministic replay
  q35m-use-reference-compatible
  q35m-reset
  760 0 q35m-step
  q35m-hidden drop h-ref1 q35-d-model @ 4 * move
  q35m-reset
  760 0 q35m-step
  q35m-hidden drop h-ref2 q35-d-model @ 4 * move
  h-ref1 h-ref2 q35-d-model @ 4 * buf= s" ref-compat replay bit-identical" check

  \ 4. Hooks under reference-compatible mode
  ['] count-conv-hook is q35r-conv-hook
  ['] count-ffn-hook  is q35-ffn-act-hook
  q35m-reset
  0 conv-hook-calls !  0 ffn-hook-calls !
  760 0 q35m-step
  conv-hook-calls @ q35r-n-linear @ = s" conv hook fired on every recurrent layer" check
  ffn-hook-calls @ q35-n-layer @ =    s" ffn hook fired on every layer" check
  q35m-hidden drop h-ref2 q35-d-model @ 4 * move
  h-ref1 h-ref2 q35-d-model @ 4 * buf= s" counting hooks preserve output bit-exact" check

  \ Intervention hook changes output; removing restores bit-exact output
  ['] perturb-conv-hook is q35r-conv-hook
  q35m-reset
  760 0 q35m-step
  q35m-hidden drop h-pert q35-d-model @ 4 * move
  h-ref1 h-pert q35-d-model @ 4 * buf= 0= s" intervention hook alters output" check

  ['] 2drop is q35r-conv-hook
  ['] 2drop is q35-ffn-act-hook
  q35m-reset
  760 0 q35m-step
  q35m-hidden drop h-ref2 q35-d-model @ 4 * move
  h-ref1 h-ref2 q35-d-model @ 4 * buf= s" removing intervention restores bit-exact output" check

  \ 5. Switching back to default portable reproduces original default output bit-for-bit
  q35m-use-portable
  bf16-act-preserve
  q35m-reset
  760 0 q35m-step
  q35m-hidden drop h-def2 q35-d-model @ 4 * move
  h-def1 h-def2 q35-d-model @ 4 * buf= s" restoring portable matches original default bit-exact" check

  h-pert free throw h-ref2 free throw h-ref1 free throw h-def2 free throw h-def1 free throw
  q35m-free brain-close
  ." R001_2_STATE_FAILS=" fails @ . cr
  fails @ 0<> if 1 (bye) then ;

main bye
