\ Experiment 009H — Focused Forth verification script for native FP16, BF16,
\ modular backend switching, user-override preservation, and native interventions.

require ../forthbrain.fs

: .flag ( f -- ) if 1 else 0 then . ;
: u32@ ( addr -- u32 ) l@ $ffffffff and ;
: f32-isnan-bits? ( u32 -- flag ) $7fffffff and $7f800000 u> ;
: u16-le! ( u16 addr -- ) 2dup c! swap 8 rshift swap 1+ c! ;

\ 1. Open Qwen3.5-0.8B in portable mode first (FORTHBRAIN_PORTABLE_CORE=1 in test env)
: qwen-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

qwen-path 32 fb-open

." PORTABLE_INIT_EXEC_KIND=" fb-execution-kind . cr
." AUTOTUNE_ABSENT=" s" at-tune" find-name 0= .flag cr
." SMOLLM2_ABSENT=" s" model-alloc" find-name 0= .flag cr
." NATIVE_F16_ABSENT_BEFORE_LOAD=" s" gemv-f16-f32-forth-fused2" find-name 0= .flag cr

\ Record portable baseline logits & greedy tokens for [9419] ("Hello")
Create prompt1 1 cells allot
9419 prompt1 !
fb-model-vocab 4 * allocate throw Constant port-logits-ref
fb-model-vocab 4 * allocate throw Constant test-logits-buf

fb-sampler-greedy
0 fb-set-stream
prompt1 1 2 fb-generate-tokens Constant port-gen-n
0 fb-last-token-id Constant port-tok0
1 fb-last-token-id Constant port-tok1

fb-reset
9419 port-logits-ref q35m-step

\ 2. Install a user-defined op-matvec-f16 BEFORE loading apple-arm64 backend!
Variable user-f16-calls 0 user-f16-calls !
: user-custom-f16 ( W x y M K -- )
  1 user-f16-calls +!
  gemv-f16-f32 ;

' user-custom-f16 is op-matvec-f16
s" apple-arm64" backend-load Constant apple-loaded
." APPLE_LOADED=" apple-loaded .flag cr
." USER_OP_PRESERVED_ON_BACKEND_LOAD=" action-of op-matvec-f16 ' user-custom-f16 = .flag cr
." Q8_STILL_PORTABLE_ON_BACKEND_LOAD=" action-of op-matvec-q8_0 ' gemv-q8_0-q8_0-scalar = .flag cr

\ 3. Explicit native activation invalidates existing cache; rebuild restores validity!
fb-use-native
." EXEC_KIND_AFTER_NATIVE=" fb-execution-kind . cr
." VALID_IMMEDIATELY_AFTER_NATIVE_SWITCH=" fb-cache-valid? .flag cr
fb-rebuild
." VALID_AFTER_NATIVE_REBUILD=" fb-cache-valid? .flag cr
." USED_AFTER_NATIVE_REBUILD=" fb-context-used . cr

\ Generate 2 greedy tokens natively
prompt1 1 2 fb-generate-tokens Constant nat-gen-n
0 fb-last-token-id Constant nat-tok0
1 fb-last-token-id Constant nat-tok1
." NATIVE_GREEDY_MATCH=" nat-gen-n port-gen-n = nat-tok0 port-tok0 = and nat-tok1 port-tok1 = and .flag cr

\ Record native logits for [9419]
fb-model-vocab 4 * allocate throw Constant nat-logits-ref
fb-reset
9419 nat-logits-ref q35m-step

\ 4. Neural programmability under native execution:
\    (a) User-defined op-matvec-f16 wrapper over native kernel is NOT bypassed
Variable user-nat-f16-calls 0 user-nat-f16-calls !
: count-native-f16 ( W x y M K -- )
  1 user-nat-f16-calls +!
  s" gemv-f16-f32-forth-fused2" evaluate ;
' count-native-f16 is op-matvec-f16
." VALID_AFTER_USER_OP_REPLACE=" fb-cache-valid? .flag cr
fb-reset
0 user-nat-f16-calls !
9419 test-logits-buf q35m-step
." USER_NAT_F16_CALLS=" user-nat-f16-calls @ . cr   \ 93 trunk + 1 vocab = 94!
fb-use-native
fb-reset

\    (b) Observation-only layer hook sees 24 layers and is bit-identical to native baseline
Variable obs-layers 0 obs-layers !
: obs-hook ( addr n layer -- ) 2drop drop 1 obs-layers +! ;
' obs-hook is q35m-layer-hook
." VALID_AFTER_OBS_HOOK=" fb-cache-valid? .flag cr
fb-reset
0 obs-layers !
9419 test-logits-buf q35m-step
: bytes-equal? ( a b n -- flag )
  { a b n }
  n 0 do a i + c@ b i + c@ <> if false unloop exit then loop
  true ;
." OBS_LAYERS=" obs-layers @ . cr
." OBS_BIT_IDENTICAL=" test-logits-buf nat-logits-ref fb-model-vocab 4 * bytes-equal? .flag cr

\    (c) Localized layer-6 intervention changes top-1 (11 -> 3709); restoring reproduces baseline bit-for-bit
: scale6-hook ( addr n layer -- )
  { addr n layer }
  layer 6 = if
    n 4 / 0 ?do addr i 4 * + dup sf@ 0.5e f* sf! loop
  then ;
' scale6-hook is q35m-layer-hook
fb-reset
9419 test-logits-buf q35m-step
test-logits-buf fb-model-vocab op-select-token Constant intv-top1
nat-logits-ref  fb-model-vocab op-select-token Constant base-top1
." BASE_TOP1=" base-top1 . ." INTV_TOP1=" intv-top1 . cr
." INTV_CHANGED_TOP1=" base-top1 intv-top1 <> .flag cr

' q35m-noop-layer-hook is q35m-layer-hook
fb-reset
9419 test-logits-buf q35m-step
." HOOK_RESTORED_BIT_IDENTICAL=" test-logits-buf nat-logits-ref fb-model-vocab 4 * bytes-equal? .flag cr

\ 5. Switch back to portable, rebuild/reset, verify exact bit-for-bit portable restoration!
fb-use-portable
." EXEC_KIND_AFTER_PORTABLE_RESTORE=" fb-execution-kind . cr
." VALID_IMMEDIATELY_AFTER_PORTABLE_SWITCH=" fb-cache-valid? .flag cr
fb-rebuild
." VALID_AFTER_PORTABLE_REBUILD=" fb-cache-valid? .flag cr
fb-reset
9419 test-logits-buf q35m-step
." PORTABLE_RESTORED_BIT_EXACT=" test-logits-buf port-logits-ref fb-model-vocab 4 * bytes-equal? .flag cr

\ 6. Exhaustive 65,536-pattern FP16 and BF16 decode checks
65536 2 * 4 + allocate throw Constant u16-buf
65536 4 *     allocate throw Constant f32-port
65536 4 *     allocate throw Constant f32-neon

: run-exhaustive-decodes ( -- )
  65536 0 do i u16-buf 2 + i 2 * + u16-le! loop
  u16-buf 2 + f32-port 65536 f16-row>f32
  u16-buf 2 + f32-neon 65536 s" f16-row>f32-forth-neon" evaluate
  0 { f16-bad }
  65536 0 do
    f32-port i 4 * + u32@ { bp }
    f32-neon i 4 * + u32@ { bn }
    i $7fff and $7c00 u> if
      bp f32-isnan-bits? 0= bn f32-isnan-bits? 0= or if f16-bad 1+ to f16-bad then
    else
      bp bn <> if f16-bad 1+ to f16-bad then
    then
  loop
  ." F16_65536_BAD=" f16-bad . cr

  u16-buf 2 + f32-port 65536 bf16-row>f32
  u16-buf 2 + f32-neon 65536 s" bf16-row>f32-forth-neon" evaluate
  0 { bf16-bad }
  65536 0 do
    f32-port i 4 * + u32@ { bp2 }
    f32-neon i 4 * + u32@ { bn2 }
    i $7fff and $7f80 u> if
      bp2 f32-isnan-bits? 0= bn2 f32-isnan-bits? 0= or if bf16-bad 1+ to bf16-bad then
    else
      bp2 bn2 <> if bf16-bad 1+ to bf16-bad then
    then
  loop
  ." BF16_65536_BAD=" bf16-bad . cr ;
run-exhaustive-decodes

u16-buf free throw
f32-port free throw
f32-neon free throw
port-logits-ref free throw
nat-logits-ref free throw
test-logits-buf free throw
fb-close
." FINAL_DEPTH=" depth . cr
." QWEN_NATIVE_009H_OK" cr
bye
