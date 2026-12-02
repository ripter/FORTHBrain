\ Experiment 009H.1 — focused Forth driver for native Gated DeltaNet + convolution.
\
\ Prints machine-readable KEY=value lines. The Python acceptance test owns the
\ pass/fail thresholds; this driver only measures.
\
\ Sections:
\   1. Synthetic DeltaNet updates at 0.8B and 27B dimensions (including 3:1 heads)
\   2. Multi-step 27B-dimension recurrence
\   3. Synthetic depthwise causal convolution (kernel 1, 2, 4, 5)
\   4. Actual Qwen3.5-0.8B convolution weights
\   5. Modular backend registration / explicit activation / user preservation

require ../src/qwen35-recurrent.fs
require ../src/ssm-native.fs
require ../src/backends.fs

: maxdiff ( a b n -- ) ( F: -- d )
  { a b n } 0e n 0 do a i 4 * + sf@ b i 4 * + sf@ f- fabs fmax loop ;
: maxabs ( a n -- ) ( F: -- d )
  { a n } 0e n 0 do a i 4 * + sf@ fabs fmax loop ;
: f?nan ( F: x -- F: x flag ) fdup f= 0= ;
: fprint ( F: x -- ) fdup f?nan if fdrop ." NaN" else f. then ;
: fillv ( addr n seed -- )
  { a n s } n 0 do i s + 137 mod 31 - s>f 0.001e f* a i 4 * + sf! loop ;
: fill-decay ( addr n -- )
  { a n } n 0 do i s>f 0.00001e f* a i 8 * + df! loop ;

\ Run `steps` updates of the same vectors, portable vs native, on independent state.
 : delta-case ( nv nk sk steps tag-a tag-u -- )
  { nv nk sk steps ta tu | s1 s2 qv kv vv dv bv o1 o2 }
  nv sk * sk * 4 * allocate throw to s1
  nv sk * sk * 4 * allocate throw to s2
  nk sk * 4 * allocate throw to qv
  nk sk * 4 * allocate throw to kv
  nv sk * 4 * allocate throw to vv
  nv 8 * allocate throw to dv
  nv 4 * allocate throw to bv
  nv sk * 4 * allocate throw to o1
  nv sk * 4 * allocate throw to o2
  s1 nv sk * sk * 0 fillv  s2 nv sk * sk * 0 fillv
  qv nk sk * 1 fillv  kv nk sk * 2 fillv  vv nv sk * 3 fillv
  dv nv fill-decay  bv nv 4 fillv
  ta tu type ." _NV=" nv . ." _NK=" nk . ." _SK=" sk . ." _STEPS=" steps . cr
  steps 0 ?do
    s1 qv kv vv dv bv o1 nv nk sk ssm-delta-f32
    s2 qv kv vv dv bv o2 nv nk sk ssm-delta-f32-native
  loop
  ." DELTA_" ta tu type ." _OUT_MAXABS=" o1 o2 nv sk * maxdiff fprint cr
  ." DELTA_" ta tu type ." _STATE_MAXABS=" s1 s2 nv sk * sk * maxdiff fprint cr
  ." DELTA_" ta tu type ." _STATE_SCALE=" s1 nv sk * sk * maxabs fprint cr
  s1 free throw s2 free throw qv free throw kv free throw vv free throw
  dv free throw bv free throw o1 free throw o2 free throw ;

  : model-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;
model-path brain-open
q35-init q35r-init 8 q35r-alloc
0 s" ssm_conv1d.weight" q35-tid brain-tensor-data drop Constant MW
q35r-conv-dim @ Constant MCD
q35r-kernel @ Constant MKK
MCD 4 * allocate throw Constant MX
MCD 4 * allocate throw Constant MC1
MCD 4 * allocate throw Constant MC2
MCD MKK 1- * 4 * allocate throw Constant MH1
MCD MKK 1- * 4 * allocate throw Constant MH2
MCD MKK 1- * 4 * allocate throw Constant MN1
MCD MKK 1- * 4 * allocate throw Constant MN2
: conv-model ( -- )
  MX MCD 0 fillv  MH1 MCD MKK 1- * 1 fillv  MH2 MCD MKK 1- * 1 fillv
  ." CONV_MODEL_CD=" MCD . ." CONV_MODEL_K=" MKK . cr
  MX MH1 MC1 MN1 MW MCD MKK ssm-conv-f32
  MX MH2 MC2 MN2 MW MCD MKK ssm-conv-f32-forth-neon
  ." CONV_MODEL_OUT_MAXABS=" MC1 MC2 MCD maxdiff fprint cr
  ." CONV_MODEL_NEWHIST_MAXABS=" MN1 MN2 MCD MKK 1- * maxdiff fprint cr
  MX free throw MC1 free throw MC2 free throw MH1 free throw MH2 free throw
  MN1 free throw MN2 free throw
  q35r-free q35-free brain-close ;

\ --- 5. backend registration ------------------------------------------------
\ A user-defined replacement installed before package load must survive it.
: user-delta ( state q k v decay beta out nv nk sk -- ) 2drop 2drop 2drop 2drop 2drop ;
: user-conv  ( x hist out newhist w cd kk -- ) 2drop 2drop drop drop drop ;
' user-delta is op-ssm-delta
' user-conv  is op-ssm-conv
s" apple-arm64" backend-load Constant BACKEND_LOADED
: .flag ( f -- ) if 1 else 0 then . ;
: is-user-delta? ( -- f ) action-of op-ssm-delta ['] user-delta = ;
: is-user-conv?  ( -- f ) action-of op-ssm-conv  ['] user-conv  = ;
: is-port-nat-delta? ( -- f ) action-of op-ssm-delta ['] ssm-delta-f32-native = ;
: is-port-nat-conv?  ( -- f ) action-of op-ssm-conv  ['] ssm-conv-f32-forth-neon = ;
: is-port-delta? ( -- f ) action-of op-ssm-delta ['] ssm-delta-f32 = ;
: is-port-conv?  ( -- f ) action-of op-ssm-conv  ['] ssm-conv-f32  = ;
." BACKEND_LOADED=" BACKEND_LOADED .flag cr
." USER_DELTA_PRESERVED_ON_LOAD=" is-user-delta? .flag cr
." USER_CONV_PRESERVED_ON_LOAD=" is-user-conv? .flag cr
." PORTABLE_DELTA_NOT_ACTIVE=" is-port-delta? 0= .flag cr
s" ssm.delta.f32" s" op-ssm-delta" backend-activate-op Constant DELTA_ACT
s" ssm.conv.f32"  s" op-ssm-conv"  backend-activate-op Constant CONV_ACT
." DELTA_ACTIVATED=" DELTA_ACT .flag cr
." CONV_ACTIVATED=" CONV_ACT .flag cr
." DELTA_NATIVE_SELECTED=" is-port-nat-delta? .flag cr
." CONV_NATIVE_SELECTED=" is-port-nat-conv? .flag cr
' ssm-delta-f32 is op-ssm-delta
' ssm-conv-f32  is op-ssm-conv
." DELTA_RESTORED=" is-port-delta? .flag cr
." CONV_RESTORED=" is-port-conv? .flag cr

\ --- run measurement sections ----------------------------------------------
2 2 4 4 s" SMALL" delta-case
16 16 128 4 s" B08" delta-case
48 16 128 1 s" B27" delta-case
48 16 128 8 s" B27MULTI" delta-case

conv-model

." SSM_009H1_DRIVER_DONE" cr
." FINAL_DEPTH=" depth . cr
bye
