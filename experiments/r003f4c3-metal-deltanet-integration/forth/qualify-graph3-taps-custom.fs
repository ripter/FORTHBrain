\ R003.F.4C.3 — graph=3 linear taps, interventions, custom op non-bypass and
\ state signature invalidation.
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

Create p1 1 cells allot
760 p1 !
Create p2 2 cells allot
760 p2 !  760 p2 cell+ !
Create tok-tst 8 cells allot
0 Value nv
0 Value ctx
0 Value logits-ref
0 Value logits-tst
0 Value conv-dim
0 Value n-v
0 Value n-k
0 Value s-k
0 Value key-dim
0 Value value-dim
0 Value base-w
Variable cd-hits 0 cd-hits !
Variable cr-hits 0 cr-hits !
0 Value orig-delta-w
0 Value orig-rmsnorm-w

: diff32 ( a b n -- nd ) { a b n | nd } 0 to nd n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;
: tok-noop ( tok idx -- stop? ) 2drop false ;
: custom-delta-wrap ( state q k v decay beta out nv nk sk -- )
  { st q k v dv bp out nv nk sk }
  1 cd-hits +!
  st q k v dv bp out nv nk sk orig-delta-w execute ;
: custom-rmsnorm-wrap ( x w y n -- ) ( F: eps -- )
  { x w y n }
  1 cr-hits +!
  x w y n orig-rmsnorm-w execute ;

: gen-p1 ( -- ) fb-reset p1 1 0 fb-generate-tokens drop ;
: copy-tst ( -- ) s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move ;
: copy-ref ( -- ) s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move ;
: obs-enable ( tap -- ) ctx swap 0 0 s" gx-obs-enable-tap" dyn-xt execute ;
: obs-disable ( -- ) ctx s" gx-obs-disable" dyn-xt execute ;
: int-set ( tap elem op -- ) ( F: val -- ) { tap elem op }
  ctx tap 0 0 elem op s" gx-int-set-tap" dyn-xt execute ;
: int-clear ( -- ) ctx s" gx-int-clear" dyn-xt execute ;
: gen-p2 ( -- ) fb-reset p2 2 0 fb-generate-tokens drop ;
: test-g-int ( -- )
  { | d rd wint }
  gen-p2 copy-ref
  fb-last-gpu-sync-waits to base-w
  2.0e ctx 11 0 1 1 2 s" gx-int-set-tap" dyn-xt execute
  gen-p2
  fb-last-gpu-sync-waits to wint
  copy-tst
  logits-ref logits-tst nv diff32 to d
  ctx s" gx-int-clear" dyn-xt execute
  gen-p2
  copy-tst
  logits-ref logits-tst nv diff32 to rd
  gen-p1 copy-ref
  fb-last-gpu-sync-waits to base-w
  cr ." TAP_INT name=g_pos1 tap=11 effect_diffs=" d . ." restore_diffs=" rd .
  ." waits_delta=" wint base-w - . cr ;

: test-obs-tap { tap la lu rowlen | d cnt wobs }
  tap obs-enable
  gen-p1
  fb-last-gpu-sync-waits to wobs
  copy-tst
  logits-ref logits-tst nv diff32 to d
  ctx s" gx-obs-count" dyn-xt execute to cnt
  obs-disable
  cr ." TAP_OBS name=" la lu type ." tap=" tap . ." nelem=" cnt .
  ." expected=" rowlen . ." logit_diffs=" d .
  ." waits_delta=" wobs base-w - . cr ;

: test-int-tap { tap la lu rowlen | d rd wint }
  2.0e tap 1 2 int-set
  gen-p1
  fb-last-gpu-sync-waits to wint
  copy-tst
  logits-ref logits-tst nv diff32 to d
  int-clear
  gen-p1
  copy-tst
  logits-ref logits-tst nv diff32 to rd
  cr ." TAP_INT name=" la lu type ." tap=" tap .
  ." effect_diffs=" d . ." restore_diffs=" rd .
  ." waits_delta=" wint base-w - . cr ;

: main ( -- )
  { | ma mu nw d0 f0 sig0 sig1 sig2 sig3 d chains0 chains1 }
  depth to d0 fdepth to f0
  s" G3_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" G3_WORKERS" getenv dup 0> if s>number? 2drop else 2drop 8 then to nw
  ma mu 128 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-rec" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-model-vocab to nv
  s" gx-default-ctx" dyn-call0 to ctx
  s" q35r-conv-dim" dyn-var@ to conv-dim
  s" q35r-n-v" dyn-var@ to n-v
  s" q35r-n-k" dyn-var@ to n-k
  s" q35r-s-k" dyn-var@ to s-k
  n-k s-k * to key-dim
  n-v s-k * to value-dim
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst
  cr ." GI_START model=" ma mu type ." conv_dim=" conv-dim .
  ." nv=" n-v . ." nk=" n-k . ." sk=" s-k . cr

  gen-p1 copy-ref
  fb-last-gpu-sync-waits to base-w
  \ all 8 new linear taps: observation must not change logits and splits.
  8  s" pre_conv"  conv-dim test-obs-tap
  9  s" post_conv" conv-dim test-obs-tap
  10 s" beta"      n-v test-obs-tap
  11 s" g"         n-v test-obs-tap
  12 s" qk"        key-dim 2 * test-obs-tap
  13 s" attn"      value-dim test-obs-tap
  14 s" ssm_norm"  value-dim test-obs-tap
  15 s" gated"     value-dim test-obs-tap
  \ representative interventions must change logits and restore baseline
  15 s" gated"     value-dim test-int-tap
  test-g-int
  8  s" pre_conv"  conv-dim test-int-tap
  13 s" attn"      value-dim test-int-tap

  \ custom op bindings must never be bypassed (delegating wrappers preserve
  \ logits while forcing the incumbent CPU recurrent path).
  gen-p1 copy-ref
  s" q35m-sig-matches?" dyn-call0 0<> to sig0
  s" op-ssm-delta" dyn-xt defer@ to orig-delta-w
  ['] custom-delta-wrap s" op-ssm-delta" dyn-xt defer!
  s" q35m-sig-matches?" dyn-call0 0<> to sig1
  orig-delta-w s" op-ssm-delta" dyn-xt defer!
  s" q35m-sig-matches?" dyn-call0 0<> to sig2
  ['] custom-delta-wrap s" op-ssm-delta" dyn-xt defer!
  0 cd-hits !
  s" mt-rec-gpu-chains" dyn-xt execute @ to chains0
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  s" mt-rec-gpu-chains" dyn-xt execute @ to chains1
  orig-delta-w s" op-ssm-delta" dyn-xt defer!
  fb-reset
  cr ." CUSTOM_DELTA hits=" cd-hits @ . ." logit_diffs=" d .
  ." chains_delta=" chains1 chains0 - . ." sig_before=" sig0 .
  ." sig_after_bind=" sig1 . ." sig_after_restore=" sig2 . cr

  s" op-rmsnorm" dyn-xt defer@ to orig-rmsnorm-w
  ['] custom-rmsnorm-wrap s" op-rmsnorm" dyn-xt defer!
  0 cr-hits !
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  orig-rmsnorm-w s" op-rmsnorm" dyn-xt defer!
  fb-reset
  cr ." CUSTOM_RMSNORM hits=" cr-hits @ . ." logit_diffs=" d . cr

  \ int-gen signature invalidation and reset
  gen-p1
  s" q35m-sig-matches?" dyn-call0 0<> to sig0
  5.0e 13 1 2 int-set
  s" q35m-sig-matches?" dyn-call0 0<> to sig3
  int-clear
  fb-reset
  s" q35m-sig-matches?" dyn-call0 0<> to sig1
  cr ." SIG_INT before=" sig0 . ." after_set=" sig3 . ." after_reset=" sig1 . cr

  fb-close
  ." GI_LIVE_BUFS_CLOSED=" fb-gpu-live-buffers .
  ." GI_LIVE_GRPS_CLOSED=" fb-gpu-live-groups .
  ." GI_DEPTH=" depth d0 - . ." GI_FDEPTH=" fdepth f0 - . cr
  logits-ref free throw logits-tst free throw
  ." GI_DONE" cr ;
main bye
