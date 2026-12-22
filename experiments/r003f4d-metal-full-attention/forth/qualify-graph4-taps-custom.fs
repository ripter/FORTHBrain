\ R003.F.4D — graph=4 full-attention tap observation/intervention and custom
\ op/hook non-bypass qualification (0.8B and 27B).
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

Create p1 1 cells allot
760 p1 !
Create tok-tst 8 cells allot
0 Value nv
0 Value ctx
0 Value logits-ref
0 Value logits-tst
0 Value qdim
0 Value orig-attn-w
0 Value orig-sig-w
0 Value orig-rmsnorm-w
Variable ca-hits 0 ca-hits !
Variable cs-hits 0 cs-hits !
Variable cr-hits 0 cr-hits !
Variable cg-hits 0 cg-hits !

: diff32 ( a b n -- nd ) { a b n | nd } 0 to nd n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;
: tok-noop ( tok idx -- stop? ) 2drop false ;
: custom-attn-wrap ( q kl vl out pos nh nkv hd sbuf -- )
  { q kl vl out pos nh nkv hd sb }
  1 ca-hits +!
  q kl vl out pos nh nkv hd sb orig-attn-w execute ;
: custom-sigmoid-wrap ( x gate dst n -- )
  { x g dst n }
  1 cs-hits +!
  x g dst n orig-sig-w execute ;
: custom-rmsnorm-wrap ( x w y n -- ) ( F: eps -- )
  { x w y n }
  1 cr-hits +!
  x w y n orig-rmsnorm-w execute ;
: custom-gate-hook ( addr n -- )
  1 cg-hits +!
  2drop ;

: gen-p1 ( -- ) fb-reset p1 1 0 fb-generate-tokens drop ;
: copy-tst ( -- ) s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move ;
: copy-ref ( -- ) s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move ;
: obs-enable ( tap -- ) ctx swap -1 -1 s" gx-obs-enable-tap" dyn-xt execute ;
: obs-disable ( -- ) ctx s" gx-obs-disable" dyn-xt execute ;
: int-set-all ( tap elem op -- ) ( F: val -- ) { tap elem op }
  ctx tap -1 -1 elem op s" gx-int-set-tap" dyn-xt execute ;
: int-clear ( -- ) ctx s" gx-int-clear" dyn-xt execute ;

: main ( -- )
  { | ma mu nw d0 f0 sig0 sig1 sig2 d cnt d1 d2 splits0 splits1 waits0 waits1 }
  depth to d0 fdepth to f0
  s" G4_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" G4_WORKERS" 8 env-u to nw
  ma mu 128 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-full" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-model-vocab to nv
  s" gx-default-ctx" dyn-call0 to ctx
  s" q35-n-head" dyn-var@ s" q35-hd" dyn-var@ * to qdim
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst

  cr ." GC_START model=" ma mu type ." qdim=" qdim . ." graph=" fb-gpu-graph-mode$ type cr
  gen-p1 copy-ref

  \ 1. Full-attention tap 16 (ATTN-GATED) observation: exact logits, count=qdim,
  \    split instrumentation records the observation boundary.
  s" mt4-stat-tap-splits" dyn-call0 to splits0
  fb-last-gpu-sync-waits to waits0
  16 obs-enable
  gen-p1
  fb-last-gpu-sync-waits to waits1
  copy-tst
  logits-ref logits-tst nv diff32 to d
  ctx s" gx-obs-count" dyn-xt execute to cnt
  obs-disable
  s" mt4-stat-tap-splits" dyn-call0 to splits1
  cr ." TAP_OBS name=attn_gated tap=16 nelem=" cnt . ." expected=" qdim .
  ." logit_diffs=" d . ." waits_delta=" waits1 waits0 - .
  ." splits_delta=" splits1 splits0 - . cr

  \ 2. Full-attention tap 16 intervention changes logits; clearing restores.
  fb-last-gpu-sync-waits to waits0
  2.0e 16 0 2 int-set-all
  gen-p1
  fb-last-gpu-sync-waits to waits1
  copy-tst
  logits-ref logits-tst nv diff32 to d
  int-clear
  gen-p1
  copy-tst
  logits-ref logits-tst nv diff32 to d1
  cr ." TAP_INT name=attn_gated tap=16 effect_diffs=" d .
  ." restore_diffs=" d1 . ." waits_delta=" waits1 waits0 - . cr

  \ 3. Custom op-attn-cached binding must not be bypassed.
  gen-p1 copy-ref
  s" q35m-sig-matches?" dyn-call0 0<> to sig0
  s" op-attn-cached" dyn-xt defer@ to orig-attn-w
  ['] custom-attn-wrap s" op-attn-cached" dyn-xt defer!
  s" q35m-sig-matches?" dyn-call0 0<> to sig1
  0 ca-hits !
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  orig-attn-w s" op-attn-cached" dyn-xt defer!
  fb-reset
  s" q35m-sig-matches?" dyn-call0 0<> to sig2
  cr ." CUSTOM_ATTN hits=" ca-hits @ . ." logit_diffs=" d .
  ." sig_before=" sig0 . ." sig_after_bind=" sig1 . ." sig_after_restore=" sig2 . cr

  \ 4. Custom op-sigmoid-mul binding must not be bypassed.
  gen-p1 copy-ref
  s" op-sigmoid-mul" dyn-xt defer@ to orig-sig-w
  ['] custom-sigmoid-wrap s" op-sigmoid-mul" dyn-xt defer!
  0 cs-hits !
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d1
  orig-sig-w s" op-sigmoid-mul" dyn-xt defer!
  fb-reset
  cr ." CUSTOM_SIGMOID hits=" cs-hits @ . ." logit_diffs=" d1 . cr

  \ 5. Custom op-rmsnorm binding must not be bypassed.
  gen-p1 copy-ref
  s" op-rmsnorm" dyn-xt defer@ to orig-rmsnorm-w
  ['] custom-rmsnorm-wrap s" op-rmsnorm" dyn-xt defer!
  0 cr-hits !
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d2
  orig-rmsnorm-w s" op-rmsnorm" dyn-xt defer!
  fb-reset
  cr ." CUSTOM_RMSNORM hits=" cr-hits @ . ." logit_diffs=" d2 . cr

  \ 6. Legacy q35-attn-gate-hook must gracefully disable graph=4 full path.
  gen-p1 copy-ref
  ['] custom-gate-hook s" q35-attn-gate-hook" dyn-xt defer!
  0 cg-hits !
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d2
  ['] 2drop s" q35-attn-gate-hook" dyn-xt defer!
  fb-reset
  cr ." CUSTOM_GATE_HOOK hits=" cg-hits @ . ." logit_diffs=" d2 . cr

  fb-close
  ." GC_LIVE_BUFS_CLOSED=" fb-gpu-live-buffers .
  ." GC_LIVE_GRPS_CLOSED=" fb-gpu-live-groups .
  ." GC_DEPTH=" depth d0 - . ." GC_FDEPTH=" fdepth f0 - . cr
  logits-ref free throw logits-tst free throw
  ." GC_DONE" cr ;
main bye
