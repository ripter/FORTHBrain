\ R003.G.2A — graph=4 activation observation and SET/ADD/MUL intervention
\ compatibility on the attention-gated output tap (tap 16) with the optimized
\ vsum selector. Confirms observation is non-perturbing and each intervention
\ mutates logits and restores exact baseline after clearing.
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
0 Value nv
0 Value ctx
0 Value logits-ref
0 Value logits-tst
0 Value qdim
Variable vin

: tok-noop ( tok idx -- stop? ) 2drop false ;
: diff32 ( a b n -- nd ) { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;
: gen-p1 ( -- ) fb-reset p1 1 0 fb-generate-tokens drop ;
: copy-tst ( -- ) s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move ;
: copy-ref ( -- ) s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move ;
: obs-enable ( tap -- ) ctx swap -1 -1 s" gx-obs-enable-tap" dyn-xt execute ;
: obs-disable ( -- ) ctx s" gx-obs-disable" dyn-xt execute ;
: int-set ( tap elem op -- ) ( F: val -- ) { tap elem op }
  ctx tap -1 -1 elem op s" gx-int-set-tap" dyn-xt execute ;
: int-clear ( -- ) ctx s" gx-int-clear" dyn-xt execute ;

: test-op ( op name-a name-u -- )
  { op na nu | d rd }
  fb-sampler-greedy
  2.0e 16 0 op int-set
  gen-p1
  copy-tst
  logits-ref logits-tst nv diff32 to d
  int-clear
  gen-p1
  copy-tst
  logits-ref logits-tst nv diff32 to rd
  cr ." INT_OP name=" na nu type ."  tap=16 elem=0 op=" op .
  ."  effect_diffs=" d . ." restore_diffs=" rd . cr ;

: main ( -- )
  { | ma mu nw d0 f0 d cnt }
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
  s" metal-use-vsum-optimized" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-model-vocab to nv
  s" gx-default-ctx" dyn-call0 to ctx
  s" q35-n-head" dyn-var@ s" q35-hd" dyn-var@ * to qdim
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst
  cr ." INT_START model=" ma mu type ."  qdim=" qdim . ."  vsum=" fb-gpu-vsum$ type cr
  gen-p1 copy-ref
  16 obs-enable
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  ctx s" gx-obs-count" dyn-xt execute to cnt
  obs-disable
  cr ." INT_OBS name=attn_gated tap=16 nelem=" cnt . ." expected=" qdim .
  ." logit_diffs=" d . cr
  0 s" mul" test-op
  1 s" add" test-op
  2 s" set" test-op
  fb-close
  ." INT_LIVE_BUFS_CLOSED=" fb-gpu-live-buffers .
  ." INT_LIVE_GRPS_CLOSED=" fb-gpu-live-groups .
  ." INT_DEPTH=" depth d0 - . ." INT_FDEPTH=" fdepth f0 - . cr
  logits-ref free throw logits-tst free throw
  ." INT_DONE" cr ;

main bye
