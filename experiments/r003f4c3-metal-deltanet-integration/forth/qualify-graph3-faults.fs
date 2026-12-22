\ R003.F.4C.3 — graph=3 cancellation, fault injection, reset recovery and
\ unload-with-outstanding-group lifecycle.
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: try0 ( xt -- flag ) catch 0<> ;

Create p1 1 cells allot
760 p1 !
Create p17 17 cells allot
Create p2 2 cells allot
760 p2 !  760 p2 4 + !
: init-p17 17 0 ?do 760 i 37 * + 5000 mod 100 + p17 i cells + ! loop ;
0 Value nv
0 Value ctx
0 Value logits-ref
0 Value logits-tst
Variable cancel-cnt 0 cancel-cnt !

: diff32 ( a b n -- nd ) { a b n | nd } 0 to nd n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;
: tok-noop ( tok idx -- stop? ) 2drop false ;
: cancel-after-2 ( tok idx -- stop? ) { tok idx } 1 cancel-cnt +! cancel-cnt @ 2 >= ;
: gen-p1 ( -- ) fb-reset p1 1 0 fb-generate-tokens drop ;
: gen-p1-noreset ( -- ) p1 1 0 fb-generate-tokens drop ;
: copy-tst ( -- ) s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move ;
: copy-ref ( -- ) s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move ;
: sync-state ( -- ) s" op-rec-state-sync" dyn-xt execute ;
: inc-fault ( -- ) p2 2 0 fb-generate-tokens-incremental drop ;

: main ( -- )
  { | ma mu nw d0 f0 caught ngen d }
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
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst
  gen-p1 copy-ref

  \ 1. fault download on explicit op-rec-state-sync while GPU owns state
  s" mt-fault-rec-download" dyn-xt execute 1 swap !
  ['] sync-state try0 to caught
  s" mt-fault-rec-download" dyn-xt execute 0 swap !
  cr ." FAULT_DL caught=" caught . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" ctx s" gx-ctx-quiescent?" dyn-xt execute . cr

  \ 2. fault upload: download to host (owner CPU), then incremental request
  \    reuses the host-owned state and must upload through the injected fault.
  gen-p1
  sync-state
  s" mt-fault-rec-upload" dyn-xt execute 1 swap !
  ['] inc-fault try0 to caught
  s" mt-fault-rec-upload" dyn-xt execute 0 swap !
  cr ." FAULT_UP caught=" caught . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" ctx s" gx-ctx-quiescent?" dyn-xt execute . cr

  \ 3. mid-layer fault during graph=3 encode, then clean reset/recovery
  fb-reset
  s" mt-fault-rec-midlayer" dyn-xt execute 1 swap !
  ['] gen-p1-noreset try0 to caught
  s" mt-fault-rec-midlayer" dyn-xt execute 0 swap !
  cr ." FAULT_MID caught=" caught . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" ctx s" gx-ctx-quiescent?" dyn-xt execute .
  ." owner=" ctx s" gx-rec-owner" dyn-xt execute . cr
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  ." MID_FAULT_RESET_DIFFS=" d . cr

  \ 4. state allocation fault through allocator cleanup path
  fb-reset
  ctx s" gx-rec-destroy" dyn-xt execute
  s" gx-fault-rec-alloc" dyn-xt execute 1 swap !
  ['] gen-p1-noreset try0 to caught
  s" gx-fault-rec-alloc" dyn-xt execute 0 swap !
  cr ." FAULT_ALLOC caught=" caught . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" ctx s" gx-ctx-quiescent?" dyn-xt execute . cr
  gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  ." ALLOC_FAULT_RESET_DIFFS=" d . cr

  \ 5. cancellation at token boundary, then reset/replay
  0 cancel-cnt !
  ['] cancel-after-2 fb-set-token-hook
  fb-reset p17 17 10 fb-generate-tokens to ngen
  ['] tok-noop fb-set-token-hook
  cr ." CANCEL ngen=" ngen . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" ctx s" gx-ctx-quiescent?" dyn-xt execute . cr
  fb-reset p17 17 3 fb-generate-tokens drop copy-tst
  s" metal-use-graph-off" opt-run
  fb-reset p17 17 3 fb-generate-tokens drop copy-ref
  s" metal-use-graph-rec" opt-run
  logits-ref logits-tst nv diff32 to d
  ." CANCEL_RESET_DIFFS=" d . cr

  \ 6. model unload with outstanding open command group
  fb-reset
  gen-p1
  ctx 13 s" gx-begin" dyn-xt execute
  fb-close
  cr ." UNLOAD_OPEN_GROUP live_bufs=" fb-gpu-live-buffers .
  ." live_grps=" fb-gpu-live-groups .
  ." depth=" depth d0 - . ." fdepth=" fdepth f0 - . cr
  logits-ref free throw logits-tst free throw
  ." GF_DONE" cr ;
main bye
