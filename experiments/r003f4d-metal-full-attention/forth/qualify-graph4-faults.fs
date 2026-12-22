\ R003.F.4D — graph=4 cancellation (prefill/decode), KV upload/download/mid-attn/
\ allocation fault injection, recovery, and unload-with-open-group lifecycle.
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: try0 ( xt -- flag ) catch 0<> ;
: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

Create p1 1 cells allot
760 p1 !
Create p17 17 cells allot
Create p2 2 cells allot
760 p2 !  760 p2 cell+ !
: init-p17 17 0 ?do 760 i 37 * + 5000 mod 100 + p17 i cells + ! loop ;
0 Value nv
0 Value ctx
0 Value logits-ref
0 Value logits-tst
0 Value logits-alt
Variable cancel-cnt 0 cancel-cnt !

: diff32 ( a b n -- nd ) { a b n | nd } 0 to nd n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;
: tok-noop ( tok idx -- stop? ) 2drop false ;
: cancel-after-2 ( tok idx -- stop? ) { tok idx } 1 cancel-cnt +! cancel-cnt @ 2 >= ;
: cancel-prefill-hook ( phase done total -- )
  { ph dn tot } ph 4 = dn 1 >= and if 77 throw then ;
: gen-p1 ( -- ) fb-reset p1 1 0 fb-generate-tokens drop ;
: gen-p1-noreset ( -- ) p1 1 0 fb-generate-tokens drop ;
: copy-tst ( -- ) s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move ;
: copy-ref ( -- ) s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move ;
: sync-all ( -- ) s" mt4-kv-sync-all" opt-run ;
: inc-fault ( -- ) p2 2 0 fb-generate-tokens-incremental drop ;
: direct-upload ( -- )
  s" g4-default-ctx" dyn-call0 0 1 s" g4-kv-upload-layer" dyn-xt execute ;
: try-direct-upload ( -- flag ) ['] direct-upload catch 0<> ;
: quiescent? ( -- flag ) ctx s" gx-ctx-quiescent?" dyn-xt execute 0<> ;

: setup-model ( mu ma nw -- )
  { ma mu nw | ma2 mu2 }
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
  s" gx-default-ctx" dyn-call0 to ctx ;

: main ( -- )
  { | ma mu nw d0 f0 caught ngen d n0 n1 }
  depth to d0 fdepth to f0
  s" G4_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" G4_WORKERS" 8 env-u to nw
  init-p17
  ma mu nw setup-model
  fb-model-vocab to nv
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst
  nv 4 * allocate throw to logits-alt
  gen-p1 copy-ref

  \ 1. KV download fault while GPU owns persistent KV.
  s" mt4-kv-downloads" dyn-xt execute 0 swap !
  s" mt4-fault-kv-download" dyn-xt execute 1 swap !
  ['] sync-all try0 to caught
  s" mt4-fault-kv-download" dyn-xt execute 0 swap !
  cr ." FAULT_DL caught=" caught . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" quiescent? if 1 else 0 then . cr
  fb-reset gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  ." FAULT_DL_RECOVER_DIFFS=" d . cr

  \ 2. KV upload fault: state on CPU. The model incremental path attempts
  \    upload when it starts a new GPU group (0.8B); when an earlier linear
  \    group is already open (27B), eligibility falls back to CPU, so also
  \    exercise the owned-layer upload helper directly under the same fault.
  gen-p1
  sync-all
  s" mt4-kv-uploads" dyn-xt execute 0 swap !
  s" mt4-fault-kv-upload" dyn-xt execute 1 swap !
  ['] inc-fault try0 to caught
  try-direct-upload to n0
  s" mt4-fault-kv-upload" dyn-xt execute 0 swap !
  cr ." FAULT_UP caught=" caught . ." direct_caught=" n0 . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" quiescent? if 1 else 0 then .
  ." upload_attempts=" s" mt4-kv-uploads" dyn-xt execute @ . cr
  fb-reset gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  ." FAULT_UP_RECOVER_DIFFS=" d . cr
  \ Confirm upload helper succeeds once fault is cleared.
  fb-reset gen-p1
  sync-all
  s" mt4-kv-uploads" dyn-xt execute 0 swap !
  ['] direct-upload try0 to caught
  cr ." UPLOAD_OK caught=" caught .
  ." upload_attempts=" s" mt4-kv-uploads" dyn-xt execute @ . cr

  \ 3. Mid-attention fault during encode.
  fb-reset
  s" mt4-fault-attn-mid" dyn-xt execute 1 swap !
  ['] gen-p1-noreset try0 to caught
  s" mt4-fault-attn-mid" dyn-xt execute 0 swap !
  cr ." FAULT_MID caught=" caught . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" quiescent? if 1 else 0 then . cr
  fb-reset gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  ." MID_FAULT_RESET_DIFFS=" d . cr

  \ 4. Decode cancellation at generated token boundary, then reset/replay.
  0 cancel-cnt !
  ['] cancel-after-2 fb-set-token-hook
  fb-reset p17 17 10 fb-generate-tokens to ngen
  ['] tok-noop fb-set-token-hook
  cr ." CANCEL_DECODE ngen=" ngen . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" quiescent? if 1 else 0 then . cr
  fb-reset p17 17 3 fb-generate-tokens drop copy-tst
  s" metal-use-graph-rec" opt-run
  fb-reset p17 17 3 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 logits-alt nv 4 * move
  s" metal-use-graph-full" opt-run
  logits-alt logits-tst nv diff32 to d
  ." CANCEL_DECODE_RESET_DIFFS=" d . cr

  \ 5. Prefill cancellation through progress callback, then replay recovery.
  fb-reset
  ['] cancel-prefill-hook fb-set-progress
  ['] gen-p1-noreset try0 to caught
  fb-progress-off
  cr ." CANCEL_PREFILL caught=" caught . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" quiescent? if 1 else 0 then . cr
  fb-reset gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  ." CANCEL_PREFILL_RESET_DIFFS=" d . cr

  \ 6. Reload cleanly, inject KV allocation fault before first graph=4 use.
  fb-close
  cr ." PRE_RELOAD_LIVE_BUFS=" fb-gpu-live-buffers .
  ." PRE_RELOAD_LIVE_GRPS=" fb-gpu-live-groups . cr
  ma mu nw setup-model
  s" mt4-fault-kv-alloc" dyn-xt execute 1 swap !
  ['] gen-p1-noreset try0 to caught
  s" mt4-fault-kv-alloc" dyn-xt execute 0 swap !
  cr ." FAULT_ALLOC caught=" caught . ." live_grps=" fb-gpu-live-groups .
  ." quiescent=" quiescent? if 1 else 0 then . cr
  fb-reset gen-p1 copy-tst
  logits-ref logits-tst nv diff32 to d
  ." ALLOC_FAULT_RESET_DIFFS=" d . cr

  \ 7. Model unload with an outstanding open command group.
  fb-reset gen-p1
  ctx 13 s" gx-begin" dyn-xt execute
  fb-close
  cr ." UNLOAD_OPEN_GROUP live_bufs=" fb-gpu-live-buffers .
  ." live_grps=" fb-gpu-live-groups .
  ." depth=" depth d0 - . ." fdepth=" fdepth f0 - . cr
  logits-ref free throw logits-tst free throw logits-alt free throw
  ." GF4_DONE" cr ;
main bye
