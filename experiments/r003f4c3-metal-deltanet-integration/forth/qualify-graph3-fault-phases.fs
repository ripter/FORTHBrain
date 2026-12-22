\ R003.F.4C.3 — graph=3 failure injection via bridge phases (FORTHBRAIN_METAL_FAIL).
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
Create p17 17 cells allot
: init-p 17 0 ?do 760 i 37 * + 5000 mod 100 + p17 i cells + ! loop ;

: body ( -- )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then 64 fb-load
  8 fb-set-workers
  fb-use-metal
  8 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-rec" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-reset p17 17 2 fb-generate-tokens drop ;

: main ( -- )
  { | d0 f0 caught }
  depth to d0 fdepth to f0
  init-p
  ['] body catch 0<> to caught
  cr ." FAULT_PHASE caught=" caught .
  ." live_grps_mid=" fb-gpu-live-groups .
  ." live_bufs_mid=" fb-gpu-live-buffers . cr
  fb-close
  ." live_bufs_closed=" fb-gpu-live-buffers .
  ." live_grps_closed=" fb-gpu-live-groups .
  ." depth=" depth d0 - . ." fdepth=" fdepth f0 - . cr ;
main bye
