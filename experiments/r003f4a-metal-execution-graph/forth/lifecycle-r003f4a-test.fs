\ R003.F.4A Q3 — Lifecycle, Fault Recovery, Cancellation, Fallback & Stack Balance Test
\ Invoked via tools/run_lifecycle_r003f4a.py with LC_MODE=normal|<fault-phase>.
require ../../../forthbrain.fs

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;
: dyn-xt ( a u -- xt )
  find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

Create p17 17 cells allot
Create p32 32 cells allot
: init-p
  17 0 ?do 760 i 37 * + 5000 mod 100 + p17 i cells + ! loop
  32 0 ?do 760 i 19 * + 5000 mod 100 + p32 i cells + ! loop ;

Variable cancel-count
: tok-noop ( tok idx -- stop? ) 2drop false ;
: cancel-after-2 ( tok idx -- stop? )
  swap drop 1 cancel-count +! 1 >= ;

: custom-silu-mul ( gate up out n -- )
  { g u o n }
  n 0 ?do
    g i 4 * + sf@ fdup fnegate fexp 1e f+ f/
    u i 4 * + sf@ f*
    o i 4 * + sf!
  loop ;

: diff-logits ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

: (fault-run-body) ( -- )
  8 fb-set-workers
  fb-use-metal
  8 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-on" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  p17 17 2 fb-generate-tokens drop ;

: run-fault-mode ( ma mu -- )
  { ma mu | caught d0 fd0 }
  depth to d0 fdepth to fd0
  init-p
  ma mu 128 fb-load
  ['] (fault-run-body) catch ?dup if
    1 to caught drop
  else 0 to caught then
  ." FAULT_CAUGHT=" caught .
  ." LIVE_GRPS_MID=" fb-gpu-live-groups .
  cr
  fb-gpu-live-groups 0= s" live groups must be 0 after fault" must
  fb-close
  fb-gpu-live-buffers 0= s" live buffers must be 0 after fault+close" must
  fb-gpu-live-groups 0= s" live groups must be 0 after fault+close" must
  depth d0 = fdepth fd0 = and s" stack balanced after fault" must
  ." LC_FAULT_PASS caught=" caught . cr ;

: run-normal-mode ( ma mu -- )
  { ma mu | d0 fd0 nv l0 l1 ch-b32 ch-fb alloc-a alloc-b ng }
  depth to d0 fdepth to fd0
  init-p
  ma mu 128 fb-load
  8 fb-set-workers
  fb-use-metal
  8 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-on" opt-run
  s" metal-use-bf16-auto" opt-run
  fb-sampler-greedy
  fb-model-vocab to nv
  nv 4 * allocate throw to l0
  nv 4 * allocate throw to l1

  \ 1. Cancellation during generation via fb-set-token-hook
  0 cancel-count !
  ['] cancel-after-2 fb-set-token-hook
  32 fb-set-batch-size
  fb-reset
  p17 17 10 fb-generate-tokens to ng
  ['] tok-noop fb-set-token-hook
  ng 2 = s" cancel after 2 tokens" must
  fb-gpu-live-groups 0= s" live groups 0 after cancel" must
  ." STEP cancel_ok=1 ngen=" ng . cr

  \ 2. B=32 <-> B=1 arena reuse without buffer growth
  fb-reset p32 32 2 fb-generate-tokens drop
  fb-last-gpu-graph-chains to ch-b32
  fb-gpu-live-buffers to alloc-a
  1 fb-set-batch-size
  fb-reset p17 1 2 fb-generate-tokens drop
  32 fb-set-batch-size
  fb-reset p32 32 2 fb-generate-tokens drop
  fb-gpu-live-buffers to alloc-b
  alloc-a alloc-b = s" B=32<->B=1 reuse must not leak buffers" must
  ." STEP reuse_ok=1 bufs=" alloc-b . ." chains_b32=" ch-b32 . cr

  \ 3. Context reset & incremental state invalidation
  fb-reset
  fb-invalidate
  fb-reset p17 17 2 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 l0 nv 4 * move
  ." STEP reset_inv_ok=1" cr

  \ 4. Custom op-silu-mul CPU fallback (must cleanly decline graph FFN chain)
  ['] custom-silu-mul s" op-silu-mul" dyn-xt defer!
  fb-reset p17 17 2 fb-generate-tokens drop
  fb-last-gpu-graph-chains to ch-fb
  ch-fb 0= s" custom op-silu-mul must bypass GPU FFN chain" must
  s" forthbrain-elem-on" opt-run
  ." STEP custom_silu_fallback_ok=1 chains=" ch-fb . cr

  \ 5. Backend switching round-trip (metal -> native -> portable -> metal)
  fb-use-native
  8 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  fb-reset p17 17 2 fb-generate-tokens drop
  fb-use-portable
  fb-reset p17 1 1 fb-generate-tokens drop
  fb-use-metal
  8 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-on" opt-run
  s" metal-use-bf16-auto" opt-run
  fb-reset p17 17 2 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 l1 nv 4 * move
  l0 l1 nv diff-logits 0= s" backend switch round-trip must preserve logits" must
  ." STEP backend_switch_ok=1" cr

  \ 6. Pending GPU work cleanup on manual gx-abort
  s" gx-default-ctx" dyn-call0 { ctx }
  ctx 1 s" gx-begin" dyn-xt execute
  ctx s" gx-ctx-quiescent?" dyn-xt execute 0= s" open gx-ctx must not be quiescent" must
  ctx s" gx-abort" dyn-xt execute
  ctx s" gx-ctx-quiescent?" dyn-xt execute s" aborted gx-ctx must be quiescent" must
  fb-gpu-live-groups 0= s" live groups 0 after gx-abort" must
  ." STEP gx_abort_ok=1" cr

  \ 7. Unload model and verify zero leaks & balanced stacks
  fb-close
  fb-gpu-live-buffers 0= s" live buffers 0 after close" must
  fb-gpu-live-groups 0= s" live groups 0 after close" must
  l0 free throw l1 free throw
  depth d0 = fdepth fd0 = and s" stack balanced" must
  ." LC_NORMAL_PASS live_bufs=0 live_grps=0 stack_balanced=1" cr ;

: main ( -- )
  s" LC_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then
  s" LC_MODE" getenv dup 0= if 2drop s" normal" then
  s" normal" str= if run-normal-mode else run-fault-mode then ;

main bye
