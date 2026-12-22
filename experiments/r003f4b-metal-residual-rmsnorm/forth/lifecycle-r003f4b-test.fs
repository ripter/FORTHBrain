\ R003.F.4B Lifecycle, Fault Recovery, Multi-Context Isolation, Aliasing,
\ Cancellation, Custom Op Fallback & CPU-Only Startup Qualification (Section 12)
\ Invoked via tools/run_lifecycle_r003f4b.py with LC_MODE=normal|cpu_only|<fault-phase>.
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

Variable custom-add-hits
Variable custom-norm-hits
0 Value saved-vec-add
0 Value saved-rmsnorm

: custom-vec-add ( a b c n -- )
  1 custom-add-hits +!
  saved-vec-add execute ;

: custom-rmsnorm ( x w y n -- ) ( F: eps -- )
  1 custom-norm-hits +!
  saved-rmsnorm execute ;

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
  s" metal-use-graph-layer" opt-run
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
  cr ." FAULT_CAUGHT=" caught .
  ." LIVE_GRPS_MID=" fb-gpu-live-groups . cr
  fb-gpu-live-groups 0= s" live groups must be 0 after fault" must
  fb-close
  fb-gpu-live-buffers 0= s" live buffers must be 0 after fault+close" must
  fb-gpu-live-groups 0= s" live groups must be 0 after fault+close" must
  depth d0 = fdepth fd0 = and s" stack balanced after fault" must
  ." LC_FAULT_PASS caught=" caught . cr ;

: run-cpu-only-mode ( ma mu -- )
  { ma mu | d0 fd0 ng }
  depth to d0 fdepth to fd0
  init-p
  ma mu 64 fb-load
  fb-use-portable
  fb-sampler-greedy
  p17 2 1 fb-generate-tokens to ng
  ng 1 = s" cpu-only portable generation" must
  fb-close
  depth d0 = fdepth fd0 = and s" stack balanced in cpu-only mode" must
  cr ." LC_CPU_ONLY_PASS ngen=" ng . cr ;

\ Isolated multi-context, invalid-slot, unallocated-slot, and unsafe-aliasing checks
: test-gx-guards-and-isolation ( -- )
  { | dev c1 c2 bufs0 bufs1 caught a1 b1 o1 o2 }
  s" mt-device" dyn-call0 to dev
  fb-gpu-live-buffers to bufs0

  \ 1. Two independent gx-ctx instances executing interleaved vec_add ops
  dev s" gx-ctx-create" dyn-xt execute to c1
  dev s" gx-ctx-create" dyn-xt execute to c2
  64 4 * allocate throw to a1
  64 4 * allocate throw to b1
  64 4 * allocate throw to o1
  64 4 * allocate throw to o2
  64 0 ?do
    i s>f a1 i 4 * + sf!
    i 2 * s>f b1 i 4 * + sf!
  loop
  \ Upload into c1 (slots 7,8) and c2 (slots 7,8) independently
  c1 7 a1 256 s" gx-upload-slot" dyn-xt execute
  c1 8 b1 256 s" gx-upload-slot" dyn-xt execute
  c1 9    256 s" gx-ensure-slot" dyn-xt execute
  c2 7 b1 256 s" gx-upload-slot" dyn-xt execute
  c2 8 b1 256 s" gx-upload-slot" dyn-xt execute
  c2 9    256 s" gx-ensure-slot" dyn-xt execute
  c1 1 s" gx-begin" dyn-xt execute
  c2 2 s" gx-begin" dyn-xt execute
  c1 s" mt-pipe-vec-add" dyn-call0 7 8 9 64 s" gx-rec-vec-add" dyn-xt execute
  c2 s" mt-pipe-vec-add" dyn-call0 7 8 9 64 s" gx-rec-vec-add" dyn-xt execute
  c1 s" gx-sync" dyn-xt execute
  c2 s" gx-sync" dyn-xt execute
  c1 9 o1 256 s" gx-download-slot" dyn-xt execute
  c2 9 o2 256 s" gx-download-slot" dyn-xt execute
  o1 5 4 * + sf@ 15.0e f= s" c1 isolated vec_add result" must
  o2 5 4 * + sf@ 20.0e f= s" c2 isolated vec_add result" must

  \ 2. Invalid slot index (-1 and 16) rejected
  c1 -1 s" gx-check-slot" dyn-xt catch if 2drop 1 to caught else 0 to caught then
  caught 1 = s" negative slot index must throw" must
  c1 16 s" gx-check-slot" dyn-xt catch if 2drop 1 to caught else 0 to caught then
  caught 1 = s" out-of-range slot index must throw" must

  \ 3. Unallocated slot reference (slot 15 never allocated on c1) rejected
  c1 15 s" gx-check-slot" dyn-xt catch if 2drop 1 to caught else 0 to caught then
  caught 1 = s" unallocated slot reference must throw" must

  \ 4. Unsafe partial overlapping host aliasing rejected; exact aliasing accepted
  a1 a1 64 s" gx-check-no-partial-overlap" dyn-xt execute
  a1 a1 4 + 64 s" gx-check-no-partial-overlap" dyn-xt catch if
    2drop drop 1 to caught
  else 0 to caught then
  caught 1 = s" partial overlapping buffer must throw" must

  \ 5. Unsafe nonzero-offset in-place RMSNorm aliasing rejected & auto-aborts pending group
  c1 1 s" gx-begin" dyn-xt execute
  1e-6 c1 s" mt-pipe-rmsnorm" dyn-call0 7 16 c1 8 s" gx-slot-buf" dyn-xt execute 0 7 1 16
  s" gx-rec-rmsnorm" dyn-xt catch if
    2drop 2drop 2drop 2drop drop fdrop 1 to caught
  else 0 to caught then
  caught 1 = s" nonzero-offset in-place rmsnorm must throw" must
  c1 s" gx-ctx-quiescent?" dyn-xt execute s" c1 auto-aborted after exception" must

  \ 6. Destroy both contexts and confirm zero leaked buffers/groups
  c1 s" gx-ctx-destroy" dyn-xt execute
  c2 s" gx-ctx-destroy" dyn-xt execute
  fb-gpu-live-buffers to bufs1
  bufs0 bufs1 = s" multi-context destroy must return live buffers to baseline" must
  fb-gpu-live-groups 0= s" multi-context destroy must leave 0 live groups" must
  a1 free throw b1 free throw o1 free throw o2 free throw
  cr ." STEP gx_guards_isolation_ok=1" cr ;

: run-normal-mode ( ma mu -- )
  { ma mu | d0 fd0 nv l0 l1 ch-b32 alloc-a alloc-b ng w-base }
  depth to d0 fdepth to fd0
  init-p
  ma mu 128 fb-load
  8 fb-set-workers
  fb-use-metal
  8 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-layer" opt-run
  s" metal-use-bf16-auto" opt-run
  fb-sampler-greedy
  fb-model-vocab to nv
  nv 4 * allocate throw to l0
  nv 4 * allocate throw to l1
  s" op-vec-add" dyn-xt defer@ to saved-vec-add
  s" op-rmsnorm" dyn-xt defer@ to saved-rmsnorm

  \ 0. Multi-context isolation, invalid/unallocated slot & unsafe aliasing guards
  test-gx-guards-and-isolation

  \ 1. Cancellation during generation via fb-set-token-hook
  0 cancel-count !
  ['] cancel-after-2 fb-set-token-hook
  32 fb-set-batch-size
  fb-reset
  p17 17 10 fb-generate-tokens to ng
  ['] tok-noop fb-set-token-hook
  ng 2 = s" cancel after 2 tokens" must
  fb-gpu-live-groups 0= s" live groups 0 after cancel" must
  s" gx-default-ctx" dyn-call0 s" gx-ctx-quiescent?" dyn-xt execute s" quiescent after cancel" must
  cr ." STEP cancel_ok=1 ngen=" ng . cr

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
  cr ." STEP reuse_ok=1 bufs=" alloc-b . ." chains_b32=" ch-b32 . cr

  \ 3. Context reset & incremental state invalidation
  fb-reset
  fb-invalidate
  fb-reset p17 17 2 fb-generate-tokens drop
  fb-last-gpu-sync-waits to w-base
  s" cgen-logits-buf" dyn-call0 l0 nv 4 * move
  cr ." STEP reset_inv_ok=1 waits_b17_g2=" w-base . cr

  \ 4. Custom op-vec-add, op-rmsnorm & op-silu-mul CPU fallback (never bypassed!)
  0 custom-add-hits !
  ['] custom-vec-add s" op-vec-add" dyn-xt defer!
  fb-reset p17 1 1 fb-generate-tokens drop
  saved-vec-add s" op-vec-add" dyn-xt defer!
  custom-add-hits @ 48 = s" custom op-vec-add must run all 48 times" must

  0 custom-norm-hits !
  ['] custom-rmsnorm s" op-rmsnorm" dyn-xt defer!
  fb-reset p17 1 1 fb-generate-tokens drop
  saved-rmsnorm s" op-rmsnorm" dyn-xt defer!
  custom-norm-hits @ 300 > s" custom op-rmsnorm must not be bypassed" must

  ['] custom-silu-mul s" op-silu-mul" dyn-xt defer!
  fb-reset p17 17 2 fb-generate-tokens drop
  fb-last-gpu-graph-chains 0= s" custom op-silu-mul must bypass GPU chains" must
  s" forthbrain-elem-on" opt-run
  cr ." STEP custom_ops_fallback_ok=1 add_hits=" custom-add-hits @ . ." norm_hits=" custom-norm-hits @ . cr

  \ 5. Backend & graph mode switching round-trip (g2 -> g1 -> g0 -> native -> portable -> metal g2)
  s" metal-use-graph-ffn" opt-run
  fb-reset p17 17 2 fb-generate-tokens drop
  s" metal-use-graph-off" opt-run
  fb-reset p17 17 2 fb-generate-tokens drop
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
  s" metal-use-graph-layer" opt-run
  s" metal-use-bf16-auto" opt-run
  fb-reset p17 17 2 fb-generate-tokens drop
  s" cgen-logits-buf" dyn-call0 l1 nv 4 * move
  l0 l1 nv diff-logits 0= s" backend switch round-trip must preserve logits" must
  cr ." STEP backend_switch_ok=1" cr

  \ 6. Pending deferred GPU work cleanup on manual gx-abort
  s" gx-default-ctx" dyn-call0 { ctx }
  ctx 13 s" gx-begin" dyn-xt execute
  ctx s" gx-ctx-quiescent?" dyn-xt execute 0= s" open gx-ctx must not be quiescent" must
  ctx s" gx-abort" dyn-xt execute
  ctx s" gx-ctx-quiescent?" dyn-xt execute s" aborted gx-ctx must be quiescent" must
  fb-gpu-live-groups 0= s" live groups 0 after gx-abort" must
  cr ." STEP gx_abort_ok=1" cr

  \ 7. Unload model and verify zero leaks & balanced stacks
  fb-close
  fb-gpu-live-buffers 0= s" live buffers 0 after close" must
  fb-gpu-live-groups 0= s" live groups 0 after close" must
  l0 free throw l1 free throw
  depth d0 = fdepth fd0 = and s" stack balanced" must
  cr ." LC_NORMAL_PASS live_bufs=0 live_grps=0 stack_balanced=1" cr ;

: main ( -- )
  s" LC_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then
  s" LC_MODE" getenv dup 0= if 2drop s" normal" then
  2dup s" normal" str= if 2drop run-normal-mode exit then
  2dup s" cpu_only" str= if 2drop run-cpu-only-mode exit then
  2drop run-fault-mode ;

main bye
