\ R003.F.2 Milestone 2 — Fault-injection, lifecycle, and stack-balance test.
\ Tests R003.F.2 metal-backend.fs (with tiled opt / opt_f1 / b1 / b4 / simd_exp /
\ sgmm_exp pipelines) under MTL_DEBUG_LAYER=1 and all fault injection phases.

require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: must ( flag a u -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

: preload-r003f2-metal ( -- )
  s" apple-arm64" backend-load drop
  s" experiments/r003f2-metal-tiled-prefill/forth/metal-backend.fs" arch-source-abs included ;

Create ids16 16 cells allot
: init-ids ( -- )
  248045 ids16  0 cells + !  846    ids16  1 cells + !
  198    ids16  2 cells + !  12675  ids16  3 cells + !
  248046 ids16  4 cells + !  198    ids16  5 cells + !
  248045 ids16  6 cells + !  872    ids16  7 cells + !
  198    ids16  8 cells + !  9419   ids16  9 cells + !
  248046 ids16 10 cells + !  198    ids16 11 cells + !
  248045 ids16 12 cells + !  74455  ids16 13 cells + !
  198    ids16 14 cells + !  248068 ids16 15 cells + ! ;

: check-clean ( a u -- )
  { ma mu }
  fb-gpu-live-buffers 0= ma mu must
  fb-gpu-live-groups  0= ma mu must ;

: main ( -- )
  init-ids
  s" R003F2_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" R003F2_TEST" s" direct_close" env-s { ta tu }
  0 fb-set-stream
  fb-sampler-greedy

  ta tu s" direct_close" str= if
    depth fdepth { d0 fd0 }
    preload-r003f2-metal
    fb-use-metal  10 fb-set-workers  16 fb-set-batch-size
    ma mu 1024 fb-load
    \ Tiled B=16 prefill + B=1 decode
    ids16 16 2 fb-generate-tokens dup 0> s" opt tiled B=16 gen failed" must ." ng=" 0 .r space
    \ Partial B=3 prefill (f2_t8_r2_b8)
    ids16 3 2 fb-generate-tokens 2 = s" opt tiled B=3 gen failed" must
    \ Switch to opt_f1, b1, sgmm_exp, back to opt
    s" metal-use-opt-f1" find-name name>interpret execute
    ids16 16 1 fb-generate-tokens 1 = s" opt_f1 gen failed" must
    s" metal-use-b1" find-name name>interpret execute
    ids16 4 1 fb-generate-tokens 1 = s" b1 gen failed" must
    s" metal-use-sgmm-exp" find-name name>interpret execute
    ids16 16 1 fb-generate-tokens 1 = s" sgmm_exp gen failed" must
    s" metal-use-opt" find-name name>interpret execute
    ids16 16 1 fb-generate-tokens 1 = s" opt gen2 failed" must
    brain-close
    s" mt-mapped-buf" find-name name>interpret execute 0= s" direct brain-close did not release mapped wrapper" must
    fb-gpu-live-groups 0= s" direct brain-close left live group" must
    fb-gpu-live-buffers 2 = s" direct brain-close expected exactly 2 scratch buffers" must
    fb-close
    s" post fb-close left live handle" check-clean
    depth d0 = fdepth fd0 = and s" stack imbalance in direct_close" must
    ." PASS test=direct_close live_bufs=0 live_grps=0" cr exit
  then

  ta tu s" switch_close" str= if
    depth fdepth { d0 fd0 }
    preload-r003f2-metal
    fb-use-metal  10 fb-set-workers  16 fb-set-batch-size
    ma mu 1024 fb-load
    ids16 16 1 fb-generate-tokens 1 = s" metal gen failed" must
    fb-use-native
    ids16 4 1 fb-generate-tokens 1 = s" native gen failed" must
    fb-use-portable
    fb-use-metal
    s" metal-use-opt" find-name name>interpret execute
    ids16 16 1 fb-generate-tokens 1 = s" metal regain failed" must
    fb-close
    s" switch_close left live handle" check-clean
    depth d0 = fdepth fd0 = and s" stack imbalance in switch_close" must
    ." PASS test=switch_close live_bufs=0 live_grps=0" cr exit
  then

  ta tu s" nocopy_fault" str= if
    preload-r003f2-metal
    fb-use-metal  10 fb-set-workers  16 fb-set-batch-size
    ma mu 1024 ['] fb-load catch { errc }
    errc 0= if 2drop drop s" expected nocopy_fault throw" 0 swap must then
    2drop drop
    fb-loaded? 0= s" model should be unloaded after nocopy fault" must
    s" nocopy_fault left live handle" check-clean
    ." PASS test=nocopy_fault err=" errc 0 .r ."  live_bufs=0 live_grps=0" cr exit
  then

  preload-r003f2-metal
  fb-use-metal  10 fb-set-workers  16 fb-set-batch-size
  ma mu 1024 fb-load
  ids16 16 1 ['] fb-generate-tokens catch { errc }
  errc 0= if drop s" expected group fault throw" 0 swap must then
  2drop drop
  fb-gpu-live-groups 0= s" group fault leaked live group" must
  fb-close
  s" group fault close leaked handle" check-clean
  ." PASS test=" ta tu type ."  err=" errc 0 .r ."  live_bufs=0 live_grps=0" cr ;

main bye
