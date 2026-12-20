\ R003.F.1 Milestone 2 — Fault-injection, lifecycle, and stack-balance test.
\ Tests R003.F.1 metal-backend.fs (with opt/b1/b4/simd_exp pipelines) under:
\   direct_close | switch_close | nocopy_fault | group_command |
\   group_encoder | group_encode | group_commit | group_wait | group_gpu_error
\
\ Environment:
\   R003F1_MODEL  path to model (27B or 0.8B)
\   R003F1_TEST   test selector

require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: must ( flag a u -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

: preload-r003f1-metal ( -- )
  s" apple-arm64" backend-load drop
  s" experiments/r003f1-metal-q8-decode/forth/metal-backend.fs" arch-source-abs included ;

Create ids4 4 cells allot
: init-ids ( -- )
  248045 ids4 0 cells + !  846 ids4 1 cells + !
  198 ids4 2 cells + !     12675 ids4 3 cells + ! ;

: check-clean ( a u -- )
  { ma mu }
  fb-gpu-live-buffers 0= ma mu must
  fb-gpu-live-groups  0= ma mu must ;

: main ( -- )
  init-ids
  s" R003F1_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" R003F1_TEST" s" direct_close" env-s { ta tu }
  0 fb-set-stream
  fb-sampler-greedy

  \ direct_close: preload + load + run opt + kernel switch + direct brain-close + fb-close
  ta tu s" direct_close" str= if
    depth fdepth { d0 fd0 }
    preload-r003f1-metal
    fb-use-metal  10 fb-set-workers  16 fb-set-batch-size
    ma mu 1024 fb-load
    ids4 4 2 fb-generate-tokens dup 0> s" opt gen failed" must ." ng=" 0 .r space
    s" metal-use-b1" find-name name>interpret execute
    ids4 4 1 fb-generate-tokens 1 = s" b1 gen failed" must
    s" metal-use-opt" find-name name>interpret execute
    ids4 4 1 fb-generate-tokens 1 = s" opt gen2 failed" must
    brain-close
    s" mt-mapped-buf" find-name name>interpret execute 0= s" direct brain-close did not release mapped wrapper" must
    fb-gpu-live-groups 0= s" direct brain-close left live group" must
    fb-gpu-live-buffers 2 = s" direct brain-close expected exactly 2 scratch buffers" must
    fb-close
    s" post fb-close left live handle" check-clean
    depth d0 = fdepth fd0 = and s" stack imbalance in direct_close" must
    ." PASS test=direct_close live_bufs=0 live_grps=0" cr exit
  then

  \ switch_close: metal <-> native <-> portable with opt/b1/b4/simd_exp
  ta tu s" switch_close" str= if
    depth fdepth { d0 fd0 }
    preload-r003f1-metal
    fb-use-metal  10 fb-set-workers  16 fb-set-batch-size
    ma mu 1024 fb-load
    ids4 4 1 fb-generate-tokens 1 = s" metal gen failed" must
    fb-use-native
    ids4 4 1 fb-generate-tokens 1 = s" native gen failed" must
    fb-use-portable
    fb-use-metal
    s" metal-use-opt" find-name name>interpret execute
    ids4 4 1 fb-generate-tokens 1 = s" metal regain failed" must
    fb-close
    s" switch_close left live handle" check-clean
    depth d0 = fdepth fd0 = and s" stack imbalance in switch_close" must
    ." PASS test=switch_close live_bufs=0 live_grps=0" cr exit
  then

  \ Fault-injected cases (FORTHBRAIN_METAL_FAIL is set by runner)
  ta tu s" nocopy_fault" str= if
    preload-r003f1-metal
    fb-use-metal  10 fb-set-workers  16 fb-set-batch-size
    ma mu 1024 ['] fb-load catch { errc }
    errc 0= if 2drop drop s" expected nocopy_fault throw" 0 swap must then
    2drop drop
    fb-loaded? 0= s" model should be unloaded after nocopy fault" must
    s" nocopy_fault left live handle" check-clean
    ." PASS test=nocopy_fault err=" errc 0 .r ."  live_bufs=0 live_grps=0" cr exit
  then

  \ Group fault phases: load cleanly first with fault env unset? No, FORTHBRAIN_METAL_FAIL
  \ only triggers during group_* phases, so load succeeds, then generation throws cleanly!
  preload-r003f1-metal
  fb-use-metal  10 fb-set-workers  16 fb-set-batch-size
  ma mu 1024 fb-load
  ids4 4 1 ['] fb-generate-tokens catch { errc }
  errc 0= if drop s" expected group fault throw" 0 swap must then
  2drop drop
  fb-gpu-live-groups 0= s" group fault leaked live group" must
  fb-close
  s" group fault close leaked handle" check-clean
  ." PASS test=" ta tu type ."  err=" errc 0 .r ."  live_bufs=0 live_grps=0" cr ;

main bye
