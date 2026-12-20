\ R003.E Milestone 3 lifecycle & admission verification for 27B (and 0.8B).
\ Usage:
\   R003E_MODEL=~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf \
\   R003E_EXPECT_CONFIG=qwen35-27b R003E_EXPECT_PROJS=448 R003E_EXPECT_CMDS=240 \
\   R003E_CONTEXT=4096 FORTHBRAIN_WORKERS=10 gforth-fast lifecycle-27b-test.fs

require ../../../forthbrain.fs

: env-u ( a u def -- n )
  { a u def }
  a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: env-s ( a u da du -- a u )
  { a u da du }
  a u getenv dup 0= if 2drop da du then ;

: must ( flag msg-a msg-u -- )
  { fl ma mu }
  fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

: check-balance ( d0 fd0 label-a label-u -- )
  { d0 fd0 la lu }
  depth d0 <> if ." FAIL depth mismatch at " la lu type ." : " depth . ." vs " d0 . cr 1 (bye) then
  fdepth fd0 <> if ." FAIL fdepth mismatch at " la lu type ." : " fdepth . ." vs " fd0 . cr 1 (bye) then ;

Create test-ids 64 cells allot
: fill-ids ( n -- )
  drop
  \ Valid 17-token Qwen3.5/3.8 chat prompt ending with assistant turn (no immediate EOG)
  248045 test-ids  0 cells + !  \ <|im_start|>
  846    test-ids  1 cells + !  \ system
  198    test-ids  2 cells + !  \ \n
  12675  test-ids  3 cells + !  \ Keep
  248046 test-ids  4 cells + !  \ <|im_end|>
  198    test-ids  5 cells + !  \ \n
  248045 test-ids  6 cells + !  \ <|im_start|>
  872    test-ids  7 cells + !  \ user
  198    test-ids  8 cells + !  \ \n
  9419   test-ids  9 cells + !  \ Hello
  248046 test-ids 10 cells + !  \ <|im_end|>
  198    test-ids 11 cells + !  \ \n
  248045 test-ids 12 cells + !  \ <|im_start|>
  74455  test-ids 13 cells + !  \ assistant
  198    test-ids 14 cells + !  \ \n
  248068 test-ids 15 cells + !  \ <think>
  248069 test-ids 16 cells + !  \ </think>
  ;

Create greedy-ref 16 cells allot
Create seeded-a   16 cells allot
Create seeded-b   16 cells allot
Create tmp-gen    16 cells allot
Create tmp-reload 16 cells allot
Variable ref-ng-v 0 ref-ng-v !
: ref-ng ( -- n ) ref-ng-v @ ;
: to-ref-ng ( n -- ) ref-ng-v ! ;
Create bsizes      6 cells allot
1  bsizes 0 cells + !
2  bsizes 1 cells + !
4  bsizes 2 cells + !
8  bsizes 3 cells + !
16 bsizes 4 cells + !
32 bsizes 5 cells + !

: opt-exec-0 ( a u -- n )
  find-name ?dup if name>interpret execute else 0 then ;

: opt-var-0 ( a u -- n )
  find-name ?dup if name>interpret execute @ else 0 then ;

: save-gen ( dst n -- )
  0 ?do i fb-last-token-id over i cells + ! loop drop ;

: gen-eq? ( a b n -- flag )
  { a b n }
  n 0 ?do
    a i cells + @ b i cells + @ <> if false unloop exit then
  loop true ;

: run-lifecycle ( -- )
  depth fdepth { d0 fd0 }
  s" R003E_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" R003E_EXPECT_CONFIG" s" qwen35-27b" env-s { eca ecu }
  s" R003E_EXPECT_PROJS" 448 env-u { eproj }
  s" R003E_EXPECT_CMDS" 240 env-u { ecmds }
  s" R003E_CONTEXT" 4096 env-u { ctx }
  s" R003E_WORKERS" 10 env-u { nw }

  32 fill-ids

  \ 1. Ordinary load + Metal selection + R002 overlay
  fb-use-metal
  nw fb-set-workers
  16 fb-set-batch-size
  1 fb-set-state-reuse
  utime drop { t0 }
  ma mu ctx fb-load
  utime drop t0 - { load-us }

  ." LOAD config=" fb-model-config$ type
  ."  class=" fb-support-class$ type
  ."  load_us=" load-us 0 .r
  ."  backend=" fb-config @ 0 .r
  ."  workers=" fb-worker-count 0 .r
  ."  mode=" fb-gpu-mode$ type
  ."  weight_mode=" fb-gpu-weight-mode$ type
  ."  mapped_bytes=" fb-gpu-mapped-bytes 0 .r
  ."  copy_bytes=" fb-gpu-weight-bytes 0 .r
  ."  copy_count=" fb-gpu-weight-buffers 0 .r
  ."  live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r
  ."  alloc_bytes=" s" q35m-alloc-bytes" opt-exec-0 0 .r
  ."  state_bytes=" s" q35m-state-bytes" opt-exec-0 0 .r
  ."  batch_cap=" fb-batch-size 0 .r
  ."  device=" fb-gpu-device$ type cr

  fb-model-config$ eca ecu str= s" config mismatch" must
  fb-gpu-live-buffers 0> s" expected live Metal buffers" must
  fb-gpu-live-groups 0= s" expected 0 live groups after load" must
  fb-gpu-weight-mode$ s" nocopy" str= if
    fb-gpu-mapped-bytes brain-file-size >= s" mapped nocopy smaller than file" must
    fb-gpu-weight-buffers 0= s" expected 0 copied weight buffers in nocopy mode" must
  then

  \ 2. Verify batch sizes 1, 2, 4, 8, 16, and 32 fallback
  0 fb-set-stream
  fb-sampler-greedy

  6 0 do
    bsizes i cells + @ { bs }
    fb-reset
    s" metal-stats-reset" find-name ?dup if name>interpret execute then
    bs fb-set-batch-size
    test-ids 17 5 fb-generate-tokens { ng }
    ." BATCH req=" bs 0 .r
    ."  eff=" fb-last-effective-batch 0 .r
    ."  fb=" fb-last-batch-fallback$ type
    ."  ng=" ng 0 .r
    ."  gemv=" fb-last-gpu-gemv-calls 0 .r
    ."  gemm=" fb-last-gpu-gemm-calls 0 .r
    ."  tok_proj=" fb-last-gpu-token-projections 0 .r
    ."  cmds=" fb-last-gpu-cmd-buffers 0 .r
    ."  waits=" fb-last-gpu-sync-waits 0 .r
    ."  grouped=" fb-last-gpu-grouped-cmds 0 .r
    ."  nocopy_hits=" s" mt-nocopy-hits" opt-var-0 0 .r
    ."  copy_hits=" s" mt-copy-hits" opt-var-0 0 .r
    ."  gpu_exec_us=" fb-last-gpu-execution-us 0 .r
    ."  prefill_us=" fb-last-prefill-us 0 .r
    ."  decode_us=" fb-last-decode-us 0 .r
    ."  ids="
    ng 0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop cr

    \ Check exact projection count: (17 + ng - 1) forward passes
    ng 1 >= s" expected at least 1 generated token" must
    fb-last-gpu-token-projections eproj 17 ng + 1- * = s" tok_proj count mismatch" must
    bs 16 <= if
      fb-last-effective-batch bs = s" effective batch mismatch" must
    else
      fb-last-effective-batch 1 = s" B=32 must fall back to eff=1" must
      fb-last-batch-fallback$ s" batch-over-max" str= s" B=32 fallback reason mismatch" must
      fb-last-gpu-gemm-calls 0= s" B=32 must have 0 GEMM calls" must
    then
    bs 1 = if
      fb-last-gpu-cmd-buffers ecmds 17 ng + 1- * = s" grouped B=1 cmd count mismatch" must
      greedy-ref ng save-gen
      ng to-ref-ng
    else
      ng ref-ng = s" batch generated different token count" must
      tmp-gen ng save-gen
      greedy-ref tmp-gen ng gen-eq? s" batch output differs from B=1 greedy" must
    then
  loop

  \ 3. Verify nocopy hits > 0 and copy hits == 0 in nocopy mode
  fb-gpu-weight-mode$ s" nocopy" str= if
    s" mt-nocopy-hits" opt-var-0 0> s" expected nocopy_hits > 0" must
    s" mt-copy-hits" opt-var-0 0= s" expected copy_hits == 0" must
  then

  \ 4. Seeded generation repeatability (two runs same seed)
  16 fb-set-batch-size
  16 1.0e 0.95e fb-sampler-prob
  12345 fb-seed
  fb-reset
  test-ids 17 6 fb-generate-tokens { ng1 }
  seeded-a ng1 save-gen
  12345 fb-seed
  fb-reset
  test-ids 17 6 fb-generate-tokens { ng2 }
  seeded-b ng2 save-gen
  ng1 ng2 = seeded-a seeded-b ng1 gen-eq? and s" seeded generation not repeatable" must
  ." SEEDED ng=" ng1 0 .r ."  ids="
  ng1 0 ?do i if [char] , emit then seeded-a i cells + @ 0 .r loop cr

  \ 5. Repeated greedy request + unload & reload
  fb-sampler-greedy
  fb-close
  fb-gpu-live-buffers 0= s" live buffers leaked after first fb-close" must
  fb-gpu-live-groups 0= s" live groups leaked after first fb-close" must
  ." UNLOAD_1 live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr

  fb-use-metal
  16 fb-set-batch-size
  ma mu ctx fb-load
  test-ids 17 5 fb-generate-tokens { ng3 }
  tmp-reload ng3 save-gen
  ng3 ref-ng = greedy-ref tmp-reload ng3 gen-eq? and s" reload greedy mismatch" must
  ." RELOAD_OK live_bufs=" fb-gpu-live-buffers 0 .r
  ."  mapped_bytes=" fb-gpu-mapped-bytes 0 .r cr

  \ 6. Clean shutdown
  fb-close
  fb-gpu-live-buffers 0= s" live buffers leaked after final fb-close" must
  fb-gpu-live-groups 0= s" live groups leaked after final fb-close" must
  ." CLOSE_OK live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr

  d0 fd0 s" run-lifecycle" check-balance
  ." LIFECYCLE_OK" cr ;

run-lifecycle
bye
