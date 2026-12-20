\ R003.E Milestone 4 — fault injection, group drain, direct brain-close safety,
\ and state invalidation/recovery verification on Qwen3.8-27B (and 0.8B).
\
\ Environment:
\   R003E_MODEL          path to GGUF model
\   R003E_CONTEXT        default 1024
\   R003E_TEST           lifecycle | fault_nocopy | fault_t2
\   FORTHBRAIN_METAL_FAIL optional injected bridge fault phase

require ../../../forthbrain.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: opt-run ( a u -- )
  find-name ?dup if name>interpret execute then ;

: must ( flag msg-a msg-u -- )
  { fl ma mu }
  fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

Create p17 32 cells allot
Create p25 32 cells allot
Create ref-ids 8 cells allot
Create rec-ids 8 cells allot

: init-prompts ( -- )
  248045 p17  0 cells + !  846    p17  1 cells + !  198    p17  2 cells + !
  12675  p17  3 cells + !  248046 p17  4 cells + !  198    p17  5 cells + !
  248045 p17  6 cells + !  872    p17  7 cells + !  198    p17  8 cells + !
  9419   p17  9 cells + !  248046 p17 10 cells + !  198    p17 11 cells + !
  248045 p17 12 cells + !  74455  p17 13 cells + !  198    p17 14 cells + !
  248068 p17 15 cells + !  248069 p17 16 cells + !
  p17 p25 17 cells move
  271 p25 17 cells + !  9419 p25 18 cells + !  0 p25 19 cells + !
  2500 p25 20 cells + ! 628 p25 21 cells + !  353 p25 22 cells + !
  198 p25 23 cells + !  248046 p25 24 cells + ! ;

: save-ids ( dst n -- )
  0 ?do i fb-last-token-id over i cells + ! loop drop ;

: eq-ids? ( a b n -- flag )
  { a b n }
  n 0 ?do a i cells + @ b i cells + @ <> if false unloop exit then loop true ;

: run-fault-nocopy ( ma mu ctx -- )
  { ma mu ctx }
  fb-use-metal
  10 fb-set-workers
  16 fb-set-batch-size
  ma mu ctx ['] fb-load catch ?dup 0<> s" expected fb-load to fail on buffer_nocopy fault" must
  fb-loaded? 0= s" engine must remain unloaded after failed load" must
  fb-gpu-live-buffers 0= s" leaked Metal buffer after buffer_nocopy fault" must
  fb-gpu-live-groups 0= s" leaked Metal group after buffer_nocopy fault" must
  ." FAULT_NOCOPY_OK live_bufs=0 live_grps=0" cr ;

: run-fault-t2 ( ma mu ctx -- )
  { ma mu ctx | code }
  0 fb-set-stream
  fb-sampler-greedy
  \ Load cleanly with fault env temporarily cleared in bridge? No: bridge checks
  \ env every call, so group_* faults fail immediately on first GPU op in load/run.
  \ For dispatch/group_*, verify fb-load + generation fails cleanly with 0 leaks.
  fb-use-metal
  10 fb-set-workers
  16 fb-set-batch-size
  ma mu ctx fb-load
  p17 17 1 ['] fb-generate-tokens catch to code
  code 0= if 2drop drop s" expected generation fault" 0 swap must then
  2drop drop
  fb-gpu-live-groups 0= s" leaked Metal group after fault" must
  fb-close
  fb-gpu-live-buffers 0= s" leaked Metal buffer after fault close" must
  fb-gpu-live-groups 0= s" leaked Metal group after fault close" must
  ." FAULT_T2_OK code=" code 0 .r ."  live_bufs=0 live_grps=0" cr ;

: run-lifecycle-safety ( ma mu ctx -- )
  { ma mu ctx | ng1 ng2 }
  0 fb-set-stream
  fb-sampler-greedy
  fb-use-metal
  10 fb-set-workers
  16 fb-set-batch-size
  1 fb-set-state-reuse
  ma mu ctx fb-load

  \ 1. Baseline greedy output
  fb-reset
  p17 17 4 fb-generate-tokens to ng1
  ref-ids ng1 save-ids

  \ 2. Open a committed GPU group manually and call fb-close — must drain & release
  s" mt-group-begin" opt-run
  s" mt-group-abort" opt-run
  fb-gpu-live-groups 0= s" live group after abort" must

  \ 3. Direct brain-close BEFORE fb-close (tests brain-before-unmap hook safety!)
  \    Must release the no-copy mmap wrapper & any copied weights strictly before
  \    munmap(); only the 2 owned scratch buffers (input/output) remain until fb-close.
  brain-close
  fb-gpu-mapped-bytes 0= s" no-copy mmap wrapper leaked after direct brain-close" must
  fb-gpu-weight-buffers 0= s" copied weight buffers leaked after direct brain-close" must
  fb-gpu-live-buffers 2 = s" expected only input/output scratch buffers after direct brain-close" must
  fb-gpu-live-groups 0= s" group leaked after direct brain-close" must
  fb-close
  fb-gpu-live-buffers 0= s" buffer leaked after fb-close post brain-close" must
  ." DIRECT_BRAIN_CLOSE_OK live_bufs=0 live_grps=0" cr

  \ 4. Reload and test backend switching (metal -> native -> portable -> metal)
  fb-use-metal
  16 fb-set-batch-size
  ma mu ctx fb-load
  fb-use-native
  p17 17 4 fb-generate-tokens to ng2
  rec-ids ng2 save-ids
  ng1 ng2 = ref-ids rec-ids ng1 eq-ids? and s" native switch output mismatch" must
  fb-use-portable
  s" TIER-METAL-FUSED2-EXP" find-name ?dup if
    name>interpret execute
    s" contract-profile-active?" find-name name>interpret execute
    0= s" metal profile leaked into portable" must
  then
  fb-use-metal
  p17 17 4 fb-generate-tokens-incremental to ng2
  fb-last-replay-reason$ s" state-invalidated" str= s" expected state-invalidated after portable->metal" must
  rec-ids ng2 save-ids
  ng1 ng2 = ref-ids rec-ids ng1 eq-ids? and s" recovery after portable->metal mismatch" must
  ." SWITCH_RECOVERY_OK live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr

  \ 5. Model unload and clean shutdown
  fb-close
  fb-gpu-live-buffers 0= s" buffer leaked after final close" must
  fb-gpu-live-groups 0= s" group leaked after final close" must
  ." SAFETY_LIFECYCLE_OK" cr ;

: main ( -- )
  init-prompts
  s" R003E_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" R003E_CONTEXT" 1024 env-u { ctx }
  s" R003E_TEST" s" lifecycle" env-s { ta tu }
  ta tu s" fault_nocopy" str= if ma mu ctx run-fault-nocopy exit then
  ta tu s" fault_t2" str= if ma mu ctx run-fault-t2 exit then
  ta tu s" lifecycle" str= if ma mu ctx run-lifecycle-safety exit then
  ." FAIL: unknown R003E_TEST" cr 1 (bye) ;

main bye
