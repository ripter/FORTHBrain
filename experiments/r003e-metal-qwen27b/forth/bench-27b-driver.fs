\ R003.E Milestone 5 — Reusable Qwen3.8-27B benchmark driver (CPU and Metal).
\ Reads exact prompt token IDs from a whitespace-separated integer file so
\ FORTHBrain CPU, FORTHBrain Metal, and llama.cpp Metal evaluate IDENTICAL
\ token sequences.
\
\ Environment:
\   B27_MODEL         path to Qwen3.8-27B-UD-Q8_K_XL.gguf
\   B27_PROMPT_FILE   file with whitespace-separated token IDs
\   B27_BACKEND       native | metal
\   B27_WORKERS       default 10
\   B27_BATCH         default 8 (CPU) or 16 (Metal)
\   B27_CONTEXT       default 4096
\   B27_MAX_NEW       default 48
\   B27_R002          1 = R002 GEMM + native elem, 0 = stock native CPU base
\   B27_WEIGHT_MODE   nocopy | copy (for Metal)
\   B27_REUSE         0 | 1 (default 0 for matched cold-turn bench)
\   B27_WARMUP        1 = run 1 warm-up pass before measured pass (default 1)

require ../../../forthbrain.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: opt-run ( a u -- )
  find-name ?dup if name>interpret execute then ;

: opt-exec-0 ( a u -- n )
  find-name ?dup if name>interpret execute else 0 then ;

Create b27-ids 8192 cells allot

\ Parse whitespace-separated non-negative decimal integers from file into b27-ids.
\   Data stack:  ( path-a path-u -- n )
\   FP stack:    ( -- )
: load-token-ids ( pa pu -- n )
  slurp-file { buf len | i n ch val in-num }
  0 to i  0 to n  0 to val  0 to in-num
  begin i len < while
    buf i + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if
      val 10 * ch [char] 0 - + to val
      1 to in-num
    else
      in-num if
        val b27-ids n cells + !
        n 1+ to n
        0 to val  0 to in-num
      then
    then
    i 1+ to i
  repeat
  in-num if
    val b27-ids n cells + !
    n 1+ to n
  then
  buf free throw
  n ;

: print-gen-ids ( n -- )
  0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop ;

: main ( -- )
  s" B27_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" B27_PROMPT_FILE" s" " env-s { pa pu }
  s" B27_BACKEND" s" metal" env-s { ba bu }
  s" B27_WORKERS" 10 env-u { nw }
  s" B27_BATCH" 16 env-u { bs }
  s" B27_CONTEXT" 4096 env-u { ctx }
  s" B27_MAX_NEW" 48 env-u { maxn }
  s" B27_R002" 1 env-u { r002 }
  s" B27_REUSE" 0 env-u { reuse }
  s" B27_WARMUP" 1 env-u { warm }

  pu 0= if ." FAIL: B27_PROMPT_FILE required" cr 1 (bye) then
  pa pu load-token-ids { np }
  np 0<= if ." FAIL: empty prompt id file" cr 1 (bye) then

  0 fb-set-stream
  fb-sampler-greedy
  ba bu s" metal" str= if fb-use-metal else fb-use-native then
  nw fb-set-workers
  bs fb-set-batch-size
  reuse fb-set-state-reuse

  utime drop { t0 }
  ma mu ctx fb-load
  utime drop t0 - { load-us }

  r002 0<> if
    s" forthbrain-parallel-r002-gemm" find-name ?dup if
      nw swap name>interpret execute
    then
    s" forthbrain-elem-on" opt-run
    ba bu s" metal" str= if
      s" mt-overlay-q8" opt-run
    then
  then
  bs fb-set-batch-size

  ." META model_config=" fb-model-config$ type
  ."  backend=" ba bu type
  ."  r002=" r002 0 .r
  ."  workers=" fb-worker-count 0 .r
  ."  batch_cfg=" fb-batch-size 0 .r
  ."  context=" fb-context-capacity 0 .r
  ."  weight_mode=" fb-gpu-weight-mode$ type
  ."  metal_mode=" fb-gpu-mode$ type
  ."  load_us=" load-us 0 .r
  ."  prompt_tokens=" np 0 .r
  ."  max_new=" maxn 0 .r
  ."  mapped_bytes=" fb-gpu-mapped-bytes 0 .r
  ."  copied_bytes=" fb-gpu-weight-bytes 0 .r
  ."  state_bytes=" s" q35m-state-bytes" opt-exec-0 0 .r
  ."  batch_scratch_bytes=" fb-batch-scratch-bytes 0 .r
  ."  reuse=" reuse 0 .r cr

  \ Warmup pass (faults pages & warms caches/pipelines; excluded from steady-state)
  warm 0<> if
    fb-reset
    utime drop { tw0 }
    b27-ids np 2 fb-generate-tokens { wng }
    utime drop tw0 - { warm-us }
    ." WARMUP ng=" wng 0 .r ."  total_us=" warm-us 0 .r cr
  then

  \ Measured pass
  fb-reset
  s" metal-stats-reset" find-name ?dup if name>interpret execute then
  b27-ids np maxn fb-generate-tokens { ng }
  ." MEASURED prompt_tokens=" fb-last-prompt-tokens 0 .r
  ."  reused_tokens=" fb-last-reused-tokens 0 .r
  ."  new_prompt_tokens=" fb-last-new-prompt-tokens 0 .r
  ."  eff_batch=" fb-last-effective-batch 0 .r
  ."  batch_fb=" fb-last-batch-fallback$ type
  ."  n_gen=" ng 0 .r
  ."  decode_steps=" ng 1- 0 max 0 .r
  ."  stop_reason=" fb-stop-reason 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  ttft_us=" fb-last-ttft-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  total_us=" fb-last-total-us 0 .r
  ."  gpu_proj=" fb-last-gpu-token-projections 0 .r
  ."  gpu_gemv=" fb-last-gpu-gemv-calls 0 .r
  ."  gpu_gemm=" fb-last-gpu-gemm-calls 0 .r
  ."  gpu_cmds=" fb-last-gpu-cmd-buffers 0 .r
  ."  gpu_waits=" fb-last-gpu-sync-waits 0 .r
  ."  gpu_grouped=" fb-last-gpu-grouped-cmds 0 .r
  ."  gpu_overlapped=" fb-last-gpu-overlapped-cmds 0 .r
  ."  gpu_exec_us=" fb-last-gpu-execution-us 0 .r
  ."  gpu_cmd_us=" fb-last-gpu-command-us 0 .r
  ."  gpu_wait_us=" fb-last-gpu-wait-us 0 .r
  ."  gpu_sub_us=" fb-last-gpu-submission-us 0 .r
  ."  ids=" ng print-gen-ids cr

  fb-close
  ." B27_DONE live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
