\ R003.F.4C.3 Milestone 6 — Whole-model benchmark driver (CPU R002 & Metal graph=2/3).
\
\ Environment:
\   B4C3_MODEL       path to GGUF
\   B4C3_PROMPT_FILE space-separated integer token IDs
\   B4C3_BACKEND     native | metal
\   B4C3_WORKERS     CPU workers (default 10)
\   B4C3_BATCH       prefill batch size (default 32)
\   B4C3_CONTEXT     context capacity (default 4096)
\   B4C3_MAX_NEW     max new tokens (default 48)
\   B4C3_BF16        off | auto | output | strict (default auto)
\   B4C3_BF16_GROUP  1 | 0 (default 1)
\   B4C3_GRAPH       0 | 1 | 2 | 3 (default 2)
\   B4C3_WARMUP      1 to run 2-token warmup before measured run (default 1)
\   B4C3_REUSE       1 to enable incremental reuse (default 0)

require ../../../forthbrain.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;
: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt )
  find-name dup 0= if drop 0 exit then name>interpret ;
: dyn-var@ ( a u -- v )
  dyn-xt ?dup if execute @ else 0 then ;
: dyn-arena-bytes ( -- n )
  s" gx-default-ctx" find-name ?dup if
    name>interpret execute
    s" gx-arena-bytes" find-name ?dup if name>interpret execute else drop 0 then
  else 0 then ;
: dyn-rec-bytes ( -- n )
  s" gx-default-ctx" find-name ?dup if
    name>interpret execute
    s" gx-rec-bytes" find-name ?dup if name>interpret execute else drop 0 then
  else 0 then ;

8192 constant MAX-PIDS
Create pid-buf MAX-PIDS cells allot
Variable pid-len 0 pid-len !
Create t2-buf MAX-PIDS cells allot

: load-prompt-ids ( pa pu -- )
  { pa pu | fa fn pos ch val ind }
  0 pid-len !
  pa pu slurp-file to fn to fa
  0 to pos  0 to val  0 to ind
  begin pos fn < while
    fa pos + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if
      val 10 * ch [char] 0 - + to val
      1 to ind
    else
      ind if
        pid-len @ MAX-PIDS < if
          val pid-buf pid-len @ cells + !
          1 pid-len +!
        then
        0 to val  0 to ind
      then
    then
    pos 1+ to pos
  repeat
  ind if
    pid-len @ MAX-PIDS < if
      val pid-buf pid-len @ cells + !
      1 pid-len +!
    then
  then
  fa free throw ;

: print-ids ( n -- )
  0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop ;

: print-metrics ( prefix-a prefix-u ngen -- )
  { pa pu ng | dec-steps rec-arena rec-uploads rec-downloads }
  ng 1- 0 max to dec-steps
  dyn-rec-bytes to rec-arena
  s" mt-rec-state-uploads" dyn-var@ to rec-uploads
  s" mt-rec-state-downloads" dyn-var@ to rec-downloads
  cr pa pu type
  ."  prompt_n=" fb-last-prompt-tokens 0 .r
  ."  reused_n=" fb-last-reused-tokens 0 .r
  ."  new_n=" fb-last-new-prompt-tokens 0 .r
  ."  full_replay=" fb-last-full-replay? if 1 else 0 then 0 .r
  ."  reason=" fb-last-replay-reason$ type
  ."  eff_b=" fb-last-effective-batch 0 .r
  ."  gen_n=" ng 0 .r
  ."  decode_steps=" dec-steps 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  ttft_us=" fb-last-ttft-us 0 .r
  ."  total_us=" fb-last-total-us 0 .r
  ."  gpu_calls=" fb-last-gpu-projection-calls 0 .r
  ."  dispatches=" fb-last-gpu-dispatches 0 .r
  ."  cmd_bufs=" fb-last-gpu-cmd-buffers 0 .r
  ."  sync_waits=" fb-last-gpu-sync-waits 0 .r
  ."  grouped_cmds=" fb-last-gpu-grouped-cmds 0 .r
  ."  graph_chains=" fb-last-gpu-graph-chains 0 .r
  ."  graph_saved_waits=" fb-last-gpu-graph-saved-waits 0 .r
  ."  graph_barriers=" fb-last-gpu-graph-barriers 0 .r
  ."  arena_b=" dyn-arena-bytes 0 .r
  ."  rec_arena_b=" rec-arena 0 .r
  ."  total_gpu_b=" dyn-arena-bytes rec-arena + 0 .r
  ."  gpu_exec_us=" fb-last-gpu-execution-us 0 .r
  ."  gpu_wait_us=" fb-last-gpu-wait-us 0 .r
  ."  gpu_submit_us=" fb-last-gpu-submission-us 0 .r
  ."  cpu_q8_calls=" s" mt-req-cpu-q8-calls" dyn-var@ 0 .r
  ."  rec_core_gpu_layers=" s" mt-rec-gpu-chains" dyn-var@ 0 .r
  ."  rec_cpu_fallbacks=" s" mt-rec-cpu-fallbacks" dyn-var@ 0 .r
  ."  rec_pre_uploads=" s" mt-rec-pre-uploads" dyn-var@ 0 .r
  ."  rec_state_uploads=" rec-uploads 0 .r
  ."  rec_state_downloads=" rec-downloads 0 .r
  ."  rec_state_upload_b=" rec-uploads rec-arena * 0 .r
  ."  rec_state_download_b=" rec-downloads rec-arena * 0 .r
  ."  nocopy_hits=" s" mt-nocopy-hits" dyn-var@ 0 .r
  ."  copy_hits=" s" mt-copy-hits" dyn-var@ 0 .r
  ."  arith_ok=" s" mt-device-arith-ok" dyn-var@ 0 .r
  ."  rec_owner=" s" gx-default-ctx" find-name ?dup if
      name>interpret execute
      s" gx-rec-owner" find-name ?dup if name>interpret execute else drop 0 then
    else 0 then 0 .r
  ."  bf16_gpu_calls=" fb-last-gpu-bf16-projection-calls 0 .r
  ."  bf16_gemv=" fb-last-gpu-bf16-gemv-calls 0 .r
  ."  bf16_gemm=" fb-last-gpu-bf16-gemm-calls 0 .r
  ."  bf16_cpu_calls=" fb-last-gpu-bf16-cpu-calls 0 .r
  ."  bf16_exec_us=" fb-last-gpu-bf16-exec-us 0 .r
  ."  ids=" ng print-ids cr ;

: main ( -- )
  { | ma mu pa pu ba bu bf16a bf16u nw bs ctx maxn bgrp grp warm t0 load_us ng }
  s" B4C3_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s to mu to ma
  s" B4C3_PROMPT_FILE" s" " env-s to pu to pa
  s" B4C3_BACKEND" s" metal" env-s to bu to ba
  s" B4C3_BF16" s" auto" env-s to bf16u to bf16a
  s" B4C3_WORKERS" 10 env-u to nw
  s" B4C3_BATCH" 32 env-u to bs
  s" B4C3_CONTEXT" 4096 env-u to ctx
  s" B4C3_MAX_NEW" 48 env-u to maxn
  s" B4C3_BF16_GROUP" 1 env-u to bgrp
  s" B4C3_GRAPH" 2 env-u to grp
  s" B4C3_WARMUP" 1 env-u to warm

  pa pu load-prompt-ids
  utime drop to t0
  ma mu ctx fb-load
  utime drop t0 - to load_us

  nw fb-set-workers
  ba bu s" native" str= if
    fb-use-native
    s" forthbrain-parallel-r002-gemm" find-name ?dup if
      nw swap name>interpret execute
    then
    s" forthbrain-elem-on" opt-run
  else
    fb-use-metal
    s" forthbrain-parallel-r002-gemm" find-name ?dup if
      nw swap name>interpret execute
    then
    s" forthbrain-elem-on" opt-run
    s" mt-overlay-q8" opt-run
    bf16a bf16u s" off" str= if s" metal-use-bf16-off" opt-run
    else bf16a bf16u s" output" str= if s" metal-use-bf16-output" opt-run
    else bf16a bf16u s" strict" str= if s" metal-use-bf16-strict" opt-run
    else s" metal-use-bf16-auto" opt-run
    then then then
    bgrp s" metal-use-bf16-group" find-name ?dup if name>interpret execute else drop then
    grp 0 = if s" metal-use-graph-off" opt-run
    else grp 1 = if s" metal-use-graph-ffn" opt-run
    else grp 2 = if s" metal-use-graph-layer" opt-run
    else s" metal-use-graph-rec" opt-run
    then then then
  then
  bs fb-set-batch-size
  s" B4C3_REUSE" 0 env-u fb-set-state-reuse
  fb-sampler-greedy

  ." META model=" fb-model-config$ type
  ."  backend=" ba bu type
  ."  bf16=" fb-gpu-bf16-mode$ type
  ."  bf16_grp=" bgrp 0 .r
  ."  graph=" fb-gpu-graph-mode$ type
  ."  workers=" nw 0 .r
  ."  batch=" bs 0 .r
  ."  ctx=" ctx 0 .r
  ."  warmup=" warm 0 .r
  ."  load_us=" load_us 0 .r
  ."  mapped_b=" fb-gpu-mapped-bytes 0 .r
  ."  copied_b=" fb-gpu-weight-bytes 0 .r
  ."  weight_bufs=" fb-gpu-weight-buffers 0 .r
  ."  reuse=" fb-state-reuse? if 1 else 0 then 0 .r cr

  warm if
    999 t2-buf ! 1000 t2-buf cell+ !
    t2-buf 2 2 fb-generate-tokens to ng
    s" WARMUP" ng print-metrics
    fb-reset
  then

  pid-buf pid-len @ maxn fb-generate-tokens to ng
  s" MEASURED" ng print-metrics

  fb-close
  ." CLOSE live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
