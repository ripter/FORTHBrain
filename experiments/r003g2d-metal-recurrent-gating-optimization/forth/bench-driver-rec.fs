\ R003.G.2D — whole-engine benchmark driver derived from archived R003.G.2C.
\ Q8 q8opt, BF16 a7, vsum optimized; A/B variable is the strict recurrent
\ gating/decay/sigmoid selector (B4D_REC_KERNEL = inc | opt).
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
Variable q8d0 Variable q8r20 Variable q8r40 Variable q8r80 Variable q8fb0
: q8-capture ( -- )
  s" fb-gpu-q8-decode-calls" find-name ?dup if name>interpret execute else drop 0 then q8d0 !
  s" fb-gpu-q8-r2b8-calls" find-name ?dup if name>interpret execute else drop 0 then q8r20 !
  s" fb-gpu-q8-r4b4-calls" find-name ?dup if name>interpret execute else drop 0 then q8r40 !
  s" fb-gpu-q8-r4b8-calls" find-name ?dup if name>interpret execute else drop 0 then q8r80 !
  s" fb-gpu-q8-fallbacks" find-name ?dup if name>interpret execute else drop 0 then q8fb0 ! ;
: q8-delta ( val base -- n ) - 0 max ;
: q8-call0 ( a u -- n )
  find-name ?dup if name>interpret execute else drop 0 then ;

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

: g4-zero-stat ( a u -- )
  find-name ?dup if name>interpret execute 0 swap ! then ;
: g4-clear-stats ( -- )
  s" mt4-attn-blocks" g4-zero-stat
  s" mt4-attn-batch-blocks" g4-zero-stat
  s" mt4-attn-fallbacks" g4-zero-stat
  s" mt4-kv-writes" g4-zero-stat
  s" mt4-kv-uploads" g4-zero-stat
  s" mt4-kv-downloads" g4-zero-stat
  s" mt4-kv-upload-bytes" g4-zero-stat
  s" mt4-kv-download-bytes" g4-zero-stat
  s" mt4-kv-reset-bytes" g4-zero-stat
  s" mt4-rope-build-us" g4-zero-stat
  s" mt4-tap-splits" g4-zero-stat
  s" mt4-vsum-opt-calls" g4-zero-stat
  s" mt4-vsum-inc-calls" g4-zero-stat
  s" mt4-vsum-fallbacks" g4-zero-stat ;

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
  ."  attn_blocks=" fb-g4-attn-blocks 0 .r
  ."  attn_batch_blocks=" fb-g4-attn-batch-blocks 0 .r
  ."  attn_fallbacks=" fb-g4-attn-fallbacks 0 .r
  ."  kv_writes=" fb-g4-kv-writes 0 .r
  ."  kv_uploads=" fb-g4-kv-uploads 0 .r
  ."  kv_downloads=" fb-g4-kv-downloads 0 .r
  ."  kv_upload_b=" fb-g4-kv-upload-bytes 0 .r
  ."  kv_download_b=" fb-g4-kv-download-bytes 0 .r
  ."  kv_reset_b=" fb-g4-kv-reset-bytes 0 .r
  ."  kv_alloc_b=" fb-g4-kv-allocated-bytes 0 .r
  ."  kv_populated_b=" fb-g4-kv-populated-bytes 0 .r
  ."  kv_scratch_b=" fb-g4-scratch-allocated-bytes 0 .r
  ."  kv_rope_build_us=" fb-g4-rope-build-us 0 .r
  ."  tap_splits=" fb-g4-tap-splits 0 .r
  ."  q8_decode=" fb-gpu-q8-decode$ type
  ."  q8_gemm=" fb-gpu-q8-gemm$ type
  ."  q8_decode_calls=" s" fb-gpu-q8-decode-calls" q8-call0 q8d0 @ q8-delta 0 .r
  ."  q8_r2b8_calls=" s" fb-gpu-q8-r2b8-calls" q8-call0 q8r20 @ q8-delta 0 .r
  ."  q8_r4b4_calls=" s" fb-gpu-q8-r4b4-calls" q8-call0 q8r40 @ q8-delta 0 .r
  ."  q8_r4b8_calls=" s" fb-gpu-q8-r4b8-calls" q8-call0 q8r80 @ q8-delta 0 .r
  ."  q8_fallbacks=" s" fb-gpu-q8-fallbacks" q8-call0 q8fb0 @ q8-delta 0 .r
  ."  vsum_kernel=" fb-gpu-vsum$ type
  ."  vsum_selector=" fb-gpu-vsum-selector$ type
  ."  vsum_opt_calls=" s" mt4-vsum-opt-calls" dyn-var@ 0 .r
  ."  vsum_inc_calls=" s" mt4-vsum-inc-calls" dyn-var@ 0 .r
  ."  vsum_fallbacks=" s" mt4-vsum-fallbacks" dyn-var@ 0 .r
  ."  bf16_kernel=" fb-gpu-bf16-kernel$ type
  ."  rec_kernel=" fb-gpu-rec-kernel$ type
  ."  bf16_a7_calls=" fb-gpu-bf16-a7-calls 0 .r
  ."  bf16_a7_fallbacks=" fb-gpu-bf16-a7-fallbacks 0 .r
  ."  bf16_l2_rows=" fb-last-gpu-bf16-l2-rows 0 .r
  ."  bf16_l3_rows=" fb-last-gpu-bf16-l3-rows 0 .r
  ."  rec_gate_opt_calls=" fb-gpu-rec-gate-opt-calls 0 .r
  ."  rec_gate_host_fallbacks=" fb-gpu-rec-gate-host-fallbacks 0 .r
  ."  rec_gate_req_total=" fb-last-gpu-rec-gate-total 0 .r
  ."  rec_gate_req_fallback=" fb-last-gpu-rec-gate-fallback 0 .r
  ."  rec_gate_req_guard=" fb-last-gpu-rec-gate-guard 0 .r
  ."  rec_gate_req_cert=" fb-last-gpu-rec-gate-cert 0 .r
  ."  rec_sig_opt_calls=" fb-gpu-rec-sig-opt-calls 0 .r
  ."  rec_sig_req_total=" fb-last-gpu-rec-sig-total 0 .r
  ."  rec_sig_req_fallback=" fb-last-gpu-rec-sig-fallback 0 .r
  ."  ids=" ng print-ids cr ;

: main ( -- )
  { | ma mu pa pu ba bu bf16a bf16u nw bs ctx maxn bgrp grp warm t0 load_us ng }
  s" B4D_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s to mu to ma
  s" B4D_PROMPT_FILE" s" " env-s to pu to pa
  s" B4D_BACKEND" s" metal" env-s to bu to ba
  s" B4D_BF16" s" auto" env-s to bf16u to bf16a
  s" B4D_WORKERS" 10 env-u to nw
  s" B4D_BATCH" 32 env-u to bs
  s" B4D_CONTEXT" 4096 env-u to ctx
  s" B4D_MAX_NEW" 48 env-u to maxn
  s" B4D_BF16_GROUP" 1 env-u to bgrp
  s" B4D_GRAPH" 2 env-u to grp
  s" B4D_WARMUP" 1 env-u to warm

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
    s" B4D_BF16_KERNEL" s" a7" env-s
    2dup s" inc" str= if 2drop s" metal-use-bf16-inc" opt-run else
    2dup s" a7all" str= if 2drop s" metal-use-bf16-a7all" opt-run else
    2drop s" metal-use-bf16-a7" opt-run then then
    s" B4D_REC_KERNEL" s" opt" env-s
    2dup s" inc" str= if 2drop s" metal-use-rec-inc" opt-run else
    2drop s" metal-use-rec-opt" opt-run then
    grp 0 = if s" metal-use-graph-off" opt-run
    else grp 1 = if s" metal-use-graph-ffn" opt-run
    else grp 2 = if s" metal-use-graph-layer" opt-run
    else grp 3 = if s" metal-use-graph-rec" opt-run
    else s" metal-use-graph-full" opt-run
    then then then then
  then
  bs fb-set-batch-size
  s" B4D_REUSE" 0 env-u fb-set-state-reuse
  fb-sampler-greedy

  ." META model=" fb-model-config$ type
  ."  backend=" ba bu type
  ."  bf16=" fb-gpu-bf16-mode$ type
  ."  bf16_grp=" bgrp 0 .r
  ."  bf16_kernel=" fb-gpu-bf16-kernel$ type
  ."  rec_kernel=" fb-gpu-rec-kernel$ type
  ."  graph=" fb-gpu-graph-mode$ type
  ."  kernel=" fb-gpu-kernel$ type
  ."  q8_decode=" fb-gpu-q8-decode$ type
  ."  q8_gemm=" fb-gpu-q8-gemm$ type
  ."  vsum=" fb-gpu-vsum$ type
  ."  vsum_selector=" fb-gpu-vsum-selector$ type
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
  g4-clear-stats
  q8-capture

  pid-buf pid-len @ maxn fb-generate-tokens to ng
  s" MEASURED" ng print-metrics

  fb-close
  ." CLOSE live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
