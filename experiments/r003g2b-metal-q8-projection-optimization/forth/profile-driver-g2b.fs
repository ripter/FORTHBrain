\ R003.G.2B — adapted R003.G.1 profiling driver (q8opt production) (same instrumentation;
\ fixes dyn-call1? void stack drop underflow and reports effective vsum kernel/selector).
\
\ Wraps no operation binding; preserves graph topology, batching, kernel
\ selection and numerical behavior. Profiles:
\   - existing non-wrapping C-side command-buffer timeline profiler
\     (GPUStart/GPUEnd, encode/commit/wait/queue-delay/idle-gap, transfers)
\   - existing host CPU stage timers q35-*/q35r-* (utime deltas)
\   - optional host-only per-kernel dispatch counts (diagnostic bridge)
\
\ Environment:
\   R1_MODEL        GGUF path (default 27B)
\   R1_PROMPT_FILE  space-separated token IDs
\   R1_BACKEND      metal | native (default metal)
\   R1_GRAPH        2 | 3 | 4 (default 4)
\   R1_BF16         off | auto | output | strict (default auto)
\   R1_WORKERS      10 | 8 (default 10)
\   R1_BATCH        32
\   R1_CONTEXT      4096
\   R1_MAX_NEW      48 (use 1 for prefill-only phase)
\   R1_WARMUP       1 (2-token warmup + fb-reset before measured request)
\   R1_REUSE        0
\   R1_PROF_TIMELINE 1
\   R1_PROF_CPU      1
\   R1_PROF_KERNELS  1
\   R1_CSV          optional timeline CSV output path
\   R1_LABEL        label printed on PROF line
require ../../../forthbrain.fs
require ../../r003g1-metal-performance-characterization/forth/profile-kernels.fs

: env-s ( a u da du -- a u ) { a u da du } a u getenv dup 0= if 2drop da du then ;
: env-u ( a u def -- n ) { a u def } a u getenv dup 0= if 2drop def exit then 0 0 2swap >number nip 0= if d>s else 2drop def then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-var@ ( a u -- val ) dyn-xt execute @ ;
: dyn-var! ( val a u -- ) dyn-xt execute ! ;
: dyn-call1 ( x a u -- ) dyn-xt execute ;
: dyn-pf@ ( idx -- ) ( F: -- r )
  s" metal-prof@" find-name ?dup if name>interpret execute else drop 0e then ;
: dyn-var@0 ( a u -- v )
  find-name ?dup if name>interpret execute @ else drop 0 then ;
: dyn-var!? ( val a u -- )
  find-name ?dup if name>interpret execute ! else drop then ;
: dyn-call1? ( x a u -- )
  find-name ?dup if name>interpret execute else drop then ;
: dyn-run? ( a u -- ) find-name ?dup if name>interpret execute then ;
: r1>z ( address length -- z-address )
  { address length } length 1+ allocate throw { z }
  address z length move 0 z length + c! z ;

8192 constant MAX-PIDS
Create pid-buf MAX-PIDS cells allot
Variable pid-len 0 pid-len !
Create warm-t2 2 cells allot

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
        pid-len @ MAX-PIDS < if val pid-buf pid-len @ cells + ! 1 pid-len +! then
        0 to val  0 to ind
      then
    then
    pos 1+ to pos
  repeat
  ind if
    pid-len @ MAX-PIDS < if val pid-buf pid-len @ cells + ! 1 pid-len +! then
  then
  fa free throw ;

: dump-prof-summary ( la lu wus ng -- )
  { la lu wus ng }
  s" metal-prof-summary" dyn-run?
  cr ." PROF label=" la lu type
  ."  backend=" s" R1_BACKEND" s" metal" env-s type
  ."  bf16=" fb-gpu-bf16-mode$ type
  ."  graph=" fb-gpu-graph-mode$ type
  ."  kernel=" fb-gpu-kernel$ type
  ."  q8_decode=" fb-gpu-q8-decode$ type
  ."  q8_gemm=" fb-gpu-q8-gemm$ type
  ."  q8_decode_calls=" s" mt-q8opt-decode-calls" dyn-var@0 0 .r
  ."  q8_r2b8_calls=" s" mt-q8opt-r2b8-calls" dyn-var@0 0 .r
  ."  q8_r4b4_calls=" s" mt-q8opt-r4b4-calls" dyn-var@0 0 .r
  ."  q8_r4b8_calls=" s" mt-q8opt-r4b8-calls" dyn-var@0 0 .r
  ."  q8_fallbacks=" s" mt-q8opt-fallbacks" dyn-var@0 0 .r
  ."  vsum_kernel=" fb-gpu-vsum$ type
  ."  vsum_selector=" fb-gpu-vsum-selector$ type
  ."  vsum_opt_calls=" s" mt4-vsum-opt-calls" dyn-var@0 0 .r
  ."  vsum_inc_calls=" s" mt4-vsum-inc-calls" dyn-var@0 0 .r
  ."  vsum_fallbacks=" s" mt4-vsum-fallbacks" dyn-var@0 0 .r
  ."  batch=" fb-batch-size 0 .r
  ."  eff_b=" fb-last-effective-batch 0 .r
  ."  wall_us=" wus 0 .r
  ."  prompt_n=" fb-last-prompt-tokens 0 .r
  ."  gen_n=" ng 0 .r
  ."  decode_steps=" ng 1- 0 max 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  ttft_us=" fb-last-ttft-us 0 .r
  ."  total_us=" fb-last-total-us 0 .r
  ."  c_cmds=" 0 dyn-pf@ fround f>s 0 .r
  ."  c_disp=" 1 dyn-pf@ fround f>s 0 .r
  ."  c_bar=" 2 dyn-pf@ fround f>s 0 .r
  ."  c_drop=" 3 dyn-pf@ fround f>s 0 .r
  ."  c_enc_us=" 4 dyn-pf@ fround f>s 0 .r
  ."  c_com_us=" 5 dyn-pf@ fround f>s 0 .r
  ."  c_wait_us=" 6 dyn-pf@ fround f>s 0 .r
  ."  c_gpu_us=" 7 dyn-pf@ fround f>s 0 .r
  ."  c_drv_us=" 8 dyn-pf@ fround f>s 0 .r
  ."  c_qdelay_us=" 9 dyn-pf@ fround f>s 0 .r
  ."  c_postw_us=" 10 dyn-pf@ fround f>s 0 .r
  ."  c_ovl_cpu_us=" 11 dyn-pf@ fround f>s 0 .r
  ."  c_use_wait_us=" 12 dyn-pf@ fround f>s 0 .r
  ."  c_true_sync_us=" 13 dyn-pf@ fround f>s 0 .r
  ."  c_idle_gap_us=" 14 dyn-pf@ fround f>s 0 .r
  ."  c_ul_us=" 15 dyn-pf@ fround f>s 0 .r
  ."  c_ul_b=" 16 dyn-pf@ fround f>s 0 .r
  ."  c_dl_us=" 17 dyn-pf@ fround f>s 0 .r
  ."  c_dl_b=" 18 dyn-pf@ fround f>s 0 .r
  ."  c_gpu_valid=" 19 dyn-pf@ fround f>s 0 .r
  ."  gpu_calls=" fb-last-gpu-projection-calls 0 .r
  ."  dispatches=" fb-last-gpu-dispatches 0 .r
  ."  cmd_bufs=" fb-last-gpu-cmd-buffers 0 .r
  ."  sync_waits=" fb-last-gpu-sync-waits 0 .r
  ."  grouped_cmds=" fb-last-gpu-grouped-cmds 0 .r
  ."  graph_chains=" fb-last-gpu-graph-chains 0 .r
  ."  graph_saved_waits=" fb-last-gpu-graph-saved-waits 0 .r
  ."  graph_barriers=" fb-last-gpu-graph-barriers 0 .r
  ."  arena_b=" s" gx-default-ctx" find-name ?dup if name>interpret execute
      s" gx-arena-bytes" find-name ?dup if name>interpret execute else drop 0 then
    else 0 then 0 .r
  ."  rec_arena_b=" s" gx-default-ctx" find-name ?dup if name>interpret execute
      s" gx-rec-bytes" find-name ?dup if name>interpret execute else drop 0 then
    else 0 then 0 .r
  ."  gpu_exec_us=" fb-last-gpu-execution-us 0 .r
  ."  gpu_wait_us=" fb-last-gpu-wait-us 0 .r
  ."  gpu_submit_us=" fb-last-gpu-submission-us 0 .r
  ."  bf16_gpu_calls=" fb-last-gpu-bf16-projection-calls 0 .r
  ."  bf16_gemv=" fb-last-gpu-bf16-gemv-calls 0 .r
  ."  bf16_gemm=" fb-last-gpu-bf16-gemm-calls 0 .r
  ."  bf16_cpu_calls=" fb-last-gpu-bf16-cpu-calls 0 .r
  ."  bf16_exec_us=" fb-last-gpu-bf16-exec-us 0 .r
  ."  cpu_q8_calls=" s" mt-req-cpu-q8-calls" dyn-var@0 0 .r
  ."  rec_core_gpu_layers=" s" mt-rec-gpu-chains" dyn-var@0 0 .r
  ."  rec_cpu_fallbacks=" s" mt-rec-cpu-fallbacks" dyn-var@0 0 .r
  ."  attn_blocks=" fb-g4-attn-blocks 0 .r
  ."  attn_batch_blocks=" fb-g4-attn-batch-blocks 0 .r
  ."  attn_fallbacks=" fb-g4-attn-fallbacks 0 .r
  ."  kv_writes=" fb-g4-kv-writes 0 .r
  ."  kv_alloc_b=" fb-g4-kv-allocated-bytes 0 .r
  ."  kv_populated_b=" fb-g4-kv-populated-bytes 0 .r
  ."  kv_scratch_b=" fb-g4-scratch-allocated-bytes 0 .r
  ."  tap_splits=" fb-g4-tap-splits 0 .r
  ."  q35_norm_us=" s" q35-prof-norm-us" dyn-var@0 0 .r
  ."  q35_proj_us=" s" q35-prof-proj-us" dyn-var@0 0 .r
  ."  q35_rope_us=" s" q35-prof-rope-us" dyn-var@0 0 .r
  ."  q35_attn_us=" s" q35-prof-attn-us" dyn-var@0 0 .r
  ."  q35_gate_us=" s" q35-prof-gate-us" dyn-var@0 0 .r
  ."  q35_ffn_us=" s" q35-prof-ffn-us" dyn-var@0 0 .r
  ."  q35_kv_us=" s" q35-prof-kv-us" dyn-var@0 0 .r
  ."  q35_elem_us=" s" q35-prof-elem-us" dyn-var@0 0 .r
  ."  q35r_norm_us=" s" q35r-prof-norm-us" dyn-var@0 0 .r
  ."  q35r_proj_us=" s" q35r-prof-proj-us" dyn-var@0 0 .r
  ."  q35r_conv_us=" s" q35r-prof-conv-us" dyn-var@0 0 .r
  ."  q35r_gate_us=" s" q35r-prof-gate-us" dyn-var@0 0 .r
  ."  q35r_delta_us=" s" q35r-prof-delta-us" dyn-var@0 0 .r
  ."  q35r_onorm_us=" s" q35r-prof-onorm-us" dyn-var@0 0 .r
  ."  q35r_outp_us=" s" q35r-prof-outproj-us" dyn-var@0 0 .r
  ."  q35r_ffn_us=" s" q35r-prof-ffn-us" dyn-var@0 0 .r
  ."  q35r_state_us=" s" q35r-prof-state-us" dyn-var@0 0 .r
  ."  q35r_elem_us=" s" q35r-prof-elem-us" dyn-var@0 0 .r
  ."  ids=" ng 0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop cr ;

: setup-backend ( -- )
  { | ba bu grp bs nw bf16a bf16u }
  s" R1_BACKEND" s" metal" env-s to bu to ba
  s" R1_GRAPH" 4 env-u to grp
  s" R1_BATCH" 32 env-u to bs
  s" R1_WORKERS" 10 env-u to nw
  s" R1_BF16" s" auto" env-s to bf16u to bf16a
  nw fb-set-workers
  ba bu s" native" str= if
    fb-use-native
    s" forthbrain-parallel-r002-gemm" find-name ?dup if nw swap name>interpret execute then
    s" forthbrain-elem-on" opt-run
  else
    fb-use-metal
    s" forthbrain-parallel-r002-gemm" find-name ?dup if nw swap name>interpret execute then
    s" forthbrain-elem-on" opt-run
    s" mt-overlay-q8" opt-run
    bf16a bf16u s" off" str= if s" metal-use-bf16-off" opt-run
    else bf16a bf16u s" output" str= if s" metal-use-bf16-output" opt-run
    else bf16a bf16u s" strict" str= if s" metal-use-bf16-strict" opt-run
    else s" metal-use-bf16-auto" opt-run
    then then then
    grp 2 = if s" metal-use-graph-layer" opt-run
    else grp 3 = if s" metal-use-graph-rec" opt-run
    else s" metal-use-graph-full" opt-run
    then then
  then
  bs fb-set-batch-size
  s" R1_REUSE" 0 env-u fb-set-state-reuse
  0 fb-set-stream
  fb-sampler-greedy ;

: main ( -- )
  { | ma mu pa pu maxn ctx csva csvu la lu ng t0 wall tl cp kp warm }
  s" R1_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s to mu to ma
  s" R1_PROMPT_FILE" s" " env-s to pu to pa
  s" R1_CONTEXT" 4096 env-u to ctx
  s" R1_MAX_NEW" 48 env-u to maxn
  s" R1_WARMUP" 1 env-u to warm
  s" R1_PROF_TIMELINE" 1 env-u to tl
  s" R1_PROF_CPU" 1 env-u to cp
  s" R1_PROF_KERNELS" 1 env-u to kp
  s" R1_CSV" s" " env-s to csvu to csva
  s" R1_LABEL" s" run" env-s to lu to la
  pa pu load-prompt-ids

  ma mu ctx fb-load
  setup-backend

  warm 0<> if
    999 warm-t2 ! 1000 warm-t2 cell+ !
    warm-t2 2 2 fb-generate-tokens drop
    fb-reset
  then

  s" fbm-prof-reset" dyn-run?
  s" q35-prof-reset" dyn-run?
  s" q35r-prof-reset" dyn-run?
  kp 0<> if kprof-reset then
  tl 0<> if 1 s" mt-prof-on" dyn-var!? 1 s" fbm-prof-set-enabled" dyn-call1? else
    0 s" mt-prof-on" dyn-var!? 0 s" fbm-prof-set-enabled" dyn-call1? then
  cp 0<> if 1 s" q35-prof-on" dyn-var!? 1 s" q35r-prof-on" dyn-var!? else
    0 s" q35-prof-on" dyn-var!? 0 s" q35r-prof-on" dyn-var!? then
  kp 0<> if 1 kprof-enable else 0 kprof-enable then

  utime drop to t0
  pid-buf pid-len @ maxn fb-generate-tokens to ng
  utime drop t0 - to wall

  0 kprof-enable
  0 s" mt-prof-on" dyn-var!?
  0 s" fbm-prof-set-enabled" dyn-call1?
  0 s" q35-prof-on" dyn-var!?
  0 s" q35r-prof-on" dyn-var!?
  la lu wall ng dump-prof-summary
  kp 0<> if ." KPROF_BEGIN" cr kprof-dump ." KPROF_END" cr then
  csvu 0> if
    csva csvu r1>z dup s" metal-prof-dump-csv" dyn-xt execute free throw
  then
  fb-close
  ." DONE live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
