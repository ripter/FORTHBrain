\ R003.F.4B Milestone 6 — Non-wrapping, overlap-aware production-path profiler.
\ Supports PF_GRAPH=0 (R003.F.3B off), 1 (R003.F.4A FFN chain), 2 (R003.F.4B connected layers).
\ Does NOT wrap any Defer op binding; preserves full B=32 batching, signatures,
\ incremental reuse, and exact numerical parity.
require ../../../forthbrain.fs

: env-s ( a u da du -- a u ) { a u da du } a u getenv dup 0= if 2drop da du then ;
: env-u ( a u def -- n ) { a u def } a u getenv dup 0= if 2drop def exit then 0 0 2swap >number nip 0= if d>s else 2drop def then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- val ) dyn-xt execute ;
: dyn-var@ ( a u -- val ) dyn-xt execute @ ;
: dyn-var! ( val a u -- ) dyn-xt execute ! ;
: dyn-call1 ( x a u -- ) dyn-xt execute ;
: dyn-pf@ ( idx -- ) ( F: -- r ) s" metal-prof@" dyn-xt execute ;

8192 constant MAX-PIDS
Create pid-buf MAX-PIDS cells allot
Variable pid-len 0 pid-len !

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

: dump-prof-summary ( la lu wus st ng bs -- )
  { la lu wus st ng bs }
  s" metal-prof-summary" opt-run
  cr ." PROF label=" la lu type
  ."  bf16=" fb-gpu-bf16-mode$ type
  ."  graph=" s" PF_GRAPH" 2 env-u 0 .r
  ."  gmode=" fb-gpu-graph-mode$ type
  ."  mode=" fb-gpu-mode$ type
  ."  grp=" s" PF_GRP" 1 env-u 0 .r
  ."  batch=" bs 0 .r
  ."  eff_b=" fb-last-effective-batch 0 .r
  ."  wall_us=" wus 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  ttft_us=" fb-last-ttft-us 0 .r
  ."  total_us=" fb-last-total-us 0 .r
  ."  steps=" st 0 .r
  ."  gen_n=" ng 0 .r
  ."  c_cmds=" 0 dyn-pf@ f>s 0 .r
  ."  c_disp=" 1 dyn-pf@ f>s 0 .r
  ."  c_bar=" 2 dyn-pf@ f>s 0 .r
  ."  c_drop=" 3 dyn-pf@ f>s 0 .r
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
  ."  c_gpu_valid=" 19 dyn-pf@ f>s 0 .r
  ."  q35_norm_us=" s" q35-prof-norm-us" dyn-var@ 0 .r
  ."  q35_proj_us=" s" q35-prof-proj-us" dyn-var@ 0 .r
  ."  q35_rope_us=" s" q35-prof-rope-us" dyn-var@ 0 .r
  ."  q35_attn_us=" s" q35-prof-attn-us" dyn-var@ 0 .r
  ."  q35_gate_us=" s" q35-prof-gate-us" dyn-var@ 0 .r
  ."  q35_ffn_us=" s" q35-prof-ffn-us" dyn-var@ 0 .r
  ."  q35_kv_us=" s" q35-prof-kv-us" dyn-var@ 0 .r
  ."  q35_elem_us=" s" q35-prof-elem-us" dyn-var@ 0 .r
  ."  q35r_norm_us=" s" q35r-prof-norm-us" dyn-var@ 0 .r
  ."  q35r_proj_us=" s" q35r-prof-proj-us" dyn-var@ 0 .r
  ."  q35r_conv_us=" s" q35r-prof-conv-us" dyn-var@ 0 .r
  ."  q35r_gate_us=" s" q35r-prof-gate-us" dyn-var@ 0 .r
  ."  q35r_delta_us=" s" q35r-prof-delta-us" dyn-var@ 0 .r
  ."  q35r_onorm_us=" s" q35r-prof-onorm-us" dyn-var@ 0 .r
  ."  q35r_outp_us=" s" q35r-prof-outproj-us" dyn-var@ 0 .r
  ."  q35r_ffn_us=" s" q35r-prof-ffn-us" dyn-var@ 0 .r
  ."  q35r_state_us=" s" q35r-prof-state-us" dyn-var@ 0 .r
  ."  q35r_elem_us=" s" q35r-prof-elem-us" dyn-var@ 0 .r
  ."  bf16_gpu=" fb-last-gpu-bf16-projection-calls 0 .r
  ."  bf16_cpu=" fb-last-gpu-bf16-cpu-calls 0 .r
  ."  cmd_bufs=" fb-last-gpu-cmd-buffers 0 .r
  ."  sync_waits=" fb-last-gpu-sync-waits 0 .r
  ."  dispatches=" fb-last-gpu-dispatches 0 .r
  ."  gx_chains=" fb-last-gpu-graph-chains 0 .r
  ."  gx_saved=" fb-last-gpu-graph-saved-waits 0 .r
  ."  gx_barriers=" fb-last-gpu-graph-barriers 0 .r
  ."  gx_arena_b=" s" gx-default-ctx" dyn-call0 s" gx-arena-bytes" dyn-xt execute 0 .r cr ;

: dump-steps ( ng -- )
  { ng }
  ." STEPS"
  ng 0 ?do [char] , emit i fb-last-step-us 0 .r loop cr ;

Create p16 16 cells allot
: init-16 16 0 ?do 760 i 37 * + 5000 mod 100 + p16 i cells + ! loop ;

: setup-backend ( -- )
  { | ba bu grp bs nw modea modeu gr }
  s" PF_BF16" s" auto" env-s to bu to ba
  s" PF_GRP" 1 env-u to grp
  s" PF_BATCH" 32 env-u to bs
  s" PF_WORKERS" 10 env-u to nw
  s" PF_MODE" s" grouped" env-s to modeu to modea
  s" PF_GRAPH" 2 env-u to gr
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  modea modeu s" sync" str= if s" metal-use-sync" opt-run else s" metal-use-grouped" opt-run then
  ba bu s" off" str= if s" metal-use-bf16-off" opt-run
  else ba bu s" output" str= if s" metal-use-bf16-output" opt-run
  else ba bu s" strict" str= if s" metal-use-bf16-strict" opt-run
  else s" metal-use-bf16-auto" opt-run
  then then then
  grp s" metal-use-bf16-group" dyn-xt execute
  gr 0 = if s" metal-use-graph-off" opt-run
  else gr 1 = if s" metal-use-graph-ffn" opt-run
  else s" metal-use-graph-layer" opt-run
  then then
  bs fb-set-batch-size
  fb-sampler-greedy ;

: run-one-prof ( ids n maxn la lu csva csvu -- )
  { ids n maxn la lu csva csvu | ng t0 wall }
  fb-reset
  s" fbm-prof-reset" opt-run
  s" q35-prof-reset" opt-run
  s" q35r-prof-reset" opt-run
  1 s" mt-prof-on" dyn-var!
  1 s" fbm-prof-set-enabled" dyn-call1
  1 s" q35-prof-on" dyn-var!
  1 s" q35r-prof-on" dyn-var!
  utime drop to t0
  ids n maxn fb-generate-tokens to ng
  utime drop t0 - to wall
  0 s" mt-prof-on" dyn-var!
  0 s" fbm-prof-set-enabled" dyn-call1
  0 s" q35-prof-on" dyn-var!
  0 s" q35r-prof-on" dyn-var!
  la lu wall maxn 1- 0 max ng s" PF_BATCH" 32 env-u dump-prof-summary
  ng dump-steps
  csvu 0> if
    csva csvu s" >z" dyn-xt execute
    dup s" metal-prof-dump-csv" dyn-xt execute
    free throw
  then ;

: main ( -- )
  { | ma mu pa pu maxn ctx csva csvu la lu mode_s_a mode_s_u }
  init-16
  s" PF_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s to mu to ma
  s" PF_CONTEXT" 4096 env-u to ctx
  s" PF_SUITE" s" baseline" env-s to mode_s_u to mode_s_a
  s" PF_PROMPT_FILE" s" " env-s to pu to pa
  s" PF_GEN" 17 env-u to maxn
  s" PF_CSV" s" " env-s to csvu to csva
  s" PF_LABEL" s" run" env-s to lu to la

  ma mu ctx fb-load
  setup-backend

  \ Warmup
  p16 8 2 fb-generate-tokens drop
  fb-reset

  mode_s_a mode_s_u s" baseline" str= if
    pa pu load-prompt-ids
    pid-buf pid-len @ 1 s" prefill_prompt" s" " run-one-prof
    p16 16 1 s" p16_only" s" " run-one-prof
    p16 16 17 s" p16_plus_d16" csva csvu run-one-prof
  else
    mode_s_a mode_s_u s" single" str= if
      pa pu load-prompt-ids
      pid-buf pid-len @ maxn la lu csva csvu run-one-prof
    then
  then
  fb-close
  ." DONE live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
