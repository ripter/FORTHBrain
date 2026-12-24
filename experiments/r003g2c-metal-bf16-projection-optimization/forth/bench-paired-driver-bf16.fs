\ R003.G.2C — generated whole-engine benchmark driver (from the archived
\ R003.G.2B driver by tools/make_bench_drivers.py). Q8 selector stays q8opt;
\ the A/B variable is the strict BF16 kernel selector
\ (FORTHBRAIN_METAL_BF16_KERNEL / B4D_BF16_KERNEL = inc | a7 | a7all).
require ../../../forthbrain.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;
: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

8192 constant MAX-PIDS
Create pid-buf MAX-PIDS cells allot
Variable pid-len 0 pid-len !
Create pair-t2 2 cells allot

: load-prompt-ids ( pa pu -- )
  { pa pu | fa fn pos ch val ind }
  0 pid-len !
  pa pu slurp-file to fn to fa
  0 to pos 0 to val 0 to ind
  begin pos fn < while
    fa pos + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if
      val 10 * ch [char] 0 - + to val 1 to ind
    else
      ind if
        pid-len @ MAX-PIDS < if val pid-buf pid-len @ cells + ! 1 pid-len +! then
        0 to val 0 to ind
      then
    then
    pos 1+ to pos
  repeat
  ind if pid-len @ MAX-PIDS < if val pid-buf pid-len @ cells + ! 1 pid-len +! then then
  fa free throw ;

: print-ids ( n -- )
  0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop ;

Variable p-q8d0 Variable p-q8r40 Variable p-q8r80 Variable p-q8fb0
: q8-call0 ( a u -- n ) find-name ?dup if name>interpret execute else drop 0 then ;
: q8-capture ( -- )
  s" fb-gpu-q8-decode-calls" q8-call0 p-q8d0 !
  s" fb-gpu-q8-r4b4-calls" q8-call0 p-q8r40 !
  s" fb-gpu-q8-r4b8-calls" q8-call0 p-q8r80 !
  s" fb-gpu-q8-fallbacks" q8-call0 p-q8fb0 ! ;
: q8-delta ( val base -- n ) - 0 max ;

Variable p-a7b 0 p-a7b !
: run-one { useopt gmode np maxn label-a label-u | ng dec }
  useopt 2 = if s" metal-use-bf16-a7all" opt-run else
  useopt if s" metal-use-bf16-a7" opt-run else s" metal-use-bf16-inc" opt-run then then
  gmode 4 = if s" metal-use-graph-full" opt-run else s" metal-use-graph-layer" opt-run then
  s" metal-use-vsum-optimized" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-reset
  q8-capture
  s" fb-gpu-bf16-a7-calls" q8-call0 p-a7b !
  pid-buf np maxn fb-generate-tokens to ng
  ng 1- 0 max to dec
  cr ." PAIR"
  ."  label=" label-a label-u type
  ."  kernel=" useopt 2 = if ." a7all" else useopt if ." a7" else ." inc" then then
  ."  graph=" gmode 0 .r
  ."  prompt_n=" fb-last-prompt-tokens 0 .r
  ."  new_n=" fb-last-new-prompt-tokens 0 .r
  ."  gen_n=" ng 0 .r
  ."  decode_steps=" dec 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  decode_us=" fb-last-decode-us 0 .r
  ."  ttft_us=" fb-last-ttft-us 0 .r
  ."  total_us=" fb-last-total-us 0 .r
  ."  gpu_exec_us=" fb-last-gpu-execution-us 0 .r
  ."  gpu_wait_us=" fb-last-gpu-wait-us 0 .r
  ."  sync_waits=" fb-last-gpu-sync-waits 0 .r
  ."  q8_dec=" s" fb-gpu-q8-decode-calls" q8-call0 p-q8d0 @ q8-delta 0 .r
  ."  q8_r4b4=" s" fb-gpu-q8-r4b4-calls" q8-call0 p-q8r40 @ q8-delta 0 .r
  ."  q8_r4b8=" s" fb-gpu-q8-r4b8-calls" q8-call0 p-q8r80 @ q8-delta 0 .r
  ."  q8_fb=" s" fb-gpu-q8-fallbacks" q8-call0 p-q8fb0 @ q8-delta 0 .r
  ."  bf16_a7_calls=" s" fb-gpu-bf16-a7-calls" q8-call0 p-a7b @ - 0 .r
  ."  bf16_a7_fallbacks=" s" fb-gpu-bf16-a7-fallbacks" q8-call0 0 .r
  ."  bf16_l2_rows=" s" fb-last-gpu-bf16-l2-rows" q8-call0 0 .r
  ."  bf16_l3_rows=" s" fb-last-gpu-bf16-l3-rows" q8-call0 0 .r
  ."  ids=" ng print-ids cr ;

: main ( -- )
  { | ma mu pa pu reps maxn nw }
  s" PAIR_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s to mu to ma
  ma mu 4096 fb-load
  s" PAIR_WORKERS" 10 env-u to nw
  s" PAIR_REPS" 4 env-u to reps
  s" PAIR_MAX_NEW" 12 env-u to maxn
  s" PAIR_PROMPT_FILE" s" " env-s load-prompt-ids
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" opt-run
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  0 fb-set-stream
  fb-sampler-greedy
  s" metal-use-q8opt" opt-run
  s" metal-use-graph-full" opt-run
  s" metal-use-vsum-optimized" opt-run
  999 pair-t2 ! 1000 pair-t2 cell+ !
  pair-t2 2 2 fb-generate-tokens drop
  fb-reset
  reps 0 ?do
    i 1 and 0= if
      0 2 pid-len @ maxn s" g2_bf16inc" run-one
      1 2 pid-len @ maxn s" g2_bf16a7" run-one
      0 4 pid-len @ maxn s" g4_bf16inc" run-one
      1 4 pid-len @ maxn s" g4_bf16a7" run-one
      2 4 pid-len @ maxn s" g4_bf16all" run-one
    else
      1 4 pid-len @ maxn s" g4_bf16a7" run-one
      2 4 pid-len @ maxn s" g4_bf16all" run-one
      0 4 pid-len @ maxn s" g4_bf16inc" run-one
      1 2 pid-len @ maxn s" g2_bf16a7" run-one
      0 2 pid-len @ maxn s" g2_bf16inc" run-one
    then
  loop
  ." PAIRCLOSE live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr
  fb-close
  ." PAIRDONE" cr ;

main bye
