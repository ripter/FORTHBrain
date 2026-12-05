\ Experiment 009I.4D Milestone D — 5-Turn Conversation Benchmark (Batching + Reuse).
\ Repeats the exact Experiment 009I.4C deterministic W5 "COBALT" workload across
\ sequential (B=1) vs batched (B=8) prefill and forced vs incremental state reuse.
\ Env vars:
\   FB_BENCH_MODEL_KIND : smollm2 | qwen08b | qwen27b
\   FB_BENCH_MODEL_PATH : optional GGUF override
\   FB_BENCH_MODE       : forced | incremental
\   FB_BENCH_BATCH      : batch size in [1, 32] (default 8)
\   FB_BENCH_WORKERS    : worker count
\   FB_BENCH_CAP        : context capacity (default 256)
\   FB_BENCH_CHAT_ID    : optional serializer override
\   FB_DUMP_HIDDEN      : optional Turn-5 hidden binary dump
\   FB_DUMP_LOGITS      : optional Turn-5 logits binary dump

require ../../../forthbrain.fs
require ../../../src/chat-session.fs

: env-or ( a u da du -- a2 u2 )
  { da du } getenv dup 0= if 2drop da du then ;

: env-int-or ( a u dflt -- n )
  { dflt } getenv dup 0= if 2drop dflt exit then
  0 0 2swap >number nip 0= if d>s else 2drop dflt then ;

: kind$ ( -- a u ) s" FB_BENCH_MODEL_KIND" s" qwen08b" env-or ;
: mode$ ( -- a u ) s" FB_BENCH_MODE" s" incremental" env-or ;

: default-path$ ( -- a u )
  kind$ s" smollm2" str= if
    s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" exit
  then
  kind$ s" qwen27b" str= if
    s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" exit
  then
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" ;

: model-path$ ( -- a u ) s" FB_BENCH_MODEL_PATH" default-path$ env-or ;
: default-workers ( -- n )
  kind$ s" qwen27b" str= if 10 exit then
  kind$ s" qwen08b" str= if 8 exit then
  1 ;

: write-bin ( addr bytes path-a path-u -- )
  w/o create-file throw >r
  r@ write-file throw
  r> close-file throw ;

Create bw-msg 32768 allot
Create bw-ids 4096 cells allot
Create bw-asst 4096 allot

: run-conv-bench ( -- )
  default-workers { nw }
  s" FB_BENCH_WORKERS" nw env-int-or to nw
  s" FB_BENCH_BATCH" 8 env-int-or { bsz }
  s" FB_BENCH_CAP" 256 env-int-or { cap }

  kind$ s" smollm2" str= 0= if
    fb-use-native
    nw fb-set-workers
  else
    nw 1 > if fb-use-native nw fb-set-workers then
  then
  bsz fb-set-batch-size

  utime drop { to0 }
  kind$ s" qwen27b" str= if
    model-path$ cap fb-open-experimental-27b
  else
    model-path$ cap fb-open
  then
  utime drop to0 - { open-us }

  s" FB_BENCH_CHAT_ID" getenv dup 0> if
    chat-select-id drop
  else
    2drop
    fb-chat-template dup 0> if
      chat-select-template drop
    else
      2drop s" smollm2" chat-select-id drop
    then
  then
  chat-init
  CHAT-CAP-THINKING chat-capability? if 0 CHAT-SET-THINKING chat-setting! then
  CHAT-CAP-PRESERVE chat-capability? if 1 CHAT-SET-PRESERVE chat-setting! then
  s" Keep answers brief." chat-system!

  fb-sampler-greedy
  0 fb-set-stream

  \ Warmup 1 token (and pre-allocate batch scratch when bsz > 1) so mmap pages
  \ and scratch buffers are warm identically across modes
  bsz 1 > kind$ s" smollm2" str= 0= and if
    bsz s" q35m-ensure-batch" evaluate
  then
  fb-model-vocab 4 * allocate throw { wlog }
  fb-reset
  1 wlog arch-step
  wlog free throw
  fb-reset

  ." BENCH_META kind=" kind$ type
  ."  mode=" mode$ type
  ."  batch_cfg=" fb-batch-size 0 .r
  ."  batch_scratch=" fb-batch-scratch-bytes 0 .r
  ."  chat_id=" chat-active-id type
  ."  workers=" fb-worker-count 0 .r
  ."  cap=" fb-context-capacity 0 .r
  ."  open_us=" open-us 0 .r
  ."  profile=" fb-profile$ type cr

  mode$ s" incremental" str= { use-inc }

  5 0 do
    i case
      0 of 0 s" Remember the codeword COBALT. Reply only OK." chat-add endof
      1 of 0 s" How many bytes are in one Q8_0 block of 32 weights? Reply with just the number." chat-add endof
      2 of 0 s" What does GEMV stand for? Reply in four words." chat-add endof
      3 of 0 s" On Apple M3 Max, how many Performance CPU cores exist? Reply with just the number." chat-add endof
      4 of 0 s" What was the codeword from my first message? Reply with just the word." chat-add endof
    endcase

    utime drop { ts0 }
    bw-msg 32768 chat-build { mlen }
    utime drop ts0 - { ser-us }

    utime drop { tt0 }
    bw-msg mlen bw-ids 4096 fb-tokenize { np }
    utime drop tt0 - { tok-us }

    use-inc if
      bw-ids np 12 fb-generate-tokens-incremental
    else
      bw-ids np 12 fb-generate-tokens
    then { ng }

    fb-stop-reason GEN-STOP-EOG = if ng 1- else ng then { ntext }
    cgen-out-ids ntext bw-asst 4096 fb-decode { alen }
    1 bw-asst alen chat-add

    ." TURN turn=" i 1+ 0 .r
    ."  ser_bytes=" mlen 0 .r
    ."  ser_us=" ser-us 0 .r
    ."  tok_us=" tok-us 0 .r
    ."  prompt_tokens=" fb-last-prompt-tokens 0 .r
    ."  reused_tokens=" fb-last-reused-tokens 0 .r
    ."  new_prompt_tokens=" fb-last-new-prompt-tokens 0 .r
    ."  eff_batch=" fb-last-effective-batch 0 .r
    ."  batch_fb=" fb-last-batch-fallback$ type
    ."  full_replay=" fb-last-full-replay? if 1 else 0 then 0 .r
    ."  replay_reason=" fb-last-replay-reason$ type
    ."  prefill_us=" fb-last-prefill-us 0 .r
    ."  ttft_us=" fb-last-ttft-us 0 .r
    ."  gen_tokens=" ng 0 .r
    ."  decode_fwd_calls=" ng 1- 0 max 0 .r
    ."  decode_us=" fb-last-decode-us 0 .r
    ."  total_us=" fb-last-total-us 0 .r
    ."  context_used=" fb-context-used 0 .r
    ."  stop=" fb-stop-reason 0 .r
    ."  ids=" ng 0 ?do i 0> if ." ," then i fb-last-token-id 0 .r loop
    ."  reply=[" bw-asst alen type ." ]" cr
  loop

  s" FB_DUMP_HIDDEN" getenv dup 0> if
    { hp hu }
    kind$ s" smollm2" str= if
      s" kv-step-norm" evaluate fb-model-width 4 * hp hu write-bin
    else
      s" q35m-hidden" evaluate hp hu write-bin
    then
  else 2drop then

  s" FB_DUMP_LOGITS" getenv dup 0> if
    { lp lu }
    cgen-logits-buf fb-model-vocab 4 * lp lu write-bin
  else 2drop then

  fb-close
  ." BENCH_DONE" cr ;

run-conv-bench
bye
