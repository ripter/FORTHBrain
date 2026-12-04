\ Experiment 009I.4A — Complete-Model Baseline & Worker-Scaling Benchmark Driver
\ Supports:
\   FB_EXP_27B  (1 = Qwen3.8-27B, 0 = Qwen3.5-0.8B)
\   FB_WORKERS  (1..16)
\   FB_CAP      (context capacity, default 128)
\   FB_REPS     (repetitions per workload, default 3)
\   FB_MODE     (0 = scaling W1+W2, 1 = full baseline W1+W2+W3+W5, 2 = cap/reset probe)

require ../../forthbrain.fs
require ../../src/chat-session.fs

: env-u-or ( c-addr u default -- u )
  { ca cu def }
  ca cu getenv dup 0= if 2drop def exit then
  0 0 2swap >number 2drop d>s ;

: env-str-or ( c-addr u def-a def-u -- a u )
  { ca cu da du }
  ca cu getenv dup 0= if 2drop da du then ;

Variable bw-is-27b
Variable bw-nw
Variable bw-cap
Variable bw-reps
Variable bw-mode
Variable bw-spin
Variable bw-open-us

: bw-open ( -- )
  s" FB_EXP_27B" 1 env-u-or bw-is-27b !
  s" FB_WORKERS" 1 env-u-or bw-nw !
  s" FB_CAP" 128 env-u-or bw-cap !
  s" FB_REPS" 3 env-u-or bw-reps !
  s" FB_MODE" 0 env-u-or bw-mode !
  s" FB_SPIN" 5000 env-u-or bw-spin !

  fb-use-native
  utime drop { t0 }
  bw-is-27b @ if
    s" FB_MODEL" s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-str-or
    bw-cap @ fb-open-experimental-27b
  else
    s" FB_MODEL" s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" env-str-or
    bw-cap @ fb-open
  then
  utime drop t0 - bw-open-us !

  bw-nw @ 1 > if
    bw-nw @ s" forthbrain-parallel-on" fb-run-word? 0= if
      drop s" parallel backend unavailable" exception throw
    then
    bw-spin @ s" pool-set-spin" fb-run-word? 0= if drop then
    fb-reset
  then

  fb-chat-template dup if chat-select-template if chat-init then else 2drop then
  CHAT-CAP-THINKING chat-capability? if 0 CHAT-SET-THINKING chat-setting! then
  0 fb-set-stream
  fb-sampler-greedy ;

bw-open

0 Value bw-logits
Create bw-msg 32768 allot
Create bw-ids 4096 cells allot
Create bw-hi-ids 16 cells allot

: init-hi-ids ( -- )
  248045 bw-hi-ids  0 cells + !
  846    bw-hi-ids  1 cells + !
  198    bw-hi-ids  2 cells + !
  12675  bw-hi-ids  3 cells + !
  248046 bw-hi-ids  4 cells + !
  198    bw-hi-ids  5 cells + !
  248045 bw-hi-ids  6 cells + !
  74455  bw-hi-ids  7 cells + !
  198    bw-hi-ids  8 cells + !
  248068 bw-hi-ids  9 cells + !
  271    bw-hi-ids 10 cells + !
  248069 bw-hi-ids 11 cells + !
  271    bw-hi-ids 12 cells + ! ;

: print-gen-ids ( n -- )
  0 ?do
    i if [char] , emit then
    i fb-last-token-id 0 .r
  loop ;

: print-prompt-ids ( addr n -- )
  { addr n }
  n 0 ?do
    i if [char] , emit then
    addr i cells + @ 0 .r
  loop ;

\ W1: Single-token decode (tok=760 at pos=0)
: run-w1 ( -- )
  bw-reps @ 0 do
    fb-reset
    utime drop { t0 }
    760 q35m-core
    utime drop t0 - { trunk-us }
    utime drop { t1 }
    bw-logits q35m-logits
    utime drop t1 - { logits-us }
    utime drop { t2 }
    bw-logits fb-model-vocab op-select-token { top1 }
    utime drop t2 - { samp-us }
    ." W1_SINGLE rep=" i 0 .r
    ."  trunk_us=" trunk-us 0 .r
    ."  logits_us=" logits-us 0 .r
    ."  sample_us=" samp-us 0 .r
    ."  total_us=" trunk-us logits-us + samp-us + 0 .r
    ."  top1=" top1 0 .r cr
  loop ;

\ W2: Short prompt (13 tokens "Hi") + max_new=16 greedy generation
: run-w2 ( -- )
  bw-reps @ 0 do
    bw-hi-ids 13 16 fb-generate-tokens { ng }
    ." W2_SHORT rep=" i 0 .r
    ."  prompt_tokens=13"
    ."  prefill_us=" fb-last-prefill-us 0 .r
    ."  ttft_us=" fb-last-ttft-us 0 .r
    ."  gen_tokens=" ng 0 .r
    ."  decode_fwd_calls=" ng 1- 0 max 0 .r
    ."  decode_us=" fb-last-decode-us 0 .r
    ."  decode_fwd_us=" cgen-decode-fwd-us @ 0 .r
    ."  sample_us=" cgen-sample-us @ 0 .r
    ."  total_us=" fb-last-total-us 0 .r
    ."  stop=" fb-stop-reason 0 .r
    ."  ids=" ng print-gen-ids cr
  loop ;

\ W3: Moderate prompt (~64 tokens serialized chat) + max_new=12 greedy generation
: prepare-w3-prompt ( -- n-ids )
  chat-clear
  s" Keep answers brief and factual." chat-system!
  0 s" Explain in three short bullet points why unified memory bandwidth governs autoregressive large language model token generation on CPU, and distinguish prefill from single-token decode." chat-add
  utime drop { ts0 }
  bw-msg 32768 chat-build { mlen }
  utime drop ts0 - { ser-us }
  utime drop { tt0 }
  bw-msg mlen bw-ids 4096 fb-tokenize { np }
  utime drop tt0 - { tok-us }
  ." W3_PROMPT_META bytes=" mlen 0 .r
  ."  tokens=" np 0 .r
  ."  serialize_us=" ser-us 0 .r
  ."  tokenize_us=" tok-us 0 .r
  ."  prompt_ids=" bw-ids np print-prompt-ids cr
  np ;

: run-w3 ( -- )
  prepare-w3-prompt { np }
  bw-reps @ 0 do
    bw-ids np 8 fb-generate-tokens { ng }
    ." W3_MOD rep=" i 0 .r
    ."  prompt_tokens=" np 0 .r
    ."  prefill_us=" fb-last-prefill-us 0 .r
    ."  ttft_us=" fb-last-ttft-us 0 .r
    ."  gen_tokens=" ng 0 .r
    ."  decode_fwd_calls=" ng 1- 0 max 0 .r
    ."  decode_us=" fb-last-decode-us 0 .r
    ."  decode_fwd_us=" cgen-decode-fwd-us @ 0 .r
    ."  sample_us=" cgen-sample-us @ 0 .r
    ."  total_us=" fb-last-total-us 0 .r
    ."  stop=" fb-stop-reason 0 .r
    ."  ids=" ng print-gen-ids cr
  loop ;

\ W5: 5-turn conversation prefill growth & cumulative reprocessing benchmark
Create turn-asst 4096 allot
: run-w5-conv ( -- )
  chat-clear
  s" Keep answers brief." chat-system!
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
    utime drop { ttk0 }
    bw-msg mlen bw-ids 4096 fb-tokenize { np }
    utime drop ttk0 - { tok-us }
    bw-ids np 12 fb-generate-tokens { ng }
    \ Decode non-EOG generated tokens to text and commit assistant reply to chat history
    fb-stop-reason GEN-STOP-EOG = if ng 1- else ng then { ntext }
    cgen-out-ids ntext turn-asst 4096 fb-decode { alen }
    1 turn-asst alen chat-add
    ." W5_TURN turn=" i 1+ 0 .r
    ."  ser_bytes=" mlen 0 .r
    ."  ser_us=" ser-us 0 .r
    ."  tok_us=" tok-us 0 .r
    ."  prompt_tokens=" np 0 .r
    ."  prefill_us=" fb-last-prefill-us 0 .r
    ."  ttft_us=" fb-last-ttft-us 0 .r
    ."  gen_tokens=" ng 0 .r
    ."  decode_fwd_calls=" ng 1- 0 max 0 .r
    ."  decode_us=" fb-last-decode-us 0 .r
    ."  total_us=" fb-last-total-us 0 .r
    ."  reply=[" turn-asst alen type ." ]" cr
  loop ;

\ W4: Context capacity / reset / cached-attention depth probe
: run-w4-cap ( -- )
  10 0 do
    utime drop { tr0 }
    fb-reset
    utime drop tr0 - { rst-us }
    ." W4_RESET rep=" i 0 .r ."  cap=" bw-cap @ 0 .r ."  reset_us=" rst-us 0 .r cr
  loop
  \ Also measure op-attn-cached directly at synthetic cached sequence depths up to cap
  fb-reset
  760 bw-logits arch-step
  \ Populate synthetic finite K/V entries in block 3 so op-attn-cached runs cleanly at pos = 0..cap-1
  bw-cap @ 0 do
    i q35-pos-base i cells + !
  loop
  bw-cap @ q35-kv-len-v !
  1   bw-cap @ <= if
    20 0 do utime drop { t0 } q35-b-q 3 0 q35-kv-k-ptr 3 0 q35-kv-v-ptr q35-b-attn 0 q35-n-head @ q35-n-kv @ q35-hd @ q35-scores op-attn-cached utime drop t0 - { dt } i 19 = if ." W4_ATTN_1LAYER nvalid=1 us=" dt 0 .r cr then loop
  then
  64  bw-cap @ <= if
    20 0 do utime drop { t0 } q35-b-q 3 0 q35-kv-k-ptr 3 0 q35-kv-v-ptr q35-b-attn 63 q35-n-head @ q35-n-kv @ q35-hd @ q35-scores op-attn-cached utime drop t0 - { dt } i 19 = if ." W4_ATTN_1LAYER nvalid=64 us=" dt 0 .r cr then loop
  then
  512 bw-cap @ <= if
    20 0 do utime drop { t0 } q35-b-q 3 0 q35-kv-k-ptr 3 0 q35-kv-v-ptr q35-b-attn 511 q35-n-head @ q35-n-kv @ q35-hd @ q35-scores op-attn-cached utime drop t0 - { dt } i 19 = if ." W4_ATTN_1LAYER nvalid=512 us=" dt 0 .r cr then loop
  then
  2048 bw-cap @ <= if
    20 0 do utime drop { t0 } q35-b-q 3 0 q35-kv-k-ptr 3 0 q35-kv-v-ptr q35-b-attn 2047 q35-n-head @ q35-n-kv @ q35-hd @ q35-scores op-attn-cached utime drop t0 - { dt } i 19 = if ." W4_ATTN_1LAYER nvalid=2048 us=" dt 0 .r cr then loop
  then
  4096 bw-cap @ <= if
    20 0 do utime drop { t0 } q35-b-q 3 0 q35-kv-k-ptr 3 0 q35-kv-v-ptr q35-b-attn 4095 q35-n-head @ q35-n-kv @ q35-hd @ q35-scores op-attn-cached utime drop t0 - { dt } i 19 = if ." W4_ATTN_1LAYER nvalid=4096 us=" dt 0 .r cr then loop
  then
  fb-reset ;

: run-main ( -- )
  init-hi-ids
  fb-model-vocab 4 * allocate throw to bw-logits

  ." META is_27b=" bw-is-27b @ 0 .r
  ."  workers=" fb-worker-count 0 .r
  ."  spin=" bw-spin @ 0 .r
  ."  cap=" fb-context-capacity 0 .r
  ."  open_us=" bw-open-us @ 0 .r
  ."  brain_open_us=" brain-open-us @ 0 .r
  ."  gguf_meta_us=" g-meta-us @ 0 .r
  ."  gguf_tdir_us=" g-tdir-us @ 0 .r
  ."  alloc_bytes=" q35m-alloc-bytes 0 .r
  ."  state_bytes=" arch-context-bytes 0 .r
  ."  tok_bytes=" tok-mem-usage 0 .r
  ."  profile=" fb-profile$ type cr

  \ Warmup 1 token to fault weight pages into process page tables
  fb-reset
  utime drop { tw0 }
  760 bw-logits arch-step
  utime drop tw0 - { warm-us }
  ." WARMUP_STEP_US=" warm-us 0 .r cr

  bw-mode @ case
    0 of run-w1 run-w2 endof
    1 of run-w1 run-w2 run-w3 run-w5-conv endof
    2 of run-w4-cap run-w1 endof
    3 of run-w3 endof
    4 of run-w5-conv endof
  endcase

  bw-logits free throw
  fb-close ;

run-main
bye
