\ Experiment 009G.3 — focused Qwen CLI-path performance measurement.
\
\ Measures model open, chat prompt reconstruction/tokenization, prefill, time to
\ first token, incremental decode latency, and end-to-end response time through
\ the public engine. Portable execution only; no new kernels.

require ../forthbrain.fs
require ../src/chat-session.fs
: .flag ( f -- ) if 1 . else 0 . then ;
Variable t0
Variable t1
Variable np
Variable ng
Variable plen
Variable sent
Create ids 2048 cells allot
Create cbuf 32768 allot

: emit-count ( a n -- ) { a n } sent @ n + sent ! ;

: run ( -- )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then
  utime drop t0 !
  64 ['] fb-open catch ?dup if
    drop ." OPEN_FAILED=1" cr fb-close bye
  then
  utime drop t0 @ - ." OPEN_US=" . cr
  ." EXEC_KIND=" fb-execution-kind . ." CAP=" fb-context-capacity . cr

  \ chat prompt exactly as the CLI builds it (exact GGUF template selection)
  fb-chat-template ['] chat-select-template catch ?dup if
    drop ." CHAT_SELECT_FAILED=1" cr fb-close bye
  then drop
  chat-init
  0 s" Hi" chat-add
  utime drop t1 !
  cbuf 32768 chat-build plen !
  cbuf plen @ ids 2048 fb-tokenize np !
  utime drop t1 @ - ." PROMPT_BUILD_TOKENIZE_US=" . cr
  ." CHAT_BYTES=" plen @ . ." PROMPT_TOKENS=" np @ . cr
  ." CHAT_ID=" chat-active-id type ."  THINKING=" CHAT-SET-THINKING chat-setting@ .flag cr

  fb-sampler-greedy
  0 sent !
  ['] emit-count fb-set-emit
  1 fb-set-stream
  ids np @ 4 ['] fb-generate-tokens catch ?dup if
    ." GEN_ERR=" error$ type cr fb-close bye
  then drop
  ." GEN_TOKENS=" fb-last-token-count . ." STOP=" fb-stop-reason . cr
  ." GEN_IDS=" fb-last-token-count 0 ?do i fb-last-token-id . loop cr
  ." STREAM_BYTES=" sent @ . cr
  ." PREFILL_US=" cgen-prefill-us @ . cr
  ." TTFT_US=" cgen-ttft-us @ . cr
  ." TOTAL_US=" cgen-total-us @ . cr
  ." DECODE_FWD_US=" cgen-decode-fwd-us @ . cr
  ." SAMPLE_US=" cgen-sample-us @ . cr
  ." UTF8_US=" cgen-utf8-us @ . cr
  ." STEP_US=" fb-last-token-count 0 ?do cgen-step-us i cells + @ . loop cr
  ." CTX_BYTES=" arch-context-bytes . ." SCRATCH_BYTES=" arch-model-scratch-bytes . cr
  ." LOGITS_BUFFER=" fb-model-vocab 4 * . ." CGEN_MAX_SEQ=" cgen-max-seq @ . cr
  fb-close
  ." PERF_DONE" cr ;
run
bye
