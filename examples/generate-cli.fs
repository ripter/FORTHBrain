\ FORTHBrain Experiment 007B — Minimal Runnable Text-Generation CLI
\
\ Environment variables (all optional, sensible defaults provided):
\   FB_MODEL    : GGUF path (default: build/models/SmolLM2-135M-Instruct-Q4_0.gguf)
\   FB_PROMPT   : Input text prompt (default: "What is the capital of France?")
\   FB_MODE     : "chat" or "raw" (default: "chat")
\   FB_SYSTEM   : Custom system prompt for chat mode (default: SmolLM2 default)
\   FB_MAX_NEW  : Max generated tokens (default: 24)
\   FB_SAMPLER  : "greedy" or "prob" (default: "greedy")
\   FB_SEED     : 64-bit integer PRNG seed for prob mode (default: 42)
\   FB_WORKERS  : Worker count 1 or 4 (default: 4)
\   FB_CACHED   : 1 = persistent KV cache (default), 0 = uncached Exp 007B path
\   FB_MAX_SEQ  : Context capacity (default: 512 cached, 128 uncached)
\
\ Example:
\   FORTHBRAIN_LIBDIR="$PWD/build" FB_PROMPT="What is the capital of France?" \
\     FB_MODE="chat" FB_CACHED="1" FB_MAX_NEW="24" gforth-fast examples/generate-cli.fs

require ../src/generate-cached.fs

: env-or ( def-a def-u key-a key-u -- a u )
  getenv dup 0> if 2nip else 2drop then ;

: env-int-or ( def key-a key-u -- n )
  getenv dup 0> if
    0 0 2swap >number 2drop d>s nip
  else
    2drop
  then ;

: run-cli ( -- )
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" s" FB_MODEL" env-or brain-open
  1 s" FB_CACHED" env-int-or { cached? }
  cached? if 512 else GEN-DEFAULT-MAX-SEQ then s" FB_MAX_SEQ" env-int-or { mseq }
  cached? if mseq cgen-alloc else mseq gen-alloc then

  4 s" FB_WORKERS" env-int-or { nw }
  nw 1 > if
    cached? if nw model-parallel-lmhead-on else nw model-parallel-all-on then
  then

  42 s" FB_SEED" env-int-or sampler-seed
  s" greedy" s" FB_SAMPLER" env-or s" prob" str= if
    40 0.8e 0.95e sampler-use-prob
  else
    sampler-use-greedy
  then

  24 s" FB_MAX_NEW" env-int-or { maxn }
  s" chat" s" FB_MODE" env-or { ma mu }
  s" What is the capital of France?" s" FB_PROMPT" env-or { pa pu }

  ." === FORTHBrain Text Generation (" cached? if ." cached KV" else ." uncached" then ." ) ===" cr
  ."   mode=" ma mu type ."  workers=" nw 0 .r ."  max_seq=" mseq 0 .r ."  max_new=" maxn 0 .r cr
  cached? if kv-info then
  sampler-info
  ."   prompt: " pa pu type cr
  ." --- output ---" cr

  cached? if
    ma mu s" raw" str= if
      pa pu type
      pa pu maxn generate-raw-cached
    else
      s" " s" FB_SYSTEM" env-or pa pu maxn generate-chat-sys-cached
    then
    { ngen }
    cr ." --- stats ---" cr
    ."   prompt_tokens=" cgen-prompt-len @ 0 .r
    ."  generated_tokens=" ngen 0 .r
    ."  kv_len=" kv-length 0 .r ." /" kv-capacity 0 .r
    ."  stop_reason=" cgen-stop-reason @ 0 .r
    ."  encode_us=" cgen-encode-us @ 0 .r
    ."  prefill_us=" cgen-prefill-us @ 0 .r
    ."  ttft_us=" cgen-ttft-us @ 0 .r
    ."  decode_fwd_us=" cgen-decode-fwd-us @ 0 .r
    ."  total_us=" cgen-total-us @ 0 .r cr
  else
    ma mu s" raw" str= if
      pa pu type
      pa pu maxn generate-raw
    else
      s" " s" FB_SYSTEM" env-or pa pu maxn generate-chat-sys
    then
    { ngen }
    cr ." --- stats ---" cr
    ."   prompt_tokens=" gen-prompt-len @ 0 .r
    ."  generated_tokens=" ngen 0 .r
    ."  stop_reason=" gen-stop-reason @ 0 .r
    ."  encode_us=" gen-encode-us @ 0 .r
    ."  ttft_us=" gen-ttft-us @ 0 .r
    ."  total_us=" gen-total-us @ 0 .r cr
  then

  nw 1 > if model-parallel-off then
  cached? if cgen-free else gen-free then
  brain-close ;

run-cli bye
