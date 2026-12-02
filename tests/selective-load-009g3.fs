\ Experiment 009G.3 — selective architecture/tokenizer loading probe.
\ Opens the model named by FB_SELECT_MODEL through the public engine and reports
\ which implementation packages are present in the process.

require ../forthbrain.fs
: .flag ( f -- ) if 1 . else 0 . then ;
: present? ( a n -- flag ) find-name 0<> ;

: run ( -- )
s" FB_SELECT_MODEL" getenv dup 0= if
  2drop s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
then 8 fb-open
." ARCH=" arch-selected-id type cr
." TOKENIZER_PRE_QWEN=" s" tok-encode-raw-span-qwen35" present? .flag cr
." TOKENIZER_PRE_SMOLLM=" s" tok-encode-raw-span-smollm" present? .flag cr
." ARCH_QWEN35=" s" qwen35-arch-loaded" present? .flag cr
." ARCH_SMOLLM2=" s" smollm2-arch-loaded" present? .flag cr
." MODEL_QWEN35=" s" q35m-step" present? .flag cr
." MODEL_SMOLLM2=" s" model-alloc" present? .flag cr
." CHAT_QWEN35=" s" chat-qwen08b-build" present? .flag cr
." CHAT_SMOLLM2=" s" chat-smollm2-build" present? .flag cr
fb-close
." SELECTIVE_DONE" cr
;
run
bye
