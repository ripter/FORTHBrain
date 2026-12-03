\ Experiment 009HR.1 — exception identity and stack hygiene on recurrent and
\ full-attention block failures.

require ../src/qwen35-model.fs

: model-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

model-path brain-open
q35m-init 8 q35m-alloc
q35m-vocab 4 * allocate throw value lbuf
Variable exc

: bad-conv ( a n -- ) 2drop -888 throw ;
' bad-conv is q35r-conv-hook
0 q35m-rebuild
: step 760 0 q35m-step ;
: run ['] step catch exc ! ;
run
." RECURRENT_EXC=" exc @ . ." RECURRENT_DEPTH=" depth . ." RECURRENT_VALID=" q35m-valid? . ." RECURRENT_LEN=" q35m-len . cr

' 2drop is q35r-conv-hook
: bad-gate ( a n -- ) 2drop -777 throw ;
' bad-gate is q35-attn-gate-hook
0 q35m-rebuild
run
." ATTENTION_EXC=" exc @ . ." ATTENTION_DEPTH=" depth . ." ATTENTION_VALID=" q35m-valid? . ." ATTENTION_LEN=" q35m-len . cr

lbuf free throw q35m-free brain-close
." EXCEPTION_DONE" cr
bye
