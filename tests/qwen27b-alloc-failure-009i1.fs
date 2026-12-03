\ Experiment 009I.1 — injected partial-allocation failure and clean retry.
\
\ Overrides `allocate` before loading the model so the Nth allocation in a
\ target-shaped q35m-alloc fails once. Each attempt must leave no ready state,
\ no live pointers and an empty data stack; the immediate retry must succeed.

Variable fail-after  0 fail-after !
Variable injected    0 injected !

: allocate ( u -- addr ior )
  fail-after @ 0> if
    fail-after @ 1- fail-after !
    fail-after @ 0= if
      1 injected +!
      drop 0 -778 exit
    then
  then
  allocate ;

require ../src/qwen35-model.fs

: target-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;

: attempt ( n -- )
  { n | code }
  n fail-after !
  8 ['] q35m-alloc catch dup if swap drop then to code
  ." FAIL_AT_" n 0 .r ." _EXC=" code . space
  ." FAIL_AT_" n 0 .r ." _READY=" q35m-ready @ . space
  ." FAIL_AT_" n 0 .r ." _VALID=" q35m-valid @ . space
  ." FAIL_AT_" n 0 .r ." _X=" q35m-x . space
  ." FAIL_AT_" n 0 .r ." _Y=" q35m-y . space
  ." FAIL_AT_" n 0 .r ." _KV=" q35-k-base . space
  ." FAIL_AT_" n 0 .r ." _REC=" q35r-rec-base . space
  ." FAIL_AT_" n 0 .r ." _DEPTH=" depth . space
  cr
  q35m-ready @ if q35m-free then
  8 q35m-alloc
  ." RETRY_AFTER_" n 0 .r ." _READY=" q35m-ready @ . space
  ." RETRY_AFTER_" n 0 .r ." _VALID=" q35m-valid? . space
  ." RETRY_AFTER_" n 0 .r ." _LEN=" q35m-len . space
  cr
  q35m-free ;

target-path brain-open
q35m-validate-target-27b
q35m-init
1 attempt
2 attempt
3 attempt
4 attempt
5 attempt
8 attempt
12 attempt
20 attempt
30 attempt
40 attempt
." INJECTED=" injected @ . cr
." FAILURE_DONE=1" cr
brain-close bye
