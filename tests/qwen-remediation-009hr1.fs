\ Experiment 009HR.1 — public state-transaction remediation driver.
\
\ Prints machine-readable KEY=value lines. The Python acceptance test owns the
\ pass/fail checks. Uses the public engine interface (forthbrain.fs); the fault
\ injection hooks are installed only after the architecture package is loaded.

require ../forthbrain.fs

: .flag ( f -- ) if 1 . else 0 . then ;
: .hist ( -- ) fb-context-history 0 ?do dup i cells + @ . loop drop cr ;
: model-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

Create rem-ids 4 cells allot
9419 rem-ids !

model-path 32 fb-open
." OPEN_OK=1" cr

Variable fail-head
Variable reject-conv
Variable silu-calls

' op-matvec-f16 defer@ Constant saved-f16
: sometimes-fail { w x y m k -- }
  m q35m-vocab = fail-head @ and if -777 throw then
  w x y m k saved-f16 execute ;
' sometimes-fail is op-matvec-f16

: observe-silu 1 silu-calls +! silu-mul-f32 ;
' observe-silu is op-silu-mul

: policy-hook ( a n -- ) 2drop reject-conv @ if -888 throw then ;
' policy-hook is q35r-conv-hook

fb-sampler-greedy false fb-set-stream

: do-cont 1 fb-continue drop ;
: try-cont ['] do-cont catch ;
: do-rebuild 0 fb-rebuild ;
: try-rebuild ['] do-rebuild catch ;

\ Fault-free reference continuation from the one-token state.
: ref-run ( -- )
  fb-reset
  rem-ids 1 1 fb-generate-tokens drop
  ." REF_BASE_HIST=" .hist
  ." REF_BASE_LEN=" fb-context-used . ." REF_BASE_PENDING=" cgen-pending-tok @ . cr
  1 fb-continue drop
  ." REF_CONT_HIST=" .hist
  ." REF_CONT_NEXT=" 0 fb-last-token-id . ." REF_CONT_LEN=" fb-context-used . cr ;

\ F01: projection failure during continuation must not commit the token twice.
: f01-run ( -- )
  fb-reset
  rem-ids 1 1 fb-generate-tokens drop
  ." F01_BEFORE_LEN=" fb-context-used . ." F01_BEFORE_PENDING=" cgen-pending-tok @ . cr
  true fail-head !
  try-cont ." F01_EXC=" . ." F01_LEN=" fb-context-used .
  ." F01_PENDING=" cgen-pending-tok @ . ." F01_VALID=" fb-cache-valid? .flag cr
  ." F01_HIST_AFTER_FAIL=" .hist
  false fail-head !
  try-cont ." F01_DIRECT_RETRY_EXC=" . ." F01_DIRECT_RETRY_LEN=" fb-context-used .
  ." F01_DIRECT_RETRY_PENDING=" cgen-pending-tok @ . cr
  fb-rebuild
  ." F01_REBUILD_LEN=" fb-context-used . ." F01_REBUILD_VALID=" fb-cache-valid? .flag cr
  ." F01_REBUILD_HIST=" .hist
  1 fb-continue drop
  ." F01_RETRY_HIST=" .hist
  ." F01_RETRY_NEXT=" 0 fb-last-token-id . ." F01_RETRY_LEN=" fb-context-used . cr ;

\ F02: a failed rebuild must retain the committed token history.
: ref3-run ( -- )
  fb-reset
  rem-ids 1 3 fb-generate-tokens drop
  ." REF3_BASE_HIST=" .hist
  fb-rebuild
  ." REF3_REBUILD_HIST=" .hist
  1 fb-continue drop
  ." REF3_CONT_HIST=" .hist
  ." REF3_CONT_NEXT=" 0 fb-last-token-id . cr ;

: f02-run ( -- )
  fb-reset
  rem-ids 1 3 fb-generate-tokens drop
  ." F02_BEFORE_HIST=" .hist
  fb-rebuild
  ." F02_SNAPSHOT_LEN=" fb-context-used . ." F02_SNAPSHOT_VALID=" fb-cache-valid? .flag cr
  true reject-conv !
  try-rebuild ." F02_EXC=" . ." F02_LEN=" fb-context-used .
  ." F02_VALID=" fb-cache-valid? .flag cr
  ." F02_HIST_AFTER_FAIL=" .hist
  false reject-conv !
  fb-rebuild
  ." F02_RETRY_LEN=" fb-context-used . ." F02_RETRY_VALID=" fb-cache-valid? .flag cr
  ." F02_RETRY_HIST=" .hist
  1 fb-continue drop
  ." F02_CONT_HIST=" .hist
  ." F02_CONT_NEXT=" 0 fb-last-token-id . ." F02_CONT_LEN=" fb-context-used . cr ;

\ F05: resetting one subordinate state must invalidate whole-model validity.
: f05-run ( -- )
  fb-reset
  rem-ids 1 3 fb-generate-tokens drop
  ." F05_BEFORE_LEN=" fb-context-used . ." F05_BEFORE_VALID=" fb-cache-valid? .flag cr
  q35r-reset
  ." F05_AFTER_RRESET_LEN=" fb-context-used . ." F05_RECURRENT_LEN=" q35r-length .
  ." F05_AFTER_RRESET_VALID=" fb-cache-valid? .flag cr
  try-cont ." F05_CONT_REJECTED_EXC=" . ." F05_CONT_LEN=" fb-context-used . cr
  fb-rebuild
  ." F05_RESTORED_LEN=" fb-context-used . ." F05_RESTORED_VALID=" fb-cache-valid? .flag cr
  ." F05_RESTORED_HIST=" .hist ;

\ F06: low-level reallocation must not report executable readiness with absent pointers.
: f06-run ( -- )
  16 q35m-alloc
  ." F06_READY=" q35m-ready? .flag
  ." F06_TOK_PRESENT=" q35m-tok-data 0<> .flag
  ." F06_NORM_PRESENT=" q35m-norm-data 0<> .flag cr ;

\ Public accessor bounds.
: try-tokid ['] fb-last-token-id catch ;
: f07-run ( -- )
  ." ACCESSOR_COUNT=" fb-last-token-count .
  ." ACCESSOR_FIRST=" 0 fb-last-token-id .
  fb-last-token-count try-tokid ." ACCESSOR_OOB_EXC=" .
  -1 try-tokid ." ACCESSOR_NEG_EXC=" . cr ;

ref-run
f01-run
ref3-run
f02-run
f05-run
f06-run
f07-run
." SILU_CALLS=" silu-calls @ . cr
fb-close
." CLOSED=" fb-loaded? 0= .flag cr
." REMEDIATION_DONE" cr
bye
