\ FORTHBrain 009I.4R.3 — model-level worker-side exception containment (SmolLM2).
\
\ A replaceable GEMV kernel that throws inside a real parallel prefill must
\ not terminate a worker thread or hang the dispatcher. The propagated
\ exception must invalidate reusable neural state; restoring the kernel and
\ resubmitting must succeed and reproduce the baseline logits exactly.
\
\ SmolLM2-135M-Instruct-Q4_0 stores Q4_0 weights, which the cached block runs
\ through `matvec-q4-q8` -> `pool-gemv` -> `job-kernel-xt`, so the replaceable
\ slot under test is the job kernel.
\
\ All failure injections and assertions live in compiled words: `[']` is
\ compile-only in Gforth 1.0.2 and locals must not be declared at
\ interpretation level.

require ../forthbrain.fs

fb-use-native
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 16 fb-open
2 model-parallel-all-on

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

\ The pool compatibility token must see the model's published partitioned-min-M
\ bound (192 for SmolLM2: no 2-D tensor below 192 rows), so align4 worker-count
\ changes stay eligible (4*32 = 128 <= 192 for every supported worker count).
: check-published-bound ( -- )
  pool-partition-min-m @ 192 = s" smollm published partitioned min-m=192" check
  pool-partition-compat-nw 0 = s" smollm: align4 token 0 at the live worker count" check ;
check-published-bound

: throwing-kernel ( w x y m k -- ) 2drop 2drop drop -943 throw ;

Create input-ids 760 , 123 , 42 , 0 ,
Create baseline-logits fb-model-vocab 4 * allot

: run-baseline ( -- )
  input-ids 3 1 fb-generate-tokens 1 = s" baseline prefill emitted one token" check
  fb-cache-valid? s" baseline cache is valid" check
  cgen-logits-buf baseline-logits fb-model-vocab 4 * move ;
: run-failing ( -- err )
  job-kernel-xt @ { old-job-kxt }
  ['] throwing-kernel job-kernel-xt !
  input-ids 3 1 ['] fb-generate-tokens catch { perr }
  perr 0<> s" failed parallel prefill propagated instead of hanging" check
  ." FAILED_PREFILL_ERR=" perr . cr
  fb-cache-valid? 0= s" failed neural execution left reusable state invalid" check
  pool-busy @ 0= s" pool released after the failed prefill" check
  old-job-kxt job-kernel-xt ! ;

: run-recovery ( -- )
  input-ids 3 1 ['] fb-generate-tokens catch { rerr }
  rerr 0= s" subsequent valid prefill succeeds" check
  cgen-logits-buf fb-model-vocab 4 *  baseline-logits fb-model-vocab 4 *  compare 0=
    s" recovered prefill logits match the baseline" check
  fb-cache-valid? s" recovered cache is valid again" check
  ." WORKER_EXCEPTION_MODEL_RECOVERED=1" cr ;

run-baseline
run-failing
run-recovery
fb-close
." 009I4R3_SMOLLM_WORKER_EXCEPTION_OK" cr
mark
bye
