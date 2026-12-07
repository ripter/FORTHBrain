\ FORTHBrain Experiment 003A — Pure-Forth Parallel CPU GEMV Execution
\
\ Controls parallel CPU execution of Forth-authored quantized GEMV kernels using
\ Gforth 1.0.2's built-in POSIX threads (unix/pthread.fs) and built-in hardware
\ atomics (atomic+!@, atomic!@, atomic?!@, barrier). Zero custom C worker-pool code.
\
\ Execution model:
\   - Static contiguous row partitioning across T workers (worker 0 = main thread,
\     workers 1..T-1 = persistent Gforth pthreads).
\   - Shared read-only W (Q4_0) and x (Q8_0); disjoint output slices of y (FP32).
\   - Supports arbitrary M >= 0 (including M = 0 and M < T with empty assignments).
\   - Supports blocking synchronization (spin-limit = 0) and bounded hybrid
\     spin-then-block synchronization (spin-limit > 0, falls back to pthread_cond_wait
\     when idle; never spins indefinitely).
\   - Enforces single-outstanding-operation-per-pool via atomic CAS on pool-busy.
\   - Race-free shutdown: each worker marks itself joinable (pthread-joinwait) and
\     records its pthread_t into w-pthreads before accepting work, avoiding Gforth's
\     use-after-free when calling `join` on an already-exited task struct.

require unix/pthread.fs
require gemv-q4_0-q8_0.fs
require arm64/bind-gemv-q4_0-q8_0.fs

32 constant MAX-WORKERS

\ Persistent pool state (owned by main thread; workers read immutable job fields after barrier)
Create w-pthreads MAX-WORKERS cells allot
Variable pool-active     0 pool-active !
Variable pool-busy       0 pool-busy !
Variable pool-nw         1 pool-nw !
Variable pool-stop       0 pool-stop !
Variable pool-ready      0 pool-ready !
Variable pool-epoch      0 pool-epoch !
Variable pool-done       0 pool-done !
Variable pool-worker-error 0 pool-worker-error !
Variable pool-sleeping   0 pool-sleeping !
Variable pool-main-sleep 0 pool-main-sleep !
Variable pool-spin-limit 0 pool-spin-limit !   \ 0 = pure blocking; >0 = bounded spin before cond_wait

\ Shared job descriptor for current GEMV dispatch (read-only by workers after barrier)
Variable job-W
Variable job-x
Variable job-y
Variable job-M
Variable job-K
Variable job-row-bytes
require pool-state.fs
' gemv-q4-q8-forth-fused4 job-kernel-xt !
Variable job-empty-mode   0 job-empty-mode !   \ 1 = empty-task sync probe, 0 = GEMV
Variable job-align4       1 job-align4 !       \ 1 = align internal splits to multiples of 4 rows

mutex pool-mtx
cond  pool-go
cond  pool-fin

\ ---------------------------------------------------------------------------
\ Row partitioning (Forth-controlled, pluggable via Defer)
\ Given ( tid nw M -- r0 count ), returns contiguous row range [r0, r0+count)
\ with guaranteed disjoint complete coverage of [0, M) and count = 0 when M < nw.
\ ---------------------------------------------------------------------------

\ Uniform balanced partition: first (M mod nw) workers get ceil(M/nw), rest get floor(M/nw).
: partition-uniform ( tid nw M -- r0 count )
  { tid nw M }
  M nw /mod { rem base }
  tid rem < if
    tid base 1+ *  base 1+
  else
    rem base 1+ *  tid rem - base * +  base
  then ;

\ 4-row-aligned static partition: keeps internal worker boundaries at multiples of 4 rows
\ so fused-4-row kernels avoid unnecessary scalar/1-row tails on interior chunks.
\ Falls back to partition-uniform when M < 4*nw.
: partition-align4 ( tid nw M -- r0 count )
  { tid nw M }
  M nw 4 * < if
    tid nw M partition-uniform exit
  then
  M 4 / { q }
  q nw /mod { rem base }
  tid rem < if
    tid base 1+ * 4 *  base 1+ 4 *
  else
    rem base 1+ *  tid rem - base * + 4 *
    base 4 *
  then
  \ Last worker absorbs any (M mod 4) tail rows
  tid nw 1- = if
    M 3 and +
  then ;

Defer pool-partitioner
' partition-align4 is pool-partitioner

\ Restricted dispatches can publish a checked plan under the pool lock.
\ Ordinary jobs continue to use the configured partitioner directly.
Create pool-row-plan MAX-WORKERS 2 * cells allot
Variable pool-row-plan-active 0 pool-row-plan-active !
: pool-row-plan-entry ( tid -- addr ) 2 * cells pool-row-plan + ;
: pool-row-range ( tid M -- r0 count )
  pool-row-plan-active @ if
    drop pool-row-plan-entry dup @ swap cell+ @
  else
    pool-nw @ swap pool-partitioner
  then ;

\ ---------------------------------------------------------------------------
\ Kernel selection policy (Forth-controlled; explicit or shape-based rule)
\ ---------------------------------------------------------------------------

\ Pre-resolve all libcc native bindings on the main thread (M=0 safe no-op)
\ before any worker thread is created. Gforth's libcc patches c-function words
\ lazily on first call, which is not thread-safe under concurrent first invocation.
: prewarm-gemv-xt ( xt -- )
  >r 0 0 0 0 32 r> execute ;

' gemv-q4-q8-forth-rowloop prewarm-gemv-xt
' gemv-q4-q8-forth-fused2  prewarm-gemv-xt
' gemv-q4-q8-forth-fused4  prewarm-gemv-xt

: pool-set-kernel ( xt -- )
  dup prewarm-gemv-xt
  dup job-kernel-xt !
  ['] gemv-q4-q8-forth-fused4 = if 1 else 0 then job-align4 ! ;

: pool-set-spin ( n -- )
  0 max pool-spin-limit ! ;

: pool-set-partitioner ( xt -- )
  pool-busy @ abort" cannot change partitioner while parallel execution is active"
  is pool-partitioner ;

\ Simple experimental kernel-selection rule based on Experiment 003 measurements:
\ use fused2 for wide rows (K >= 8192, where row_stride >= 4608 B caused 4-stream
\ contention beyond L2), and fused4 otherwise. User may override via pool-set-kernel.
: pool-select-kernel-auto ( M K nw -- xt )
  drop nip
  8192 >= if
    ['] gemv-q4-q8-forth-fused2
  else
    ['] gemv-q4-q8-forth-fused4
  then ;

: pool-info ( -- )
  ." pool-active=" pool-active @ .
  ." nw=" pool-nw @ .
  ." spin=" pool-spin-limit @ .
  ." busy=" pool-busy @ .
  ." kernel=" job-kernel-xt @ >name name>string type cr ;

\ Execute assigned slice for worker `tid` (used by both worker threads and main thread).
: gemv-run-slice ( tid -- )
  job-M @ pool-row-range { r0 cnt }
  cnt 0 <= if exit then
  job-W @ r0 job-row-bytes @ * +
  job-x @
  job-y @ r0 4 * +
  cnt
  job-K @
  job-kernel-xt @ execute ;

Defer pool-slice-fn ( tid -- )
' gemv-run-slice is pool-slice-fn

: run-slice ( tid -- )
  job-empty-mode @ if drop exit then
  pool-slice-fn ;

\ ---------------------------------------------------------------------------
\ Persistent worker thread body (100% pure Forth)
\ ---------------------------------------------------------------------------

: worker-body ( tid -- )
  { tid }
  \ Mark joinable and publish pthread_t before signaling ready (race-free join)
  1 pthread-joinwait !
  pthread-id @ w-pthreads tid cells + !
  1 pool-ready atomic+!@ drop
  pool-mtx lock pool-fin pthread_cond_signal drop pool-mtx unlock

  0 { my-epoch }
  begin
    \ Bounded spin phase (0 iterations when pure blocking)
    pool-spin-limit @ { spins }
    begin
      pool-epoch @ my-epoch <> pool-stop @ or
      spins 0 <= or 0=
    while
      spins 1- to spins
    repeat

    \ Blocking fallback (Dekker protocol with pool-sleeping -> zero lost wakeups)
    pool-epoch @ my-epoch = pool-stop @ 0= and if
      pool-mtx lock
      1 pool-sleeping atomic+!@ drop
      begin pool-epoch @ my-epoch = pool-stop @ 0= and while
        pool-go pool-mtx pthread_cond_wait drop
      repeat
      -1 pool-sleeping atomic+!@ drop
      pool-mtx unlock
    then

    pool-stop @ if exit then
    barrier
    pool-epoch @ to my-epoch

    \ Worker-side exception containment (009I.4R.3): a throwing slice/kernel
    \ must not terminate this worker thread, or the dispatcher would wait for
    \ its completion forever. Record the error (last thrower wins; the
    \ dispatcher reads the cell after the completion barrier) and continue the
    \ normal completion handshake below. Job completion accounting is
    \ therefore correct even when a job's slice failed.
    tid ['] run-slice catch ?dup if
      pool-worker-error atomic!@ drop
    then

    \ Signal completion (Dekker protocol with pool-main-sleep)
    barrier
    1 pool-done atomic+!@ 1+
    pool-nw @ 1- = if
      barrier
      pool-main-sleep @ if
        pool-mtx lock
        pool-fin pthread_cond_signal drop
        pool-mtx unlock
      then
    then
  again ;

\ ---------------------------------------------------------------------------
\ Persistent pool lifecycle (Candidate C)
\ ---------------------------------------------------------------------------

: pool-init ( nw -- )
  pool-active @ if s" pool already active" exception throw then
  dup 1 < over MAX-WORKERS > or if s" invalid worker count" exception throw then
  dup pool-nw !
  0 pool-stop !  0 pool-ready !  0 pool-epoch !  0 pool-done !
  0 pool-worker-error !  0 pool-sleeping !  0 pool-main-sleep !  0 pool-busy !
  1 pool-active !
  dup 1 > if
    1 ?do
      i [{: tid :}h1 tid worker-body ;] execute-task drop
    loop
    pool-mtx lock
    begin pool-ready @ pool-nw @ 1- < while
      pool-fin pool-mtx pthread_cond_wait drop
    repeat
    pool-mtx unlock
  else
    drop
  then ;

: pool-destroy ( -- )
  pool-active @ 0= if exit then
  pool-nw @ 1 > if
    pool-mtx lock
    1 pool-stop !
    pool-go pthread_cond_broadcast drop
    pool-mtx unlock
    pool-nw @ 1 ?do
      w-pthreads i cells + 0 pthread_join drop
    loop
  then
  0 pool-active !
  1 pool-nw ! ;

\ Internal dispatch + synchronization (assumes pool-busy already acquired and job-* populated)
: pool-dispatch-and-wait ( -- )
  pool-nw @ 1 <= if
    0 run-slice
    exit
  then
  0 pool-done !
  0 pool-worker-error !
  0 pool-main-sleep !
  barrier
  \ Wake workers: pure blocking takes mutex; hybrid uses atomic epoch + Dekker check
  pool-spin-limit @ 0= if
    pool-mtx lock
    1 pool-epoch +!
    pool-go pthread_cond_broadcast drop
    pool-mtx unlock
  else
    1 pool-epoch atomic+!@ drop
    barrier
    pool-sleeping @ 0> if
      pool-mtx lock
      pool-go pthread_cond_broadcast drop
      pool-mtx unlock
    then
  then

  \ Main thread computes slice 0 concurrently with workers 1..nw-1. Hold any
  \ caller-slice exception until every worker has finished, so scratch cannot
  \ be released while workers still reference it.
  0 ['] run-slice catch >r

  \ Wait for workers 1..nw-1 to finish (bounded spin then Dekker-safe cond_wait)
  pool-spin-limit @ { spins }
  begin
    pool-done @ pool-nw @ 1- < spins 0> and
  while
    spins 1- to spins
  repeat
  pool-done @ pool-nw @ 1- < if
    pool-mtx lock
    1 pool-main-sleep atomic!@ drop
    barrier
    begin pool-done @ pool-nw @ 1- < while
      pool-fin pool-mtx pthread_cond_wait drop
    repeat
    0 pool-main-sleep atomic!@ drop
    pool-mtx unlock
  then
  barrier
  r> { caller-err }
  \ Consume any worker-recorded exception now that every worker has completed
  \ its handshake. A caller-slice error keeps precedence: it is the controller's
  \ own error and was already held until the workers finished.
  pool-worker-error @ { worker-err }
  0 pool-worker-error !
  caller-err ?dup if throw then
  worker-err ?dup if throw then ;

\ Acquire non-reentrant pool lock via atomic CAS (throws on concurrent reentrant call)
: pool-acquire ( -- )
  pool-active @ 0= if s" pool not initialized" exception throw then
  1 0 pool-busy atomic?!@ 0<> if s" concurrent reentrant pool call unsupported" exception throw then ;

: pool-release ( -- )
  0 pool-row-plan-active !
  0 pool-busy atomic!@ drop ;

\ Public steady-state GEMV submission on persistent Forth worker pool.
\ Stack effect: ( W x y M K -- )
: pool-gemv ( W x y M K -- )
  pool-acquire
  { W x y M K }
  M 0= if pool-release exit then
  W job-W !
  x job-x !
  y job-y !
  M job-M !
  K job-K !
  K 5 rshift 18 * job-row-bytes !
  0 job-empty-mode !
  ['] pool-dispatch-and-wait catch ?dup if >r pool-release r> throw then
  pool-release ;

\ Format-parameterized GEMV submission reusing the exact same persistent worker pool.
\ Stack effect: ( W x y M K blk-bytes kernel-xt -- )
: pool-gemv-ex ( W x y M K blk-bytes kernel-xt -- )
  pool-acquire
  { W x y M K bsz kxt }
  M 0= if pool-release exit then
  job-kernel-xt @ { saved-xt }
  W job-W !
  x job-x !
  y job-y !
  M job-M !
  K job-K !
  K 5 rshift bsz * job-row-bytes !
  kxt job-kernel-xt !
  0 job-empty-mode !
  ['] pool-dispatch-and-wait catch ?dup if
    >r saved-xt job-kernel-xt ! pool-release r> throw
  then
  saved-xt job-kernel-xt !
  pool-release ;

\ Row-byte-parameterized GEMV submission for arbitrary element-byte formats (e.g., FP16/BF16).
\ Stack effect: ( W x y M K row-bytes kernel-xt -- )
: (pool-gemv-rows-acquired) ( W x y M K row-bytes kernel-xt -- )
  { W x y M K rb kxt }
  M 0= if exit then
  job-kernel-xt @ { saved-xt }
  W job-W !
  x job-x !
  y job-y !
  M job-M !
  K job-K !
  rb job-row-bytes !
  kxt job-kernel-xt !
  0 job-empty-mode !
  ['] pool-dispatch-and-wait catch ?dup if
    >r saved-xt job-kernel-xt ! r> throw
  then
  saved-xt job-kernel-xt ! ;

: pool-gemv-rowbytes ( W x y M K row-bytes kernel-xt -- )
  pool-acquire
  ['] (pool-gemv-rows-acquired) catch ?dup if
    >r pool-release r> throw
  then
  pool-release ;

\ Public empty-task dispatch for measuring pure synchronization overhead.
: pool-dispatch-empty ( -- )
  pool-acquire
  1 job-empty-mode !
  ['] pool-dispatch-and-wait catch ?dup if >r pool-release r> throw then
  pool-release ;

\ Generic slice-function dispatch reusing the persistent worker pool.
\ Stack effect of slice-xt: ( tid -- )
: (pool-run-slices-acquired) ( slice-xt -- )
  { sxt }
  action-of pool-slice-fn { saved-sxt }
  sxt is pool-slice-fn
  0 job-empty-mode !
  ['] pool-dispatch-and-wait catch ?dup if
    >r saved-sxt is pool-slice-fn r> throw
  then
  saved-sxt is pool-slice-fn ;
: pool-run-slices ( slice-xt -- )
  pool-acquire
  ['] (pool-run-slices-acquired) catch ?dup if
    >r pool-release r> throw
  then
  pool-release ;

\ ---------------------------------------------------------------------------
\ Candidate B: Temporary worker execution (creates & joins workers per GEMV)
\ Quantifies OS pthread creation + teardown overhead vs persistent pool.
\ ---------------------------------------------------------------------------

Create tw-pthreads MAX-WORKERS cells allot
Variable tw-ready
mutex tw-mtx
cond  tw-cnd

: gemv-q4-q8-temp-workers ( W x y M K nw kernel-xt -- )
  { W x y M K nw kxt }
  M 0= if exit then
  nw 1 <= if
    W x y M K kxt execute exit
  then
  K 5 rshift 18 * { row-bytes }
  0 tw-ready !
  nw 1 ?do
    i nw M pool-partitioner { r0 cnt }
    i r0 cnt W x y K row-bytes kxt [{: tid r0 cnt W x y K rb kxt :}h1
      1 pthread-joinwait !
      pthread-id @ tw-pthreads tid cells + !
      1 tw-ready atomic+!@ drop
      tw-mtx lock tw-cnd pthread_cond_signal drop tw-mtx unlock
      cnt 0> if
        W r0 rb * +  x  y r0 4 * +  cnt  K  kxt execute
      then
    ;] execute-task drop
  loop
  \ Main thread runs slice 0 concurrently
  0 nw M pool-partitioner { r0 cnt }
  cnt 0> if
    W r0 row-bytes * +  x  y r0 4 * +  cnt  K  kxt execute
  then
  \ Wait for all temporary workers to publish pthread_t, then join every worker
  tw-mtx lock
  begin tw-ready @ nw 1- < while
    tw-cnd tw-mtx pthread_cond_wait drop
  repeat
  tw-mtx unlock
  nw 1 ?do
    tw-pthreads i cells + 0 pthread_join drop
  loop ;
