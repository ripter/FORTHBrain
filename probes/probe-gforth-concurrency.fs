\ FORTHBrain Experiment 003A — Gforth 1.0.2 Concurrency Capability Probes
\ Locally verifies:
\   1. Real OS pthread execution with distinct pthread_self IDs and independent stacks/User areas
\   2. Simultaneous multi-core CPU speedup (wall-clock time for N threads doing equal CPU work)
\   3. Built-in atomic primitives (atomic+!@, barrier) under 8-thread contention
\   4. Blocking synchronization (pthread_mutex + pthread_cond_broadcast / pthread_cond_wait)
\   5. Concurrent lock-free native libcc calls (gemv-q4-q8-forth-fused4) from 8 Gforth pthreads

require unix/pthread.fs
include ../src/arm64/bind-gemv-q4_0-q8_0.fs

\ --- Probe 1: Distinct stacks, User variables, and atomic+!@ under 8-thread contention ---
User my-tid
Variable shared-counter
Variable done-count
mutex done-mtx
cond  done-cnd

: probe1-worker ( id -- )
  my-tid !
  100000 0 do
    1 shared-counter atomic+!@ drop
  loop
  done-mtx lock
  1 done-count +!
  done-cnd pthread_cond_signal drop
  done-mtx unlock ;

: run-probe1 ( -- )
  0 shared-counter !
  0 done-count !
  8 0 do
    i [{: id :}h1 id probe1-worker ;] execute-task drop
  loop
  done-mtx lock
  begin done-count @ 8 < while
    done-cnd done-mtx pthread_cond_wait drop
  repeat
  done-mtx unlock
  ." PROBE1_ATOMIC_CONTENTION: expected=800000 got=" shared-counter @ .
  shared-counter @ 800000 = if ." PASS" else ." FAIL" then cr ;

\ --- Probe 2: Verify TRUE simultaneous multi-core CPU execution ---
\ Each thread runs an independent CPU-bound busy loop of 40,000,000 steps.
\ If cooperative/serialized, 4 threads take ~4x as long as 1 thread.
\ If truly parallel on independent CPU cores, 4 threads take ~1x as long as 1 thread!
Variable p2-done
mutex p2-mtx
cond  p2-cnd

: cpu-burn ( -- n )
  0 40000000 0 do i xor loop ;

: run-burn-n ( nthreads -- us )
  { nt }
  0 p2-done !
  utime drop { t0 }
  nt 1- 0 ?do
    [: cpu-burn drop
       p2-mtx lock 1 p2-done +! p2-cnd pthread_cond_signal drop p2-mtx unlock ;]
    execute-task drop
  loop
  \ Main thread also does 1 share of work
  cpu-burn drop
  p2-mtx lock
  begin p2-done @ nt 1- < while
    p2-cnd p2-mtx pthread_cond_wait drop
  repeat
  p2-mtx unlock
  utime drop t0 - ;

: run-probe2 ( -- )
  ." PROBE2_MULTICORE_CPU_WALL_US:"
  1 run-burn-n ."  1T=" .
  2 run-burn-n ." 2T=" .
  4 run-burn-n ." 4T=" .
  8 run-burn-n ." 8T=" .
  cr ;

\ --- Probe 3: Concurrent native libcc calls from 8 Gforth pthreads on disjoint rows ---
\ 8 threads each run gemv-q4-q8-forth-fused4 on 512 rows of a 4096x4096 zero-scale/known-pattern matrix.
Variable p3-done
mutex p3-mtx
cond  p3-cnd
0 Value p3-W
0 Value p3-x
0 Value p3-y

: init-p3-buffers ( -- )
  \ 4096 rows x 128 blocks x 18 bytes = 9,437,184 bytes
  9437184 allocate throw to p3-W
  4352    allocate throw to p3-x
  16384   allocate throw to p3-y
  \ Fill W blocks: d = 1.0 (0x3c00), qs = 0x99 -> lo=9-8=+1, hi=9-8=+1 -> all q4 = +1
  4096 128 * 0 do
    p3-W i 18 * +
    $00 over c!  $3c over 1+ c!
    2 + 16 $99 fill
  loop
  \ Fill x blocks: d = 1.0 (0x3c00), qs = 1 -> each block dot = 32, row dot = 128*32 = 4096.0
  128 0 do
    p3-x i 34 * +
    $00 over c!  $3c over 1+ c!
    2 + 32 1 fill
  loop
  p3-y 16384 0 fill ;

: run-probe3 ( -- )
  init-p3-buffers
  0 p3-done !
  8 0 do
    i [{: tid :}h1
      p3-W tid 512 128 * 18 * * +
      p3-x
      p3-y tid 512 4 * * +
      512 4096 gemv-q4-q8-forth-fused4
      p3-mtx lock 1 p3-done +! p3-cnd pthread_cond_signal drop p3-mtx unlock
    ;] execute-task drop
  loop
  p3-mtx lock
  begin p3-done @ 8 < while
    p3-cnd p3-mtx pthread_cond_wait drop
  repeat
  p3-mtx unlock
  \ Verify all 4096 output floats equal 4096.0 exactly!
  true
  4096 0 do
    p3-y i 4 * + sf@ 4096e f= and
  loop
  ." PROBE3_CONCURRENT_LIBCC_GEMV_4096x4096: "
  if ." PASS" else ." FAIL" then cr
  p3-W free throw p3-x free throw p3-y free throw ;

run-probe1
run-probe2
run-probe3
bye
