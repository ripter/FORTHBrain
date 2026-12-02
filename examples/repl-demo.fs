\ FORTHBrain Experiment 004 — Runnable Interactive REPL Demonstration
\
\ Prerequisites:
\   Build native Forth-authored ARM64 dylibs once from repository root:
\     sh bench/build-q4_0-q8_0.sh
\     sh bench/build-gemv-q4_0-q8_0.sh
\
\ Run from repository root (no restart between steps):
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/repl-demo.fs

require ../src/interactive-gemv.fs
require ../src/interactive-parallel.fs
require ../src/interactive-wrappers.fs

." === 1. Define a caller compiled BEFORE any replacement or user op exists ===" cr
: run-layer ( W x y M K -- )
  matvec-q4-q8 ;

." === 2. Prepare deterministic Q4_0 matrix (8 x 64) and Q8_0 vector (64) ===" cr
8 constant DEMO-M
64 constant DEMO-K
DEMO-K 5 rshift constant DEMO-NB          \ 2 blocks per row
DEMO-M DEMO-NB * 18 * allocate throw constant demo-W
DEMO-NB 34 *          allocate throw constant demo-x
DEMO-M 4 *            allocate throw constant demo-y

\ Fill W: row r, block b has scale d = 0.5 (0x3800) if b=0 else 1.0 (0x3C00),
\ and packed byte qs[j] = ((r+9) << 4) | (7) -> lo nibble = -1, hi nibble = r+1
: init-demo-data ( -- )
  DEMO-M 0 do
    DEMO-NB 0 do
      demo-W j DEMO-NB * i + 18 * + { blk }
      i 0= if $00 blk c! $38 blk 1+ c! else $00 blk c! $3c blk 1+ c! then
      blk 2 + 16  j 9 + 4 lshift 7 or  fill
    loop
  loop
  \ Fill x: scale d = 1.0 (0x3C00), qs[0..15] = +2, qs[16..31] = +3
  DEMO-NB 0 do
    demo-x i 34 * + { xblk }
    $00 xblk c!  $3c xblk 1+ c!
    xblk 2 +  16 2 fill
    xblk 18 + 16 3 fill
  loop ;

init-demo-data

: .demo-y ( -- )
  ."   y = [ "
  DEMO-M 0 do demo-y i 4 * + sf@ f. loop
  ." ]" cr ;

." === 3. Execute default optimized implementation via pre-compiled run-layer ===" cr
matvec-info
demo-W demo-x demo-y DEMO-M DEMO-K run-layer
.demo-y

." === 4. Switch interactively to portable scalar Forth (no restart, no recompile) ===" cr
' gemv-q4-q8-scalar matvec-use
matvec-info
demo-W demo-x demo-y DEMO-M DEMO-K run-layer
.demo-y

." === 5. Switch to ordinary Forth orchestration & native single-row & parallel ===" cr
' gemv-q4-q8-forth-orch matvec-use
matvec-info
demo-W demo-x demo-y DEMO-M DEMO-K run-layer
.demo-y

4 matvec-parallel-on
' gemv-q4-q8-forth-rowloop matvec-parallel-kernel
matvec-info
demo-W demo-x demo-y DEMO-M DEMO-K run-layer
.demo-y
matvec-parallel-off
matvec-reset

." === 6. Define a NEW user numerical operation at runtime & install it ===" cr
\ Captures underlying optimized GEMV, computes y = W x, then scales y[0] by 2.0
\ and adds a +1.5 bias to every output element y[r] (illustrative user intervention).
0 Value user-base-xt

: user-scaled-biased-gemv ( W x y M K -- )
  { W x y M K }
  W x y M K user-base-xt execute
  M 0> if
    y sf@ 2e f* y sf!
    M 0 do
      y i 4 * + dup sf@ 1.5e f+ sf!
    loop
  then ;

matvec-current to user-base-xt
' user-scaled-biased-gemv matvec-use
matvec-info
\ Note: `run-layer` was compiled in Step 1 BEFORE `user-scaled-biased-gemv` existed!
demo-W demo-x demo-y DEMO-M DEMO-K run-layer
.demo-y

." === 7. Compose instrumentation wrappers (stats + finite-check) around user op ===" cr
enable-check-finite
enable-stats
matvec-info
demo-W demo-x demo-y DEMO-M DEMO-K run-layer
demo-W demo-x demo-y DEMO-M DEMO-K run-layer
."   stats: " .matvec-stats
."   nonfinite_detected=" nonfinite-count @ . cr
.demo-y

." === 8. Demonstrate automatic restoration on failing experimental wrapper ===" cr
: failing-wrapper ( W x y M K -- )
  2drop 2drop drop
  s" simulated experimental failure" exception throw ;

: test-fault-recovery ( -- )
  demo-W demo-x demo-y DEMO-M DEMO-K ['] failing-wrapper ['] with-matvec catch
  ."   caught exception=" . ." ; restored binding -> " matvec-current .xt-name cr ;
test-fault-recovery

." === 9. Disable wrappers and restore original default behavior ===" cr
matvec-reset
matvec-info
demo-W demo-x demo-y DEMO-M DEMO-K run-layer
.demo-y

demo-W free throw  demo-x free throw  demo-y free throw
bye
