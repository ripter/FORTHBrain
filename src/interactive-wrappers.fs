\ FORTHBrain Experiment 004 — Small Illustrative Instrumentation Wrappers
\
\ Demonstrates safe, composable Forth wrappers around `matvec-q4-q8` without
\ introducing a generalized telemetry or plugin framework.
\
\ Recursion-hazard avoidance:
\   Each wrapper captures the underlying execution token into its own Value
\   BEFORE being installed via `matvec-use`. Invoking `next-xt execute` (never
\   `matvec-q4-q8` directly) prevents infinite recursion and allows arbitrary
\   wrapper stacking (e.g. wrap-stats -> wrap-check-finite -> gemv-q4-q8-forth-fused4).

require interactive-gemv.fs

\ --- 1. Minimal invocation counter wrapper ---
Variable count-calls  0 count-calls !
0 Value count-next

: wrap-count ( W x y M K -- )
  1 count-calls +!
  count-next execute ;

: enable-count ( -- )
  ?matvec-quiescent
  0 count-calls !
  matvec-current to count-next
  ['] wrap-count matvec-use ;

\ --- 2. Execution statistics wrapper (count + total/min/max microseconds) ---
Variable stat-calls    0 stat-calls !
Variable stat-total-us 0 stat-total-us !
Variable stat-min-us   0 stat-min-us !
Variable stat-max-us   0 stat-max-us !
0 Value stat-next

: stat-reset ( -- )
  0 stat-calls !  0 stat-total-us !
  $7fffffffffffffff stat-min-us !  0 stat-max-us ! ;

: wrap-stats ( W x y M K -- )
  utime drop >r
  stat-next execute
  utime drop r> - { dt }
  1 stat-calls +!
  dt stat-total-us +!
  dt stat-min-us @ min stat-min-us !
  dt stat-max-us @ max stat-max-us ! ;

: enable-stats ( -- )
  ?matvec-quiescent
  stat-reset
  matvec-current to stat-next
  ['] wrap-stats matvec-use ;

: .matvec-stats ( -- )
  ." calls=" stat-calls @ .
  ." total_us=" stat-total-us @ .
  stat-calls @ 0> if
    ." min_us=" stat-min-us @ .
    ." max_us=" stat-max-us @ .
  then cr ;

\ --- 3. Non-finite output detector wrapper (checks y[0..M-1] for NaN / +-Inf) ---
Variable nonfinite-count  0 nonfinite-count !
Variable nonfinite-throw  0 nonfinite-throw !
0 Value finite-next

\ Portable IEEE non-finite test on FP stack: NaN fails f=, +-Inf fails fabs < 1e308
: fnonfinite? ( F: r -- ) ( -- flag )
  fdup fdup f<> if fdrop true exit then
  fabs 1e308 f> ;

: wrap-check-finite ( W x y M K -- )
  { W x y M K }
  W x y M K finite-next execute
  M 0 ?do
    y i 4 * + sf@ fnonfinite? if
      1 nonfinite-count +!
      nonfinite-throw @ if
        s" non-finite output detected in matvec-q4-q8" exception throw
      then
    then
  loop ;

: enable-check-finite ( -- )
  ?matvec-quiescent
  0 nonfinite-count !
  matvec-current to finite-next
  ['] wrap-check-finite matvec-use ;

\ --- 4. Input/output snapshot inspection wrapper (read-only) ---
FVariable insp-y0      0e insp-y0 f!
FVariable insp-ylast   0e insp-ylast f!
FVariable insp-dw0     0e insp-dw0 f!
FVariable insp-dx0     0e insp-dx0 f!
0 Value insp-next

: wrap-inspect ( W x y M K -- )
  { W x y M K }
  K 0> M 0> and if
    W u16@ f16>f insp-dw0 f!
    x u16@ f16>f insp-dx0 f!
  then
  W x y M K insp-next execute
  M 0> if
    y sf@ insp-y0 f!
    y M 1- 4 * + sf@ insp-ylast f!
  then ;

: enable-inspect ( -- )
  ?matvec-quiescent
  matvec-current to insp-next
  ['] wrap-inspect matvec-use ;
