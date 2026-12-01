s" matvec-q4-q8" find-name 0= [IF]
\ FORTHBrain Experiment 004 — Minimal Replaceable Matrix-Vector Operation
\
\ Provides a stable, late-bound public Forth operation `matvec-q4-q8` using
\ Standard Forth deferred-word facilities (DEFER / IS / ACTION-OF / DEFER@ / DEFER!)
\ with safe replacement, restoration, inspection, exception recovery, and
\ quiescent-boundary checks for parallel execution.
\
\ Public contract:
\   matvec-q4-q8 ( W x y M K -- )
\     W : contiguous M x (K/32) block_q4_0 weight matrix (read-only)
\     x : contiguous (K/32) block_q8_0 shared activation vector (read-only)
\     y : contiguous M-element IEEE binary32 output vector (written, non-aliasing)
\     M : row count (M >= 0, arbitrary)
\     K : logical elements per row (K >= 0, K % 32 == 0)
\
\ Built-in compatible implementations (all share exact stack effect):
\   gemv-q4-q8-scalar        (portable scalar Forth, FP64 accum -> FP32 store)
\   gemv-q4-q8-opt           (optimized ordinary Forth, FP64 accum -> FP32 store)
\   gemv-q4-q8-forth-orch    (ordinary Forth loop calling Exp 002 native dot)
\   gemv-q4-q8-forth-rowloop (Forth-authored ARM64 single-row native loop)
\   gemv-q4-q8-forth-fused2  (Forth-authored ARM64 2-row fused native kernel)
\   gemv-q4-q8-forth-fused4  (Forth-authored ARM64 4-row fused native kernel — default)
\   pool-gemv                (Exp 003A pure-Forth persistent worker pool)

[defined] dot-q4-q8 [IF] [ELSE] require q4_0-q8_0.fs [THEN]
require pool-state.fs

\ Portable default row loop over the existing portable Q4_0 x Q8_0 dot word.
: gemv-q4-q8-scalar ( W x y M K -- )
  dup 5 rshift 18 * { W x y M K row-bytes }
  M 0 ?do W x K dot-q4-q8 y sf! W row-bytes + to W y 4 + to y loop ;

\ Primary replaceable public operation (late-bound via Standard Forth DEFER)
Defer matvec-q4-q8 ( W x y M K -- )
' gemv-q4-q8-scalar is matvec-q4-q8

\ Small fixed-depth restoration stack (16 levels) for interactive undo/restore
16 constant MV-STACK-MAX
Create mv-stack MV-STACK-MAX cells allot
Variable mv-sp  0 mv-sp !

\ Enforce quiescent execution boundary. The portable core has no pool; the
\ optional parallel module installs the real check without changing callers.
Defer ?matvec-quiescent ( -- )
: no-quiescent-check ( -- ) ;
' no-quiescent-check is ?matvec-quiescent

\ Inspect currently selected execution token
: matvec-current ( -- xt )
  action-of matvec-q4-q8 ;

\ Print human-readable name for any execution token (handles :noname cleanly)
: .xt-name ( xt -- )
  dup >name ?dup if
    nip name>string type
  else
    ." <unnamed:" hex. ." >"
  then ;

\ Select a new implementation for matvec-q4-q8, saving the previous XT for restore.
: matvec-use ( xt -- )
  ?matvec-quiescent
  dup 0= if drop s" invalid null execution token" exception throw then
  mv-sp @ MV-STACK-MAX >= if drop s" matvec restore stack full" exception throw then
  matvec-current mv-stack mv-sp @ cells + !
  1 mv-sp +!
  is matvec-q4-q8 ;

\ Restore the immediately preceding implementation (or default fused4 if stack empty).
: matvec-restore ( -- )
  ?matvec-quiescent
  mv-sp @ 0> if
    -1 mv-sp +!
    mv-stack mv-sp @ cells + @ is matvec-q4-q8
  else
    ['] gemv-q4-q8-scalar is matvec-q4-q8
  then ;

\ Reset matvec-q4-q8 to default fused4 implementation and clear restoration stack.
: matvec-reset ( -- )
  ?matvec-quiescent
  0 mv-sp !
  ['] gemv-q4-q8-scalar is matvec-q4-q8 ;

\ Safe scoped override: executes matvec-q4-q8 with temporary implementation `xt`,
\ guaranteeing restoration of the previous binding even if `xt` throws an exception!
: with-matvec ( W x y M K xt -- )
  matvec-use
  ['] matvec-q4-q8 catch
  matvec-restore
  throw ;

\ Parallel helpers are provided by the optional interactive-parallel.fs module.

[THEN]
