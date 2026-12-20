s" arch-prefill-batch-cfg" find-name 0= [IF]
\ FORTHBrain Experiment 009I.4D — Shared prefill batch configuration & observability.
\ Lightweight module with zero architecture or native-backend dependencies so both
\ standalone model modules and `src/architectures.fs` share identical state.

32 constant ARCH-MAX-PREFILL-BATCH

0 constant ARCH-BATCH-FB-NONE          \ batched execution used (effective batch > 1)
1 constant ARCH-BATCH-FB-SEQUENTIAL    \ configured batch size == 1
2 constant ARCH-BATCH-FB-SINGLE-TOKEN  \ prompt / suffix length == 1
3 constant ARCH-BATCH-FB-ZERO-TOKENS   \ 0 new prompt tokens (100% reused)
4 constant ARCH-BATCH-FB-UNSUPPORTED   \ architecture executes sequentially
5 constant ARCH-BATCH-FB-HOOK-ACTIVE   \ activation observation/intervention hook active
6 constant ARCH-BATCH-FB-CUSTOM-OP     \ custom single-token Defer op active
7 constant ARCH-BATCH-FB-OVER-MAX-B    \ requested batch exceeds contract max-b

Variable arch-prefill-batch-cfg  1 arch-prefill-batch-cfg !
Variable arch-last-eff-batch     1 arch-last-eff-batch !
Variable arch-last-batch-fb      ARCH-BATCH-FB-SEQUENTIAL arch-last-batch-fb !

\ 010A.1: rewritten without case/of/endof: Gforth 1.0.2 aborts ("Invalid
\ memory address") when a case default branch contains a compiled string and
\ no of matches; the "unknown" default must be safe for any code.
: arch-batch-fallback$ ( code -- a u )
  dup ARCH-BATCH-FB-NONE         = if drop s" none"            exit then
  dup ARCH-BATCH-FB-SEQUENTIAL   = if drop s" batch-size-1"    exit then
  dup ARCH-BATCH-FB-SINGLE-TOKEN = if drop s" single-token"    exit then
  dup ARCH-BATCH-FB-ZERO-TOKENS  = if drop s" zero-new-tokens" exit then
  dup ARCH-BATCH-FB-UNSUPPORTED  = if drop s" arch-sequential" exit then
  dup ARCH-BATCH-FB-HOOK-ACTIVE  = if drop s" hook-active"     exit then
  dup ARCH-BATCH-FB-CUSTOM-OP    = if drop s" custom-op"       exit then
  dup ARCH-BATCH-FB-OVER-MAX-B   = if drop s" batch-over-max"  exit then
  drop s" unknown" ;

[THEN]
