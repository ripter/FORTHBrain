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

Variable arch-prefill-batch-cfg  1 arch-prefill-batch-cfg !
Variable arch-last-eff-batch     1 arch-last-eff-batch !
Variable arch-last-batch-fb      ARCH-BATCH-FB-SEQUENTIAL arch-last-batch-fb !

: arch-batch-fallback$ ( code -- a u )
  case
    ARCH-BATCH-FB-NONE         of s" none"            endof
    ARCH-BATCH-FB-SEQUENTIAL   of s" batch-size-1"    endof
    ARCH-BATCH-FB-SINGLE-TOKEN of s" single-token"    endof
    ARCH-BATCH-FB-ZERO-TOKENS  of s" zero-new-tokens" endof
    ARCH-BATCH-FB-UNSUPPORTED  of s" arch-sequential" endof
    ARCH-BATCH-FB-HOOK-ACTIVE  of s" hook-active"     endof
    ARCH-BATCH-FB-CUSTOM-OP    of s" custom-op"       endof
    s" unknown"
  endcase ;

[THEN]
