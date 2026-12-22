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

\ --- R003.D.3 generic backend state-compatibility & request-stats hooks ------
\ Portable CPU defaults keep src/ hardware-agnostic and Metal-free. Backends
\ with asynchronous queues or experimental numerical policies override these
\ hooks while active and restore defaults via `op-backend-hooks-reset`.

\ Default backend state-quiescence predicate.
\   Data stack:  ( -- flag )
\   FP stack:    ( -- )
: op-backend-state-ok-default ( -- flag ) true ;

\ Default backend execution-identity token (0 = stock CPU execution policy).
\   Data stack:  ( -- u )
\   FP stack:    ( -- )
: op-backend-exec-id-default ( -- u ) 0 ;

\ Default incremental-reuse eligibility predicate.
\   Data stack:  ( -- flag )
\   FP stack:    ( -- )
: op-backend-reuse-ok-default ( -- flag ) true ;

\ Default BF16 Q/K/V command-buffer grouping predicate (R003.F.3B).
\ Returns false for CPU and mixed-type/sync backends so only GPU backends
\ that can enqueue all three BF16 Q/K/V projections together opt in.
\   Data stack:  ( -- flag )
\   FP stack:    ( -- )
: proj-group-bf16-no ( -- flag ) false ;

\ Default GPU-resident FFN chain hook (R003.F.4A).
\ Portable/CPU backends return false so the caller executes the incumbent path.
\   Data stack:  ( tid-up tid-gate tid-down post down B d ff blk pos -- handled? )
\   FP stack:    ( -- )
: op-ffn-chain-none ( tu tg td post down B d ff blk pos -- false )
  2drop 2drop 2drop 2drop 2drop false ;

\ Default GPU-resident layer-connection hooks (R003.F.4B).
\ Portable/CPU backends return false/noop so the incumbent path runs unchanged.
\   op-layer-pre         ( inp xnorm o0 o1 o2 o3 B blk pos full? -- handled? )
\   op-layer-post        ( gated inp out B blk pos full? -- handled? )
\   op-final-norm        ( last-x dst-x B blk pos -- handled? )
\   op-final-logits      ( logits -- handled? )
\   op-graph-flush       ( -- )
\ Default GPU-resident linear-attention & recurrent-state hooks (R003.F.4C).
\   op-layer-linear-core    ( qkv z beta alpha gated B blk pos -- handled? )
\   op-rec-state-reset      ( -- )
\   op-rec-state-sync       ( -- )
\   op-rec-state-invalidate ( -- )
: op-layer-pre-none    ( inp xnorm o0 o1 o2 o3 B blk pos full? -- false )
  2drop 2drop 2drop 2drop 2drop false ;
: op-layer-post-none   ( gated inp out B blk pos full? -- false )
  2drop 2drop 2drop drop false ;
: op-final-norm-none   ( last-x dst-x B blk pos -- false )
  2drop 2drop drop false ;
: op-final-logits-none ( logits -- false )
  drop false ;
: op-layer-linear-core-none ( qkv z beta alpha gated B blk pos -- false )
  2drop 2drop 2drop 2drop false ;
: op-full-attn-block-none ( inp out pos blk -- false )
  2drop 2drop false ;
: op-full-attn-batch-block-none ( inp out pos0 B blk -- false )
  2drop 2drop drop false ;

Defer op-backend-state-ok? ( -- flag )
Defer op-backend-exec-id   ( -- u )
Defer op-backend-reuse-ok? ( -- flag )
Defer op-backend-req-begin ( -- )
Defer op-backend-req-end   ( -- )
Defer op-proj-group-bf16?  ( -- flag )
Defer op-ffn-chain         ( tu tg td post down B d ff blk pos -- handled? )
Defer op-layer-pre         ( inp xnorm o0 o1 o2 o3 B blk pos full? -- handled? )
Defer op-layer-post        ( gated inp out B blk pos full? -- handled? )
Defer op-final-norm        ( last-x dst-x B blk pos -- handled? )
Defer op-final-logits      ( logits -- handled? )
Defer op-graph-flush       ( -- )
Defer op-layer-linear-core    ( qkv z beta alpha gated B blk pos -- handled? )
Defer op-rec-state-reset      ( -- )
Defer op-rec-state-sync       ( -- )
Defer op-rec-state-invalidate ( -- )
\ R003.F.4D full-attention + persistent KV-cache hooks (portable defaults no-op/decline).
Defer op-full-attn-block       ( inp out pos blk -- handled? )
Defer op-full-attn-batch-block ( inp out pos0 B blk -- handled? )
Defer op-kv-state-reset        ( -- )
Defer op-kv-state-invalidate   ( -- )

\ Reset all backend state-compatibility and request-stats hooks to CPU defaults.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: op-backend-hooks-reset ( -- )
  ['] op-backend-state-ok-default is op-backend-state-ok?
  ['] op-backend-exec-id-default  is op-backend-exec-id
  ['] op-backend-reuse-ok-default is op-backend-reuse-ok?
  ['] noop is op-backend-req-begin
  ['] noop is op-backend-req-end
  ['] proj-group-bf16-no is op-proj-group-bf16?
  ['] op-ffn-chain-none is op-ffn-chain
  ['] op-layer-pre-none is op-layer-pre
  ['] op-layer-post-none is op-layer-post
  ['] op-final-norm-none is op-final-norm
  ['] op-final-logits-none is op-final-logits
  ['] noop is op-graph-flush
  ['] op-layer-linear-core-none is op-layer-linear-core
  ['] noop is op-rec-state-reset
  ['] noop is op-rec-state-sync
  ['] noop is op-rec-state-invalidate
  ['] op-full-attn-block-none is op-full-attn-block
  ['] op-full-attn-batch-block-none is op-full-attn-batch-block
  ['] noop is op-kv-state-reset
  ['] noop is op-kv-state-invalidate ;

op-backend-hooks-reset

[THEN]
