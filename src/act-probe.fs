\ FORTHBrain Experiment 008 — Minimal SwiGLU Activation Observation & Intervention
\
\ Reuses existing Standard Forth DEFER boundaries (`op-transformer-block-cached`
\ and `op-silu-mul`) with ZERO modifications to model weights or numerical kernels.
\
\ Target site: SwiGLU feed-forward intermediate activation (`tb-ffn-mid`, 1536 FP32
\ elements per block, 30 * 1536 = 46,080 locations in SmolLM2-135M) right before
\ `ffn_down` projection.
\
\ Features:
\   - Disabled by default (`act-active = 0`): zero overhead on normal inference.
\   - Observation (`act-obs-*`): captures all 30 x 1536 FP32 activations at a chosen
\     token position (`act-obs-pos`) while preserving model logits bit-identically.
\   - Intervention (`act-int-*`): up to 8 simultaneous single-element interventions
\     (ACT-OP-MUL, ACT-OP-ADD, ACT-OP-SET) with explicit token-position policies
\     (ACT-POS-ALL, ACT-POS-EXACT, ACT-POS-FROM).
\   - Conservative cache policy: any mutation to intervention parameters explicitly
\     invalidates the KV cache (`kv-invalidate`) so mutable state never reuses stale K/V.

[defined] kv-alloc [IF] [ELSE] require kv-cache.fs [THEN]
[defined] act-restore [IF] [ELSE] require act-contract.fs [THEN]

\ Intervention operation codes
0 constant ACT-OP-MUL
1 constant ACT-OP-ADD
2 constant ACT-OP-SET

\ Token-position policy codes
0 constant ACT-POS-ALL     \ apply at every token position
1 constant ACT-POS-EXACT   \ apply only when cur_pos == target_pos
2 constant ACT-POS-FROM    \ apply when cur_pos >= target_pos

8 constant ACT-MAX-INTS

Variable act-installed   0 act-installed !
Variable act-cur-blk    -1 act-cur-blk !
Variable act-cur-pos    -1 act-cur-pos !

\ Observation state (disabled by default)
Variable act-obs-on      0 act-obs-on !
Variable act-obs-pos     0 act-obs-pos !
0 Value  act-obs-buf     \ [n_layer * d_ff] FP32 (30 * 1536 * 4 = 184,320 B)
Variable act-obs-bytes   0 act-obs-bytes !

\ Intervention table (up to ACT-MAX-INTS active specs)
Variable act-int-on      0 act-int-on !
Variable act-int-cnt     0 act-int-cnt !
Create   act-int-blk     ACT-MAX-INTS cells allot
Create   act-int-elem    ACT-MAX-INTS cells allot
Create   act-int-op      ACT-MAX-INTS cells allot
Create   act-int-pol     ACT-MAX-INTS cells allot
Create   act-int-pos     ACT-MAX-INTS cells allot
Create   act-int-val     ACT-MAX-INTS floats allot   \ IEEE binary64 values

\ Saved original XTs when hooks are installed
0 Value act-orig-cblk
0 Value act-orig-silu

: act-invalidate-cache ( -- )
  kv-ready @ if kv-invalidate then ;

: act-finite? ( F: r -- ) ( -- flag )
  fdup fdup f= if fabs 1e300 f< else fdrop false then ;

\ Allocate / free reusable observation buffer for [n_layer, d_ff] FP32
: act-obs-alloc ( -- )
  ?model-ready
  act-obs-buf ?dup if free throw 0 to act-obs-buf then
  tb-n-layer @ tb-d-ff @ * 4 * dup act-obs-bytes !
  allocate throw to act-obs-buf
  act-obs-buf act-obs-bytes @ 0 fill ;

: act-obs-free-impl ( -- )
  0 act-obs-on !
  act-obs-buf ?dup if free throw 0 to act-obs-buf then
  0 act-obs-bytes ! ;
' act-obs-free-impl is act-obs-free

\ Read observed FP32 activation value at (blk, elem)
: act-obs@ ( blk elem -- ) ( F: -- r )
  { blk elem }
  act-obs-buf 0= if s" act: observation buffer not allocated" exception throw then
  blk 0< blk tb-n-layer @ >= or if s" act: blk out of range" exception throw then
  elem 0< elem tb-d-ff @ >= or if s" act: elem out of range" exception throw then
  act-obs-buf blk tb-d-ff @ * elem + 4 * + sf@ ;

\ Clear all interventions (invalidates KV cache!)
: act-int-clear ( -- )
  0 act-int-cnt !
  0 act-int-on !
  act-invalidate-cache ;

\ Add a validated single-element SwiGLU intervention:
\   ( blk elem op pol pos -- ) ( F: val -- )
: act-int-add ( blk elem op pol pos -- ) ( F: val -- )
  ?model-ready
  fdup act-finite? 0= if fdrop 2drop 2drop drop s" act: non-finite intervention value" exception throw then
  { blk elem op pol pos } { F: val }
  blk 0< blk tb-n-layer @ >= or if s" act: invalid block index" exception throw then
  elem 0< elem tb-d-ff @ >= or if s" act: invalid element index" exception throw then
  op 0< op ACT-OP-SET > or if s" act: invalid op code" exception throw then
  pol 0< pol ACT-POS-FROM > or if s" act: invalid position policy" exception throw then
  pos 0< pol ACT-POS-ALL <> and if s" act: negative target position" exception throw then
  act-int-cnt @ ACT-MAX-INTS >= if s" act: intervention table full" exception throw then
  act-int-cnt @ { idx }
  blk  act-int-blk  idx cells + !
  elem act-int-elem idx cells + !
  op   act-int-op   idx cells + !
  pol  act-int-pol  idx cells + !
  pos  act-int-pos  idx cells + !
  val  act-int-val  idx floats + f!
  idx 1+ act-int-cnt !
  1 act-int-on !
  act-invalidate-cache ;

\ Convenience: replace intervention list with a single spec
: act-int-set ( blk elem op pol pos -- ) ( F: val -- )
  act-int-clear act-int-add ;

\ Update value of intervention slot 0 interactively (invalidates KV cache!)
: act-int-val! ( idx -- ) ( F: val -- )
  fdup act-finite? 0= if fdrop drop s" act: non-finite intervention value" exception throw then
  dup 0< over act-int-cnt @ >= or if fdrop drop s" act: slot index out of range" exception throw then
  floats act-int-val + f!
  act-invalidate-cache ;

\ Internal hook implementations
: act-pos-matches? ( pol tpos curpos -- flag )
  { pol tpos cpos }
  pol ACT-POS-ALL = if true exit then
  pol ACT-POS-EXACT = if cpos tpos = exit then
  cpos tpos >= ;

: act-silu-wrapper ( gate up dst n -- )
  { g u d n }
  g u d n act-orig-silu execute
  act-cur-blk @ { blk }
  act-cur-pos @ { pos }
  blk 0< if exit then
  \ 1. Apply active interventions BEFORE observation or AFTER?
  \    Observe raw pre-intervention activation ONLY when act-int-on = 0, or capture post-intervention
  \    activation into act-obs-buf so inspection reflects the exact vector entering ffn_down!
  act-int-on @ 0<> if
    act-int-cnt @ 0 ?do
      act-int-blk i cells + @ blk = if
        act-int-pol i cells + @ act-int-pos i cells + @ pos act-pos-matches? if
          act-int-elem i cells + @ { el }
          el n < if
            d el 4 * + { ptr }
            act-int-val i floats + f@ { F: v }
            act-int-op i cells + @ case
              ACT-OP-MUL of ptr sf@ v f* ptr sf! endof
              ACT-OP-ADD of ptr sf@ v f+ ptr sf! endof
              ACT-OP-SET of v ptr sf! endof
            endcase
          then
        then
      then
    loop
  then
  act-obs-on @ 0<> if
    pos act-obs-pos @ = if
      act-obs-buf 0<> n tb-d-ff @ = and if
        d  act-obs-buf blk tb-d-ff @ * 4 * +  n 4 *  move
      then
    then
  then ;

: act-cblk-wrapper ( inp out pos blk-idx -- )
  dup act-cur-blk !
  over act-cur-pos !
  act-orig-cblk ['] execute catch
  -1 act-cur-blk !
  -1 act-cur-pos !
  throw ;

\ Install / restore deferred wrappers (respecting quiescent boundary)
: act-install ( -- )
  ?matvec-quiescent
  act-installed @ if exit then
  action-of op-transformer-block-cached to act-orig-cblk
  action-of op-silu-mul                 to act-orig-silu
  ['] act-cblk-wrapper is op-transformer-block-cached
  ['] act-silu-wrapper is op-silu-mul
  1 act-installed !
  act-invalidate-cache ;

: act-restore-impl ( -- )
  ?matvec-quiescent
  act-installed @ 0= if exit then
  act-orig-cblk is op-transformer-block-cached
  act-orig-silu is op-silu-mul
  0 act-installed !
  0 act-obs-on !
  0 act-int-on !
  act-invalidate-cache ;
' act-restore-impl is act-restore

: act-obs-enable ( pos -- )
  act-obs-buf 0= if act-obs-alloc then
  act-obs-pos !
  1 act-obs-on !
  act-installed @ 0= if act-install then ;

: act-obs-disable ( -- )
  0 act-obs-on ! ;

: act-info ( -- )
  ."   act-installed=" act-installed @ 0 .r
  ."  obs_on=" act-obs-on @ 0 .r ." (pos=" act-obs-pos @ 0 .r ." )"
  ."  int_on=" act-int-on @ 0 .r ." (cnt=" act-int-cnt @ 0 .r ." )" cr
  act-int-cnt @ 0 ?do
    ."     int[" i 0 .r ." ]: blk=" act-int-blk i cells + @ 0 .r
    ."  elem=" act-int-elem i cells + @ 0 .r
    ."  op=" act-int-op i cells + @ 0 .r
    ."  pol=" act-int-pol i cells + @ 0 .r
    ."  pos=" act-int-pos i cells + @ 0 .r
    ."  val=" act-int-val i floats + f@ f. cr
  loop ;
