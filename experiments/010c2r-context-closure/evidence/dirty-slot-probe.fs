\ 010C.2.R — independent dirty-slot / KV lifecycle probe (Qwen3.5-0.8B).
\ Verifies: logical populated length vs highest physically written slot,
\ sequential + batched + partial-final-batch prefill, pending vs committed,
\ interrupted execution, exception paths, state invalidation, shorter-after-longer,
\ capacity change, model replacement, and stale-slot invisibility.
\ All inputs are synthetic.

require /Users/<user>/dev/FORTHBrain/forthbrain.fs
require /Users/<user>/dev/FORTHBrain/src/qwen35-model.fs

: check ( flag a u -- ) rot if 2drop else type cr exception throw then ;
: m-qwen08 ( -- a u )
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" ;

$A5 constant P-KV
$5A constant P-POS

0 Value p-la   0 Value p-lb   0 Value p-lc   0 Value p-ld
Create p-ids 4096 cells allot

: p-seq ( n base -- ) { n base } n 0 ?do base i + p-ids i cells + ! loop ;

: p-region-all ( addr u c -- flag ) { a u c }
  u 0<= if true exit then
  u 0 ?do a i + c@ c <> if false unloop exit then loop
  true ;

\ True when every full-attention block still holds byte `c` in slots [s0, s0+ns).
: p-slots-all ( s0 ns c -- flag ) { s0 ns c | ok }
  true to ok
  q35-n-layer @ 0 ?do
    i q35-full? if
      i s0 q35-kv-offset q35-k-base + ns q35-kv-dim-size * 4 * c p-region-all 0= if false to ok then
      i s0 q35-kv-offset q35-v-base + ns q35-kv-dim-size * 4 * c p-region-all 0= if false to ok then
    then
  loop
  ok ;

: p-poison-all ( -- )
  q35-n-layer @ 0 ?do
    i q35-full? if
      q35-k-base i q35-slot q35-kv-layer-bytes * + q35-kv-layer-bytes P-KV fill
      q35-v-base i q35-slot q35-kv-layer-bytes * + q35-kv-layer-bytes P-KV fill
    then
  loop
  q35-pos-base q35-kv-cap cells P-POS fill ;

: p-same ( a b -- flag ) { a b | u } q35m-vocab 4 * to u a u b u compare 0= ;

: p-expected-reset-bytes ( nclear -- n ) { nc }
  nc q35-kv-dim-size * 4 * q35-n-full @ * 2 * nc cells + ;

: p-try-prefill ( ids n logits -- code ) ['] q35m-prefill catch >r 2drop drop r> ;
: p-try-alloc ( cap -- code ) ['] q35m-alloc catch >r drop r> ;
: p-try-step ( tok logits -- code ) ['] q35m-step catch >r 2drop r> ;
: p-try-cgen ( ids np maxn -- code )
  ['] cgen-from-tokens-incremental catch >r 2drop drop r> ;

Variable p-cancel-at  0 p-cancel-at !
: p-progress-hook ( phase done total -- ) { ph dn tt }
  ph PROGRESS-PREFILL = dn p-cancel-at @ = and if
    s" probe: simulated cancellation" exception throw
  then ;

Variable p-hook-count  0 p-hook-count !
Variable p-hook-at     0 p-hook-at !
: p-layer-hook ( addr n layer -- ) { a n ly }
  1 p-hook-count +!
  p-hook-count @ p-hook-at @ = if
    s" probe: simulated mid-token interruption" exception throw
  then ;

\ ---------------------------------------------------------------------------
: t1-fresh-and-sequential ( -- )
  depth { d0 } fdepth { fd0 }
  512 q35m-alloc
  ." NFULL=" q35-n-full @ . ."  KVDIM=" q35-kv-dim-size .
  ."  NCAP=" q35-kv-cap . ."  VOCAB=" q35m-vocab . cr
  q35-kv-dirty-slots 0= s" T1 fresh alloc dirty=0" check
  q35-kv-reset-bytes 0= s" T1 fresh alloc reset-bytes=0" check
  q35-kv-len 0= s" T1 fresh alloc len=0" check
  p-poison-all
  100 1000 p-seq
  p-ids 100 p-la q35m-prefill
  q35-kv-dirty-slots 100 = s" T1 sequential dirty=100" check
  q35-kv-len 100 = s" T1 sequential len=100" check
  100 412 P-KV p-slots-all s" T1 no physical write beyond dirty boundary" check
  q35m-len 100 = s" T1 q35m-len tracks committed tokens" check
  q35m-lengths-consistent? s" T1 lengths consistent" check
  q35m-reset
  q35-kv-dirty-slots 0= s" T1 reset dirty=0" check
  q35-kv-len 0= s" T1 reset len=0" check
  q35-kv-reset-bytes 100 p-expected-reset-bytes = s" T1 reset-bytes matches formula" check
  0 100 0 p-slots-all s" T1 reset zeroed [0,dirty)" check
  100 412 P-KV p-slots-all s" T1 reset left slots beyond dirty untouched" check
  q35m-reset
  q35-kv-reset-bytes 0= s" T1 second consecutive reset clears 0 bytes" check
  depth d0 = s" T1 data stack balanced" check
  fdepth fd0 = s" T1 fp stack balanced" check
  ." T1_OK=1" cr ;

\ ---------------------------------------------------------------------------
: t2-stale-invisibility ( -- )
  20 2000 p-seq
  q35m-reset
  p-ids 20 p-la q35m-prefill
  q35m-reset
  p-poison-all
  p-ids 20 p-lb q35m-prefill
  p-la p-lb p-same
    s" T2 poisoned-beyond-len logits identical to clean run" check
  20 492 P-KV p-slots-all s" T2 poison beyond len survives (never read)" check
  ." T2_OK=1" cr ;

\ ---------------------------------------------------------------------------
: t3-batched-partial-final ( -- )
  q35m-reset
  19 3000 p-seq
  p-ids 19 p-la 8 q35m-prefill-batched
  q35-kv-dirty-slots 19 = s" T3 batched(8,8,3) dirty=19" check
  q35-kv-len 19 = s" T3 batched len=19" check
  q35m-lengths-consistent? s" T3 batched lengths consistent" check
  q35m-reset
  p-ids 19 p-lb q35m-prefill
  p-la p-lb p-same
    s" T3 batched partial-final-batch == sequential" check
  q35m-reset
  p-poison-all
  p-ids 19 p-lc 8 q35m-prefill-batched
  19 493 P-KV p-slots-all s" T3 batched no write beyond dirty" check
  p-la p-lc p-same
    s" T3 batched poisoned == batched clean" check
  ." T3_OK=1" cr ;

\ ---------------------------------------------------------------------------
: t4-interrupted-execution ( -- )
  q35m-reset
  30 4000 p-seq
  10 p-cancel-at !
  ['] p-progress-hook progress!
  p-ids 30 p-la p-try-prefill { code }
  progress-off
  code 0<> s" T4 cancellation threw" check
  q35-kv-dirty-slots 10 = s" T4 dirty covers the 10 physically written slots" check
  q35-kv-len 0= s" T4 rollback restored logical length to 0" check
  q35m-valid? 0= s" T4 state invalidated after cancellation" check
  q35m-reset
  q35-kv-dirty-slots 0= s" T4 post-cancel reset dirty=0" check
  q35-kv-reset-bytes 10 p-expected-reset-bytes =
    s" T4 post-cancel reset cleared the cancelled slots" check
  p-ids 30 p-lb q35m-prefill
  q35m-reset
  p-ids 30 p-lc q35m-prefill
  p-lb p-lc p-same
    s" T4 post-cancel recovery logits == fresh execution" check
  ." T4_OK=1" cr ;

\ ---------------------------------------------------------------------------
: t5-exception-paths ( -- )
  \ (a) rejected token: pre-validation only, state must stay intact and valid
  q35m-reset
  150 5000 p-seq
  p-ids 100 p-la q35m-prefill
  q35-kv-dirty-slots 100 = s" T5 pre-error dirty=100" check
  99999999 p-ld p-try-step { code }
  code 0<> s" T5 out-of-range token rejected" check
  q35m-valid? s" T5 rejected token preserved valid state" check
  q35-kv-dirty-slots 100 = s" T5 dirty unchanged by rejected token" check
  q35m-len 100 = s" T5 logical length unchanged by rejected token" check
  p-ids 100 cells + 50 p-lb q35m-prefill
  q35-kv-dirty-slots 150 = s" T5 continuation after rejection dirty=150" check
  q35m-reset
  p-ids 150 p-lc q35m-prefill
  p-lb p-lc p-same
    s" T5 post-rejection continuation == fresh execution" check
  \ (b) mid-token interruption: exception after some layers already wrote KV
  40 5500 p-seq
  q35-n-layer @ 30 * 5 + p-hook-at !
  0 p-hook-count !
  ['] p-layer-hook is q35m-layer-hook
  q35m-reset
  p-ids 40 p-la p-try-prefill { code2 }
  ['] q35m-noop-layer-hook is q35m-layer-hook
  code2 0<> s" T5 mid-token interruption threw" check
  q35m-valid? 0= s" T5 mid-token interruption invalidated state" check
  q35-kv-dirty-slots 31 = s" T5 dirty covers 30 committed + 1 partial slot" check
  q35-kv-len 0= s" T5 rollback restored logical length" check
  q35m-reset
  q35-kv-dirty-slots 0= s" T5 post-interruption reset dirty=0" check
  q35-kv-reset-bytes 31 p-expected-reset-bytes =
    s" T5 post-interruption reset cleared all 31 touched slots" check
  p-ids 40 p-lb q35m-prefill
  q35m-reset
  p-ids 40 p-lc q35m-prefill
  p-lb p-lc p-same
    s" T5 post-interruption recovery == fresh execution" check
  \ (c) capacity exhaustion at the boundary
  8 q35m-alloc
  8 6000 p-seq
  p-ids 8 p-la q35m-prefill
  q35-kv-dirty-slots 8 = s" T5 at-capacity dirty=8" check
  6008 p-ld p-try-step { code3 }
  code3 0<> s" T5 capacity exhaustion rejected" check
  q35-kv-dirty-slots 8 = s" T5 dirty unchanged by rejected overflow step" check
  512 q35m-alloc
  ." T5_OK=1" cr ;

\ ---------------------------------------------------------------------------
: t6-capacity-change-and-replacement ( -- )
  q35m-reset
  100 7000 p-seq
  p-ids 100 p-la q35m-prefill
  q35-kv-dirty-slots 100 = s" T6 pre-change dirty=100" check
  q35m-valid? s" T6 valid before rejected alloc" check
  0 p-try-alloc { c0 }
  c0 0<> s" T6 zero capacity rejected" check
  q35m-valid? s" T6 state preserved after zero-capacity rejection" check
  q35-kv-dirty-slots 100 = s" T6 dirty preserved after rejection" check
  100000000 p-try-alloc { c1 }
  c1 0<> s" T6 absurd capacity rejected" check
  q35m-valid? s" T6 state preserved after absurd-capacity rejection" check
  256 q35m-alloc
  q35-kv-cap 256 = s" T6 new capacity 256" check
  q35-kv-dirty-slots 0= s" T6 re-alloc dirty=0" check
  q35-kv-len 0= s" T6 re-alloc len=0" check
  q35-kv-reset-bytes 0= s" T6 re-alloc reset-bytes=0" check
  p-poison-all
  p-ids 100 p-lb q35m-prefill
  100 156 P-KV p-slots-all s" T6 no write beyond dirty after capacity change" check
  512 q35m-alloc
  p-ids 100 p-lc q35m-prefill
  p-lb p-lc p-same
    s" T6 logits identical across 256 vs 512 capacity" check
  q35m-free
  q35-kv-dirty-slots 0= s" T6 free dirty=0" check
  q35-kv-len 0= s" T6 free len=0" check
  q35m-init
  512 q35m-alloc
  p-poison-all
  p-ids 100 p-ld q35m-prefill
  p-lc p-ld p-same
    s" T6 replacement-instance logits == original instance" check
  ." T6_OK=1" cr ;

\ ---------------------------------------------------------------------------
: t7-shorter-after-longer-cgen ( -- )
  m-qwen08 512 fb-load
  fb-context-capacity 512 = s" T7 cgen capacity 512" check
  200 8000 p-seq
  p-ids 200 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? s" T7 first request full replay" check
  q35-kv-dirty-slots 200 = s" T7 dirty=200 after first request" check
  250 8000 p-seq
  p-ids 250 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? 0= s" T7 compatible extended prefix reuses state" check
  fb-last-reused-tokens 200 = s" T7 reused 200 tokens" check
  q35-kv-dirty-slots 250 = s" T7 dirty=250 after incremental reuse" check
  9999 p-ids 5 cells + !
  p-ids 250 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? s" T7 edited history forces replay" check
  fb-last-replay-reason$ s" prefix-mismatch" str= s" T7 replay reason prefix-mismatch" check
  100 9500 p-seq
  p-ids 100 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? s" T7 shorter request forces replay" check
  q35-kv-dirty-slots 100 = s" T7 dirty=100 after shorter request" check
  q35-kv-reset-bytes 250 p-expected-reset-bytes =
    s" T7 replay reset cleared the 250 previously written slots" check
  cgen-logits-buf p-la q35m-vocab 4 * move
  q35m-reset
  q35-kv-reset-bytes 100 p-expected-reset-bytes =
    s" T7 subsequent reset cleared exactly the 100 re-written slots" check
  fb-close
  m-qwen08 512 fb-load
  p-ids 100 1 cgen-from-tokens-incremental drop
  cgen-logits-buf p-lb q35m-vocab 4 * move
  p-la p-lb p-same
    s" T7 shorter-after-longer logits == fresh execution" check
  ." T7_OK=1" cr ;

\ ---------------------------------------------------------------------------
m-qwen08 brain-open
q35m-init
q35m-vocab 4 * allocate throw to p-la
q35m-vocab 4 * allocate throw to p-lb
q35m-vocab 4 * allocate throw to p-lc
q35m-vocab 4 * allocate throw to p-ld
t1-fresh-and-sequential
t2-stale-invisibility
t3-batched-partial-final
t4-interrupted-execution
t5-exception-paths
t6-capacity-change-and-replacement
q35m-free
brain-close
t7-shorter-after-longer-cgen
." DIRTY_SLOT_PROBE_DONE" cr
bye
