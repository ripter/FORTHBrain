\ FORTHBrain Experiment 007C — Persistent FP32 KV Cache & Incremental Model Execution
\
\ Layout (contiguous FP32, zero repacking, inspection-friendly):
\   kv-k-base : [n_layer, kv_cap, n_head_kv, head_dim] IEEE binary32  (post-RoPE K)
\   kv-v-base : [n_layer, kv_cap, n_head_kv, head_dim] IEEE binary32  (raw V)
\   For SmolLM2-135M (30 layers, 3 KV heads, head_dim=64):
\     pos stride   = 3 * 64 * 4 = 768 bytes
\     layer stride = kv_cap * 768 bytes
\     total K + V  = 30 * 2 * 768 = 46,080 bytes per cached token
\
\ Preserves all existing replaceable Defer boundaries (`op-rmsnorm`, `op-quant-q8_0`,
\ `op-quant-q8_1`, `matvec-q4-q8`, `op-matvec-q4_1`, `op-rope`, `op-silu-mul`,
\ `op-lm-head`) and adds explicit cached boundaries:
\   Defer op-attn-cached              ( Q K-layer V-layer out pos nh nkv hd sbuf -- )
\   Defer op-transformer-block-cached ( inp out pos blk-idx -- )
\
\ Conservative cache-validity policy:
\   Snapshots the execution tokens of all cache-affecting neural operations plus
\   `brain-map-addr` on `kv-alloc`/`kv-reset`. Sampler (`op-select-token`, `rng-uniform`)
\   and LM-head (`op-lm-head`) changes do NOT invalidate the neural KV cache.
\   Any change to a cache-affecting neural XT or Brain mapping causes `?kv-valid` to
\   reject stale reuse until explicit `kv-reset` or `kv-rebuild`.

[defined] model-alloc [IF] [ELSE] require model-forward.fs [THEN]
require progress.fs
require pool-state.fs

\ ---------------------------------------------------------------------------
\ Incremental Cached GQA Attention (single query token at position `pos`)
\ ---------------------------------------------------------------------------
\ Layout:
\   Q       : [n_head * head_dim] FP32 (single token, post-RoPE)
\   K-layer : [kv_cap, n_head_kv * head_dim] FP32 (positions 0..pos valid, post-RoPE)
\   V-layer : [kv_cap, n_head_kv * head_dim] FP32 (positions 0..pos valid)
\   out     : [n_head * head_dim] FP32
\   scores-buf : at least (pos + 1) * 4 bytes

\ Optional off-by-default cached profiling counters (microseconds)
Variable kv-prof-on       0 kv-prof-on !
Variable kv-prof-embd-us  0 kv-prof-embd-us !
Variable kv-prof-proj-us  0 kv-prof-proj-us !
Variable kv-prof-rope-us  0 kv-prof-rope-us !
Variable kv-prof-dot-us   0 kv-prof-dot-us !
Variable kv-prof-sm-us    0 kv-prof-sm-us !
Variable kv-prof-vsum-us  0 kv-prof-vsum-us !
Variable kv-prof-ffn-us   0 kv-prof-ffn-us !
Variable kv-prof-norm-us  0 kv-prof-norm-us !
Variable kv-prof-lmh-us   0 kv-prof-lmh-us !
Variable kv-prof-other-us 0 kv-prof-other-us !

: kv-prof-reset ( -- )
  0 kv-prof-embd-us !  0 kv-prof-proj-us !  0 kv-prof-rope-us !
  0 kv-prof-dot-us !   0 kv-prof-sm-us !    0 kv-prof-vsum-us !
  0 kv-prof-ffn-us !   0 kv-prof-norm-us !  0 kv-prof-lmh-us !
  0 kv-prof-other-us ! ;

: kv-t0 ( -- u ) kv-prof-on @ if utime drop else 0 then ;
: kv-t+ ( t0 var -- ) kv-prof-on @ if utime drop rot - swap +! else 2drop then ;

\ The cached attention kernel itself is shared with other architectures and lives in
\ src/attn-cached.fs. The profiling counters above are retained for the SmolLM2
\ cached path; the kernel is numerically identical to Experiment 007C.
[defined] op-attn-cached [IF] [ELSE] require attn-cached.fs [THEN]
' causal-gqa-attn-cached-f32 is op-attn-cached

\ ---------------------------------------------------------------------------
\ Persistent FP32 KV Cache State & Conservative Configuration Signature
\ ---------------------------------------------------------------------------
Variable kv-ready         0 kv-ready !
Variable kv-valid         0 kv-valid !
Variable kv-busy          0 kv-busy !
Variable kv-cap           0 kv-cap !
Variable kv-len           0 kv-len !
Variable kv-n-layer       0 kv-n-layer !
Variable kv-n-head-kv     0 kv-n-head-kv !
Variable kv-head-dim      0 kv-head-dim !
Variable kv-dim           0 kv-dim !
Variable kv-pos-stride    0 kv-pos-stride !     \ kv_dim * 4 bytes (768 B for SmolLM2)
Variable kv-layer-stride  0 kv-layer-stride !   \ kv_cap * kv_pos_stride bytes
Variable kv-bound-map     0 kv-bound-map !
Variable kv-bound-gen     0 kv-bound-gen !
Variable kv-mem-sz        0 kv-mem-sz !
Variable kv-alloc-us      0 kv-alloc-us !

0 Value kv-k-base         \ [n_layer, kv_cap, kv_dim] FP32
0 Value kv-v-base         \ [n_layer, kv_cap, kv_dim] FP32
0 Value kv-scores         \ [kv_cap] FP32 attention score scratch
0 Value kv-hist-ids       \ [kv_cap] cells: committed token ID history for rebuild
0 Value kv-step-a         \ [d_model] FP32 single-token hidden buffer A
0 Value kv-step-b         \ [d_model] FP32 single-token hidden buffer B
0 Value kv-step-norm      \ [d_model] FP32 single-token final RMSNorm buffer

\ Forward-declared cached transformer block deferred word (bound below)
Defer op-transformer-block-cached ( inp out pos blk-idx -- )

\ 14-cell conservative neural configuration signature (excludes sampler & LM head!)
14 constant KV-SIG-LEN
Create kv-sig KV-SIG-LEN cells allot

: kv-snapshot-sig ( addr -- )
  { a }
  action-of matvec-q4-q8                a  0 cells + !
  action-of op-matvec-q4_1              a  1 cells + !
  action-of op-quant-q8_0               a  2 cells + !
  action-of op-quant-q8_1               a  3 cells + !
  action-of op-rmsnorm                  a  4 cells + !
  action-of op-rope                     a  5 cells + !
  action-of op-silu-mul                 a  6 cells + !
  action-of op-attn-cached              a  7 cells + !
  action-of op-transformer-block-cached a  8 cells + !
  job-kernel-xt @                       a  9 cells + !
  pool-q41-kernel @                     a 10 cells + !
  pool-partition-identity               a 11 cells + !
  pool-partition-compat-nw              a 12 cells + !
  action-of op-vec-add                  a 13 cells + ! ;

Create kv-cur-sig KV-SIG-LEN cells allot

: kv-sig-matches? ( -- flag )
  kv-cur-sig kv-snapshot-sig
  KV-SIG-LEN 0 do
    kv-sig i cells + @  kv-cur-sig i cells + @ <> if false unloop exit then
  loop
  true ;

\ Introspection words
: kv-capacity  ( -- u ) kv-cap @ ;
: kv-length    ( -- u ) kv-len @ ;
: kv-mem-bytes ( -- u ) kv-mem-sz @ ;
: kv-history   ( -- addr len ) kv-hist-ids kv-len @ ;

: kv-valid? ( -- flag )
  brain-open? 0= if false exit then
  kv-ready @ 0= if false exit then
  kv-valid @ 0= if false exit then
  kv-bound-map @ brain-map-addr @ <> if false exit then
  kv-bound-gen @ brain-gen-id @ <> if false exit then
  kv-sig-matches? ;

: ?kv-ready ( -- )
  ?model-ready
  kv-ready @ 0= if s" kv: call kv-alloc before using cache" exception throw then
  kv-bound-map @ brain-map-addr @ <>  kv-bound-gen @ brain-gen-id @ <> or if
    0 kv-valid !
    s" kv: Brain instance changed; call kv-alloc again" exception throw
  then ;

: ?kv-valid ( -- )
  ?kv-ready
  kv-valid @ 0= if s" kv: cache invalidated; call kv-reset or kv-rebuild" exception throw then
  kv-sig-matches? 0= if
    0 kv-valid !
    s" kv: neural operation configuration changed; call kv-reset or kv-rebuild" exception throw
  then ;

: kv-invalidate ( -- )
  0 kv-valid ! ;

\ Checked pointer accessors for layer K/V buffers (inspection & execution)
: kv-k-layer-ptr ( layer -- addr )
  dup 0< over kv-n-layer @ >= or if drop s" kv: layer index out of range" exception throw then
  kv-layer-stride @ * kv-k-base + ;

: kv-v-layer-ptr ( layer -- addr )
  dup 0< over kv-n-layer @ >= or if drop s" kv: layer index out of range" exception throw then
  kv-layer-stride @ * kv-v-base + ;

: kv-k-ptr ( layer pos -- addr )
  dup 0< over kv-cap @ >= or if 2drop s" kv: pos out of range" exception throw then
  swap kv-k-layer-ptr swap kv-pos-stride @ * + ;

: kv-v-ptr ( layer pos -- addr )
  dup 0< over kv-cap @ >= or if 2drop s" kv: pos out of range" exception throw then
  swap kv-v-layer-ptr swap kv-pos-stride @ * + ;

: kv-free-one ( addr -- ) ?dup if free throw then ;

: kv-free ( -- )
  ?matvec-quiescent
  kv-busy @ 0<> if s" kv: cannot free while cached execution is active" exception throw then
  kv-k-base    kv-free-one  0 to kv-k-base
  kv-v-base    kv-free-one  0 to kv-v-base
  kv-scores    kv-free-one  0 to kv-scores
  kv-hist-ids  kv-free-one  0 to kv-hist-ids
  kv-step-a    kv-free-one  0 to kv-step-a
  kv-step-b    kv-free-one  0 to kv-step-b
  kv-step-norm kv-free-one  0 to kv-step-norm
  0 kv-cap !  0 kv-len !  0 kv-mem-sz !  0 kv-ready !  0 kv-valid !  0 kv-bound-map !
  0 pool-partition-min-m ! ;

: kv-grab ( n -- addr )
  dup kv-mem-sz +!
  allocate throw ;

\ Checked allocation for persistent FP32 KV cache (requires open Brain & model-alloc)
: kv-alloc ( max-seq -- )
  ?model-ready
  ?matvec-quiescent
  kv-busy @ 0<> if s" kv: cannot allocate while cached execution is active" exception throw then
  dup 1 < over model-ctx-len > or if
    drop s" kv: capacity must be in [1, context_length]" exception throw
  then
  \ Checked arithmetic guard: cap <= 4096 keeps FP32 cache <= ~180 MiB on SmolLM2
  dup 4096 > if drop s" kv: capacity exceeds experiment 007C safe ceiling (4096)" exception throw then
  kv-ready @ if kv-free then
  utime drop { t0 }
  dup kv-cap !
  tb-n-layer @    kv-n-layer !
  tb-n-head-kv @  kv-n-head-kv !
  tb-head-dim @   kv-head-dim !
  tb-kv-dim @     kv-dim !
  tb-kv-dim @ 4 * kv-pos-stride !
  dup kv-pos-stride @ * kv-layer-stride !

  0 kv-mem-sz !
  kv-n-layer @ kv-layer-stride @ * { total-half }
  total-half kv-grab to kv-k-base
  total-half kv-grab to kv-v-base
  dup 12 *   kv-grab to kv-scores      \ 3 * kv_cap floats (supports 1-head & shared GQA-3)
  dup cells  kv-grab to kv-hist-ids
  tb-d-model @ 4 * kv-grab to kv-step-a
  tb-d-model @ 4 * kv-grab to kv-step-b
  tb-d-model @ 4 * kv-grab to kv-step-norm
  drop

  kv-k-base total-half 0 fill
  kv-v-base total-half 0 fill
  0 kv-len !
  \ Publish the smallest partitioned matrix height so the pool compatibility
  \ token can prove align4 stays in its aligned regime for every shape.
  brain-min-partitioned-m pool-partition-min-m !
  brain-map-addr @ kv-bound-map !
  brain-gen-id   @ kv-bound-gen !
  kv-sig kv-snapshot-sig
  1 kv-valid !
  1 kv-ready !
  utime drop t0 - kv-alloc-us ! ;

\ Zero any uncommitted slot `pos` across all layers (used for clean error recovery)
: kv-clear-slot ( pos -- )
  { pos }
  pos 0< pos kv-cap @ >= or if exit then
  kv-n-layer @ 0 do
    i pos kv-k-ptr kv-pos-stride @ 0 fill
    i pos kv-v-ptr kv-pos-stride @ 0 fill
  loop ;

\ Explicit reset: clears committed count & zeros previously populated slots so old
\ entries can never leak into a new sequence, then refreshes configuration signature.
: kv-reset ( -- )
  ?kv-ready
  ?matvec-quiescent
  kv-busy @ 0<> if s" kv: cannot reset while cached execution is active" exception throw then
  kv-len @ { old-len }
  old-len 0> if
    kv-n-layer @ 0 do
      i kv-k-layer-ptr old-len kv-pos-stride @ * 0 fill
      i kv-v-layer-ptr old-len kv-pos-stride @ * 0 fill
    loop
    kv-hist-ids old-len cells 0 fill
  then
  0 kv-len !
  kv-sig kv-snapshot-sig
  1 kv-valid ! ;

: kv-info ( -- )
  ."   kv-ready=" kv-ready @ 0 .r
  ."  valid=" kv-valid? if ." yes" else ." no" then
  ."  len=" kv-len @ 0 .r ." /" kv-cap @ 0 .r
  ."  bytes=" kv-mem-sz @ 0 .r
  ."  pos_stride=" kv-pos-stride @ 0 .r cr ;

\ ---------------------------------------------------------------------------
\ Incremental Cached Transformer Block (1 new token at position `pos`)
\ Reuses ALL existing replaceable neural boundaries & 1-token tb-* scratch!
\ ---------------------------------------------------------------------------
: transformer-block-cached ( inp out pos blk-idx -- )
  ?kv-ready
  { inp out pos blk-idx }
  pos 0< pos kv-cap @ >= or if s" kv: block pos out of range" exception throw then
  blk-idx tb-bind-block

  tb-d-model @ { dm }
  tb-kv-dim  @ { kvd }
  tb-d-ff    @ { dff }
  bt-anorm @ brain-tensor-data drop { w-anorm }
  bt-fnorm @ brain-tensor-data drop { w-fnorm }
  blk-idx pos kv-k-ptr { k-slot }
  blk-idx pos kv-v-ptr { v-slot }

  \ 1. Attention RMSNorm
  kv-t0
  inp w-anorm tb-attn-norm dm tb-eps f@ op-rmsnorm
  kv-prof-other-us kv-t+

  \ 2. Quantize attn_norm -> Q8_0 & compute Q, K (directly into KV slot!), V (directly into KV slot!)
  kv-t0
  tb-attn-norm tb-q8-buf dm op-quant-q8_0
  bt-wq @ tb-q8-buf tb-q   tb-proj-q4_0
  bt-wk @ tb-q8-buf k-slot tb-proj-q4_0
  bt-wv @ tb-q8-buf v-slot tb-proj-q4_0
  kv-prof-proj-us kv-t+

  \ 3. Apply Llama NORM RoPE at `pos` to Q and cached K_slot in place
  kv-t0
  tb-q   tb-n-head    @ tb-head-dim @ pos tb-freq f@ op-rope
  k-slot tb-n-head-kv @ tb-head-dim @ pos tb-freq f@ op-rope
  kv-prof-rope-us kv-t+

  \ 4. Incremental causal GQA attention over cached K[0..pos], V[0..pos]
  tb-q
  blk-idx kv-k-layer-ptr
  blk-idx kv-v-layer-ptr
  tb-attn-ctx
  pos tb-n-head @ tb-n-head-kv @ tb-head-dim @ kv-scores
  op-attn-cached

  \ 5. Output projection W_o
  kv-t0
  tb-attn-ctx tb-q8-buf dm op-quant-q8_0
  bt-wo @ tb-q8-buf tb-attn-out tb-proj-q4_0
  kv-prof-proj-us kv-t+

  \ 6. Residual 1 + FFN RMSNorm
  kv-t0
  inp tb-attn-out tb-ffn-inp dm op-vec-add
  tb-ffn-inp w-fnorm tb-ffn-norm dm tb-eps f@ op-rmsnorm
  kv-prof-other-us kv-t+

  \ 7. FFN gate/up + SwiGLU + down (Q4_0 or Q4_1)
  kv-t0
  tb-ffn-norm tb-q8-buf dm op-quant-q8_0
  bt-wgate @ tb-q8-buf tb-ffn-gate tb-proj-q4_0
  bt-wup   @ tb-q8-buf tb-ffn-up   tb-proj-q4_0
  tb-ffn-gate tb-ffn-up tb-ffn-mid dff op-silu-mul
  bt-wdown @ brain-tensor-type { dtype }
  dtype 2 = if
    tb-ffn-mid tb-q8-buf dff op-quant-q8_0
    bt-wdown @ tb-q8-buf tb-ffn-down tb-proj-q4_0
  else
    dtype 3 = if
      tb-ffn-mid tb-q8-buf dff op-quant-q8_1
      bt-wdown @ tb-q8-buf tb-ffn-down tb-proj-q4_1
    else
      s" kv: unsupported ffn_down tensor type" exception throw
    then
  then
  kv-prof-ffn-us kv-t+

  \ 8. Final residual -> out
  kv-t0
  tb-ffn-inp tb-ffn-down out dm op-vec-add
  kv-prof-other-us kv-t+ ;

' transformer-block-cached is op-transformer-block-cached

\ Portable cached-attention selection is available without native packages.
: attn-use-portable ( -- )
  ?matvec-quiescent
  ['] causal-gqa-attn-cached-f32 is op-attn-cached ;
: forthbrain-use-portable ( -- )
  ?matvec-quiescent
  model-use-portable
  attn-use-portable
  ['] rms-norm-f32              is op-rmsnorm
  ['] rope-norm-f32             is op-rope
  ['] silu-mul-f32              is op-silu-mul
  ['] vec-add-f32               is op-vec-add
  ['] causal-gqa-attn-f32       is op-attn
  ['] transformer-block-forward is op-transformer-block
  ['] transformer-block-cached  is op-transformer-block-cached
  ['] model-lm-head-one         is op-lm-head ;


\ ---------------------------------------------------------------------------
\ Complete Incremental Model Step, Prompt Prefill, and Explicit Cache Rebuild
\ ---------------------------------------------------------------------------
Create kv-one-tok 1 cells allot

\ Process ONE token at position `kv-len`, committing `kv-len += 1` ONLY after full success.
\ If `logits-or-0 <> 0`, computes final RMSNorm and tied Q8_0 vocabulary logits into it;
\ if `logits-or-0 == 0`, skips final RMSNorm and LM head (for intermediate prompt tokens!).
: (model-cached-step) ( tok-id logits-or-0 -- )
  { tid logits }
  ?kv-valid
  tid 0< tid model-vocab-size >= or if s" kv: token id out of range" exception throw then
  kv-len @ { pos }
  pos kv-cap @ >= if s" kv: cache full (capacity reached)" exception throw then

  \ Step 1: Single-token embedding lookup
  kv-t0
  tid kv-one-tok !
  kv-one-tok kv-step-a 1 brain-embed-tokens
  kv-prof-embd-us kv-t+

  \ Step 2: Chain all 30 transformer layers at position `pos`
  kv-step-a { src }
  kv-step-b { dst }
  tb-n-layer @ 0 do
    ?kv-ready
    src dst pos i op-transformer-block-cached
    dst 1 i on-layer-done
    src dst to src to dst
  loop

  \ Step 3: Optional final RMSNorm + tied Q8_0 LM head (skipped when logits == 0!)
  logits 0<> if
    kv-t0
    src m-tid-outnorm @ brain-tensor-data drop kv-step-norm tb-d-model @ tb-eps f@ op-rmsnorm
    kv-prof-norm-us kv-t+
    kv-t0
    kv-step-norm logits op-lm-head
    kv-prof-lmh-us kv-t+
  then

  \ Step 4: Commit position ONLY after all layers and optional LM head succeeded!
  tid kv-hist-ids pos cells + !
  pos 1+ kv-len ! ;

: model-cached-step ( tok-id logits-or-0 -- )
  ?kv-valid
  kv-busy @ 0<> if 2drop s" kv: reentrant cached step rejected" exception throw then
  kv-len @ { saved-pos }
  1 kv-busy !
  ['] (model-cached-step) catch ?dup if
    \ Atomic rollback: never commit partial token, zero dirty slot across all layers!
    saved-pos kv-clear-slot
    0 kv-busy !
    throw
  then
  0 kv-busy ! ;

\ Prefill `n-toks` tokens sequentially into the KV cache, computing final logits ONLY
\ for the last token if `logits-or-0 <> 0`. Validates all tokens and capacity upfront!
: model-cached-prefill ( tok-ids n-toks logits-or-0 -- )
  ?kv-valid
  { tids nt logits }
  nt 1 < if s" kv: prefill requires at least 1 token" exception throw then
  kv-len @ nt + kv-cap @ > if s" kv: prefill exceeds cache capacity" exception throw then
  nt 0 do
    tids i cells + @ dup 0< swap model-vocab-size >= or if
      s" kv: prefill token id out of range" exception throw
    then
  loop
  PROGRESS-PREFILL 0 nt progress
  nt 1- 0 ?do
    tids i cells + @ 0 model-cached-step
    PROGRESS-PREFILL i 1+ nt progress
  loop
  tids nt 1- cells + @ logits model-cached-step
  PROGRESS-PREFILL nt nt progress ;

\ Rebuild the KV cache from its committed token history under the CURRENT neural operations!
\ Safe after neural operation replacement or explicit `kv-invalidate`.
: kv-rebuild ( logits-or-0 -- )
  ?kv-ready
  ?matvec-quiescent
  kv-busy @ 0<> if drop s" kv: cannot rebuild while cached execution is active" exception throw then
  { logits | n saved code }
  kv-len @ to n
  n 0= if kv-reset exit then
  n cells allocate throw to saved
  kv-hist-ids saved n cells move
  kv-reset
  saved n logits ['] model-cached-prefill catch to code
  code if
    \ The replay committed a partial prefix into the live cache and reset the
    \ committed counter/slots. Restore the authoritative token history and
    \ boundary, then mark the numerical cache invalid so no partial prefix can
    \ be reused or continued. A later explicit rebuild replays from scratch.
    saved kv-hist-ids n cells move
    n kv-len !
    0 kv-valid !
    saved free drop
    code throw
  then
  saved free throw ;


\ Optional native attention: available only when the compatible native backend
\ was selected by the default-backend policy or explicitly loaded.
native-backend-active @ [IF]
require kv-cache-native.fs
attn-use-neon-stages
[THEN]
