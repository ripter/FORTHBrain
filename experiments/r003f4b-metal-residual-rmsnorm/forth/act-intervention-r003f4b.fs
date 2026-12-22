\ R003.F.4B Milestone 5 — Multi-Tap Activation Observation & Intervention
\ Proves on real models (0.8B and 27B) under connected GPU execution (graph=2):
\   1. Baseline graph=2 matches graph=0 (0/248,320 logit diffs)
\   2. Observation & intervention across ALL new residual/RMSNorm + SwiGLU boundaries:
\      - GX-TAP-PRE-RES1   (out_proj before residual_add_1)
\      - GX-TAP-POST-RES1  (res = x + out_proj after residual_add_1)
\      - GX-TAP-POST-NORM  (post_attention_norm output)
\      - GX-TAP-SWIGLU     (FFN SwiGLU activation)
\      - GX-TAP-PRE-RES2   (ffn_down before residual_add_2)
\      - GX-TAP-POST-RES2  (out = res + ffn_down after residual_add_2)
\      - GX-TAP-ATTN-NORM  (attn_norm output)
\      - GX-TAP-OUTPUT-NORM (final output_norm output)
\   3. Every observation captures bit-exact activations (0 element diffs vs graph=0),
\      produces 0/248,320 logit diffs, and inserts at most +1 targeted sync wait.
\   4. Every intervention (SET/ADD/MUL) alters downstream logits bit-identically
\      to the equivalent synchronous/graph=0 hook or op wrapper (0/248,320 diffs).
\   5. Legacy hooks (q35-ffn-act-hook, q35m-layer-hook) are never bypassed under graph=2.
\   6. gx-int-set-tap / gx-int-clear bump gx-int-gen -> invalidate cached state signature.
\   7. Clearing observation/intervention restores exact baseline logits and wait count.

require ../../../forthbrain.fs

: dyn-xt ( a u -- xt )
  find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

Create p1 1 cells allot  760 p1 !
0 Value nv
0 Value dm
0 Value ff
0 Value nlay
0 Value ctx
0 Value l-base
0 Value l-g0
0 Value l-obs
0 Value l-int-gx
0 Value l-int-ref
0 Value l-tmp
0 Value ref-act
0 Value int-tmp
0 Value w-base

\ Saved original Defer xts for graph=0 ground-truth wrappers
0 Value orig-vec-add
0 Value orig-rmsnorm

\ Wrapper control state (used ONLY on graph=0 ground-truth captures/interventions)
Variable wr-mode     \ 0=off, 1=capture, 2=intervene
Variable wr-kind     \ tap id
Variable wr-blk      \ target block
Variable wr-add-idx  \ running op-vec-add call counter
Variable wr-elem     \ target element index
Variable wr-op       \ 0=MUL, 1=ADD, 2=SET
FVariable wr-val
0 Value wr-wptr      \ exact weight pointer for RMSNorm tap identification

: apply-host-int ( addr count -- )
  { addr cnt | ptr }
  wr-elem @ dup 0< swap cnt >= or if exit then
  addr wr-elem @ 4 * + to ptr
  wr-val f@
  wr-op @
  dup 0 = if drop ptr sf@ f* ptr sf! exit then
  dup 1 = if drop ptr sf@ f+ ptr sf! exit then
  2 = if ptr sf! else fdrop then ;

: wrap-vec-add ( a b c n -- )
  { a b c n | idx }
  wr-add-idx @ to idx
  1 wr-add-idx +!
  wr-mode @ 0= if a b c n orig-vec-add execute exit then
  \ Tap 1: PRE-RES1 (input b of call 2*blk)
  wr-kind @ 1 = idx wr-blk @ 2 * = and if
    wr-mode @ 1 = if
      b ref-act n 4 * move
      a b c n orig-vec-add execute exit
    else
      b int-tmp n 4 * move
      int-tmp n apply-host-int
      a int-tmp c n orig-vec-add execute exit
    then
  then
  \ Tap 2: POST-RES1 (output c of call 2*blk)
  wr-kind @ 2 = idx wr-blk @ 2 * = and if
    a b c n orig-vec-add execute
    wr-mode @ 1 = if c ref-act n 4 * move else c n apply-host-int then
    exit
  then
  \ Tap 4: PRE-RES2 (input b of call 2*blk+1)
  wr-kind @ 4 = idx wr-blk @ 2 * 1+ = and if
    wr-mode @ 1 = if
      b ref-act n 4 * move
      a b c n orig-vec-add execute exit
    else
      b int-tmp n 4 * move
      int-tmp n apply-host-int
      a int-tmp c n orig-vec-add execute exit
    then
  then
  \ Tap 5: POST-RES2 (output c of call 2*blk+1)
  wr-kind @ 5 = idx wr-blk @ 2 * 1+ = and if
    a b c n orig-vec-add execute
    wr-mode @ 1 = if c ref-act n 4 * move else c n apply-host-int then
    exit
  then
  a b c n orig-vec-add execute ;

: wrap-rmsnorm ( x w y n -- ) ( F: eps -- )
  { x w y n }
  x w y n orig-rmsnorm execute
  wr-mode @ 0= if exit then
  w wr-wptr = if
    wr-mode @ 1 = if
      y ref-act n 4 * move
    else
      y n apply-host-int
    then
  then ;

Variable ffn-call-cnt
: wrap-ffn-hook ( addr n -- )
  { addr n }
  wr-mode @ 0= if exit then
  ffn-call-cnt @ wr-blk @ = if
    wr-mode @ 1 = if
      addr ref-act n 4 * move
    else
      addr n apply-host-int
    then
  then
  1 ffn-call-cnt +! ;

: wrap-layer-hook ( addr nbytes blk -- )
  { addr nb blk }
  wr-mode @ 0= if exit then
  blk wr-blk @ = if
    wr-mode @ 1 = if
      addr ref-act nb move
    else
      addr nb 4 / apply-host-int
    then
  then ;

: diff-u32 ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

: diff-obs-f32 ( ref n -- nd )
  { ref n | nd } 0 to nd
  n 0 ?do
    ctx i s" gx-obs@" dyn-xt execute
    ref i 4 * + sf@ f<> if nd 1+ to nd then
  loop nd ;

: run-one ( -- )
  fb-reset
  p1 1 1 fb-generate-tokens drop ;

: norm-weight-ptr ( tap blk -- ptr )
  { tap blk }
  tap 7 = if s" q35m-norm-data" dyn-call0 exit then
  blk s" q35-full?" dyn-xt execute if
    tap 6 = if blk 0 s" attn_norm.weight" s" q35-ftid" dyn-xt execute
    else       blk 1 s" post_attention_norm.weight" s" q35-ftid" dyn-xt execute then
  else
    tap 6 = if blk 0 s" attn_norm.weight" s" q35r-rtid" dyn-xt execute
    else       blk 1 s" post_attention_norm.weight" s" q35r-rtid" dyn-xt execute then
  then
  brain-tensor-data drop ;

: clear-wrappers ( -- )
  0 wr-mode !
  orig-vec-add  s" op-vec-add"  dyn-xt defer!
  orig-rmsnorm  s" op-rmsnorm"  dyn-xt defer!
  ['] 2drop                s" q35-ffn-act-hook" dyn-xt defer!
  s" q35m-noop-layer-hook" dyn-xt s" q35m-layer-hook" dyn-xt defer! ;

\ Run full observation + intervention check for one tap!
\   ( tap blk elem op nelem name-a name-u -- ) ( F: val -- )
: test-tap ( tap blk elem op nelem na nu -- ) ( F: val -- )
  { tap blk elem op nelem na nu | w-obs w-int obs-d obs-ld int-eff int-vs-ref res-d res-w }
  wr-val f!
  tap wr-kind !  blk wr-blk !  elem wr-elem !  op wr-op !
  tap 3 = tap 6 = or tap 7 = or if
    tap blk norm-weight-ptr to wr-wptr
  else
    0 to wr-wptr
  then

  \ 1. Capture graph=0 ground-truth activation
  s" metal-use-graph-off" opt-run
  0 wr-add-idx !  0 ffn-call-cnt !  1 wr-mode !
  tap 0 = if ['] wrap-ffn-hook s" q35-ffn-act-hook" dyn-xt defer! then
  tap 1 = tap 2 = or tap 4 = or tap 5 = or if ['] wrap-vec-add s" op-vec-add" dyn-xt defer! then
  tap 3 = tap 6 = or tap 7 = or if ['] wrap-rmsnorm s" op-rmsnorm" dyn-xt defer! then
  run-one
  clear-wrappers

  \ 2. Capture graph=0 ground-truth intervened logits
  0 wr-add-idx !  0 ffn-call-cnt !  2 wr-mode !
  tap 0 = if ['] wrap-ffn-hook s" q35-ffn-act-hook" dyn-xt defer! then
  tap 1 = tap 2 = or tap 4 = or tap 5 = or if ['] wrap-vec-add s" op-vec-add" dyn-xt defer! then
  tap 3 = tap 6 = or tap 7 = or if ['] wrap-rmsnorm s" op-rmsnorm" dyn-xt defer! then
  run-one
  s" cgen-logits-buf" dyn-call0 l-int-ref nv 4 * move
  clear-wrappers

  \ 3. Targeted observation on graph=2
  s" metal-use-graph-layer" opt-run
  ctx tap blk 0 s" gx-obs-enable-tap" dyn-xt execute
  run-one
  fb-last-gpu-sync-waits to w-obs
  s" cgen-logits-buf" dyn-call0 l-obs nv 4 * move
  ref-act nelem diff-obs-f32 to obs-d
  l-base l-obs nv diff-u32 to obs-ld
  ctx s" gx-obs-disable" dyn-xt execute

  \ 4. Targeted intervention on graph=2
  wr-val f@ ctx tap blk 0 elem op s" gx-int-set-tap" dyn-xt execute
  run-one
  fb-last-gpu-sync-waits to w-int
  s" cgen-logits-buf" dyn-call0 l-int-gx nv 4 * move
  l-base l-int-gx nv diff-u32 to int-eff
  l-int-ref l-int-gx nv diff-u32 to int-vs-ref
  ctx s" gx-int-clear" dyn-xt execute

  \ 5. Restore clean baseline on graph=2
  run-one
  fb-last-gpu-sync-waits to res-w
  s" cgen-logits-buf" dyn-call0 l-tmp nv 4 * move
  l-base l-tmp nv diff-u32 to res-d

  cr ." TAP name=" na nu type
  ."  tap=" tap .
  ." blk=" blk .
  ." nelem=" nelem .
  ." waits_base=" w-base .
  ." waits_obs=" w-obs .
  ." waits_int=" w-int .
  ." waits_res=" res-w .
  ." obs_diffs=" obs-d .
  ." obs_logit_diffs=" obs-ld .
  ." int_effect_diffs=" int-eff .
  ." int_vs_ref_diffs=" int-vs-ref .
  ." resume_diffs=" res-d .
  cr ;

: main ( -- )
  { | ma mu nw tblk ffn-leg-d lay-leg-d sig-before sig-after-set sig-after-clr }
  s" AI_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" AI_WORKERS" getenv dup 0> if s>number? 2drop else 2drop 8 then to nw
  s" AI_BLK" getenv dup 0> if s>number? 2drop else 2drop 5 then to tblk

  ma mu 128 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  1 fb-set-batch-size
  fb-sampler-greedy

  fb-model-vocab to nv
  s" q35-d-model" dyn-var@ to dm
  s" q35-d-ff" dyn-var@ to ff
  s" q35-n-layer" dyn-var@ to nlay
  s" gx-default-ctx" dyn-call0 to ctx
  s" op-vec-add" dyn-xt defer@ to orig-vec-add
  s" op-rmsnorm" dyn-xt defer@ to orig-rmsnorm

  nv 4 * allocate throw to l-base
  nv 4 * allocate throw to l-g0
  nv 4 * allocate throw to l-obs
  nv 4 * allocate throw to l-int-gx
  nv 4 * allocate throw to l-int-ref
  nv 4 * allocate throw to l-tmp
  dm ff max 4 * allocate throw to ref-act
  dm ff max 4 * allocate throw to int-tmp

  \ Baseline graph=0 vs graph=2
  s" metal-use-graph-off" opt-run
  run-one
  s" cgen-logits-buf" dyn-call0 l-g0 nv 4 * move

  s" metal-use-graph-layer" opt-run
  run-one
  fb-last-gpu-sync-waits to w-base
  s" cgen-logits-buf" dyn-call0 l-base nv 4 * move

  cr ." BASELINE blk=" tblk .
  ." d=" dm .
  ." ff=" ff .
  ." vocab=" nv .
  ." waits_base=" w-base .
  ." base_vs_g0_diffs=" l-g0 l-base nv diff-u32 . cr

  \ Test all 8 taps (varying SET=2, ADD=1, MUL=0 ops)
  1000.0e 0 tblk      3 2 ff s" SWIGLU"      test-tap
     5.0e 1 tblk      3 1 dm s" PRE_RES1"    test-tap
    12.5e 2 tblk      7 2 dm s" POST_RES1"   test-tap
     2.5e 3 tblk      5 0 dm s" POST_NORM"   test-tap
    -3.5e 4 tblk     11 1 dm s" PRE_RES2"    test-tap
     9.0e 5 tblk     13 2 dm s" POST_RES2"   test-tap
     3.0e 6 tblk      9 0 dm s" ATTN_NORM"   test-tap
     4.0e 7 nlay 1-   2 1 dm s" OUTPUT_NORM" test-tap

  \ Legacy hook non-bypass verification on graph=2:
  \ (a) q35-ffn-act-hook
  tblk wr-blk !  3 wr-elem !  2 wr-op !  1000.0e wr-val f!
  s" metal-use-graph-off" opt-run
  0 ffn-call-cnt !  2 wr-mode !
  ['] wrap-ffn-hook s" q35-ffn-act-hook" dyn-xt defer!
  run-one  s" cgen-logits-buf" dyn-call0 l-int-ref nv 4 * move
  s" metal-use-graph-layer" opt-run
  0 ffn-call-cnt !  2 wr-mode !
  run-one  s" cgen-logits-buf" dyn-call0 l-tmp nv 4 * move
  clear-wrappers
  l-int-ref l-tmp nv diff-u32 to ffn-leg-d

  \ (b) q35m-layer-hook
  tblk wr-blk !  13 wr-elem !  2 wr-op !  9.0e wr-val f!
  s" metal-use-graph-off" opt-run
  2 wr-mode !
  ['] wrap-layer-hook s" q35m-layer-hook" dyn-xt defer!
  run-one  s" cgen-logits-buf" dyn-call0 l-int-ref nv 4 * move
  s" metal-use-graph-layer" opt-run
  2 wr-mode !
  run-one  s" cgen-logits-buf" dyn-call0 l-tmp nv 4 * move
  clear-wrappers
  l-int-ref l-tmp nv diff-u32 to lay-leg-d

  \ (c) State signature invalidation on gx-int-set-tap & gx-int-clear
  s" metal-use-graph-layer" opt-run
  run-one
  s" q35m-sig-matches?" dyn-call0 0<> if 1 else 0 then to sig-before
  5.0e ctx 5 tblk 0 13 2 s" gx-int-set-tap" dyn-xt execute
  s" q35m-sig-matches?" dyn-call0 0<> if 1 else 0 then to sig-after-set
  run-one
  ctx s" gx-int-clear" dyn-xt execute
  s" q35m-sig-matches?" dyn-call0 0<> if 1 else 0 then to sig-after-clr

  cr ." HOOKS_SIG ffn_leg_g2_vs_g0=" ffn-leg-d .
  ." layer_leg_g2_vs_g0=" lay-leg-d .
  ." sig_before=" sig-before .
  ." sig_after_set=" sig-after-set .
  ." sig_after_clr=" sig-after-clr . cr

  fb-close
  ." LIVE_BUFS_CLOSED=" s" fbm-live-buffer-count" dyn-call0 .
  ." LIVE_GRPS_CLOSED=" s" fbm-live-group-count" dyn-call0 .
  ." DEPTH=" depth .
  ." FDEPTH=" fdepth . cr

  l-base free throw l-g0 free throw l-obs free throw
  l-int-gx free throw l-int-ref free throw l-tmp free throw
  ref-act free throw int-tmp free throw ;

main bye
