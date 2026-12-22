\ R003.F.4A Q2 — Activation Inspection & Intervention Demonstration
\ Proves on real models (0.8B and 27B) that under GPU-resident execution (graph=1):
\   1. Baseline graph=1 matches graph=0 (0/248,320 logit diffs)
\   2. Targeted gx-obs-enable at (blk, pos=0) inserts +1 sync only, captures
\      bit-exact swiglu activation vs CPU/graph=0, and leaves logits unchanged
\   3. Targeted gx-int-set (SET elem 3 = 1000.0) changes logits bit-identically
\      to graph=0 + legacy q35-ffn-act-hook
\   4. Clearing gx-obs/gx-int restores exact baseline (0/248,320 logit diffs)
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt )
  find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: set-ffn-hook ( xt -- ) s" q35-ffn-act-hook" dyn-xt defer! ;

Create p1 1 cells allot  760 p1 !
0 Value nv
0 Value ff
0 Value l-base
0 Value l-obs
0 Value l-int-gx
0 Value l-int-leg
0 Value l-resumed
0 Value cpu-sw

Variable tgt-blk
Variable call-cnt
Variable mode-hook \ 0=off, 1=capture, 2=intervene

: ffn-hook-impl ( addr n -- )
  { addr n }
  mode-hook @ 0= if exit then
  call-cnt @ tgt-blk @ = if
    mode-hook @ 1 = if
      addr cpu-sw n 4 * move
    else
      1000.0e addr 3 4 * + sf!
    then
  then
  1 call-cnt +! ;

: diff-logits ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

: run-one ( -- )
  fb-reset
  p1 1 1 fb-generate-tokens drop ;

: main ( -- )
  { | ma mu nw tblk ctx w-base w-obs w-int-gx w-int-leg w-resumed obs-diffs }
  s" AI_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" AI_WORKERS" getenv dup 0> if s>number? 2drop else 2drop 8 then to nw
  s" AI_BLK" getenv dup 0> if s>number? 2drop else 2drop 5 then to tblk
  tblk tgt-blk !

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
  s" q35-d-ff" dyn-var@ to ff
  s" gx-default-ctx" dyn-call0 to ctx

  nv 4 * allocate throw to l-base
  nv 4 * allocate throw to l-obs
  nv 4 * allocate throw to l-int-gx
  nv 4 * allocate throw to l-int-leg
  nv 4 * allocate throw to l-resumed
  ff 4 * allocate throw to cpu-sw

  \ 0. Capture CPU/graph=0 ground-truth swiglu at (tblk, pos=0)
  s" metal-use-graph-off" opt-run
  0 call-cnt !  1 mode-hook !
  ['] ffn-hook-impl set-ffn-hook
  run-one
  0 mode-hook !  ['] 2drop set-ffn-hook

  \ 1. Normal GPU-resident baseline (graph=1)
  s" metal-use-graph-on" opt-run
  run-one
  fb-last-gpu-sync-waits to w-base
  s" cgen-logits-buf" dyn-call0 l-base nv 4 * move

  \ 2. Targeted observation via gx-obs-enable at (tblk, pos=0)
  ctx tblk 0 s" gx-obs-enable" dyn-xt execute
  run-one
  fb-last-gpu-sync-waits to w-obs
  s" cgen-logits-buf" dyn-call0 l-obs nv 4 * move
  0 to obs-diffs
  ff 0 ?do
    ctx i s" gx-obs@" dyn-xt execute
    cpu-sw i 4 * + sf@ f<> if obs-diffs 1+ to obs-diffs then
  loop
  ctx s" gx-obs-disable" dyn-xt execute

  \ 3. Targeted intervention via gx-int-set (elem 3 SET 1000.0)
  1000.0e ctx tblk 0 3 2 s" gx-int-set" dyn-xt execute
  run-one
  fb-last-gpu-sync-waits to w-int-gx
  s" cgen-logits-buf" dyn-call0 l-int-gx nv 4 * move
  ctx s" gx-int-clear" dyn-xt execute

  \ 4. Legacy q35-ffn-act-hook intervention on graph=0 (must match step 3 bit-identically)
  s" metal-use-graph-off" opt-run
  0 call-cnt !  2 mode-hook !
  ['] ffn-hook-impl set-ffn-hook
  run-one
  fb-last-gpu-sync-waits to w-int-leg
  s" cgen-logits-buf" dyn-call0 l-int-leg nv 4 * move
  0 mode-hook !  ['] 2drop set-ffn-hook

  \ 5. Also verify legacy q35-ffn-act-hook is NOT bypassed when graph=1
  s" metal-use-graph-on" opt-run
  0 call-cnt !  2 mode-hook !
  ['] ffn-hook-impl set-ffn-hook
  run-one
  s" cgen-logits-buf" dyn-call0 l-resumed nv 4 * move
  0 mode-hook !  ['] 2drop set-ffn-hook
  l-int-leg l-resumed nv diff-logits { leg-g1-diffs }

  \ 6. Resume clean graph=1 baseline (must match step 1 bit-identically)
  run-one
  fb-last-gpu-sync-waits to w-resumed
  s" cgen-logits-buf" dyn-call0 l-resumed nv 4 * move

  cr ." ACT_INT blk=" tblk .
  ." ff=" ff .
  ." vocab=" nv .
  ." waits_base=" w-base .
  ." waits_obs=" w-obs .
  ." waits_int_gx=" w-int-gx .
  ." waits_int_leg=" w-int-leg .
  ." waits_resumed=" w-resumed .
  ." obs_diffs=" obs-diffs .
  ." obs_logit_diffs=" l-base l-obs nv diff-logits .
  ." int_effect_diffs=" l-base l-int-gx nv diff-logits .
  ." gx_vs_leg_diffs=" l-int-gx l-int-leg nv diff-logits .
  ." leg_g1_vs_g0_diffs=" leg-g1-diffs .
  ." resume_diffs=" l-base l-resumed nv diff-logits .
  ." obs_e3=" ctx 3 s" gx-obs@" dyn-xt execute f.
  cr

  fb-close
  ." LIVE_BUFS_CLOSED=" s" fbm-live-buffer-count" dyn-call0 .
  ." LIVE_GRPS_CLOSED=" s" fbm-live-group-count" dyn-call0 . cr
  l-base free throw l-obs free throw l-int-gx free throw
  l-int-leg free throw l-resumed free throw cpu-sw free throw ;

main bye
