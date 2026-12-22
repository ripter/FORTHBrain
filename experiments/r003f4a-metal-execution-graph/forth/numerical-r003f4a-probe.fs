\ R003.F.4A Q1 — Comprehensive Numerical Qualification Probe
\ Compares graph=1 vs graph=0 vs native CPU R002 with full 248,320-element
\ logit bit-exactness, max_abs, non-finite counts, generated token equality,
\ and FFN intermediate (swiglu) bit-exactness.
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt )
  find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: set-ffn-hook ( xt -- ) s" q35-ffn-act-hook" dyn-xt defer! ;

128 constant MAXP
Create prompt-buf MAXP cells allot
Create prompt-edit MAXP cells allot
Create prompt-t2 MAXP cells allot
Create tok-ref MAXP cells allot
Create tok-tst MAXP cells allot

: init-prompts ( -- )
  MAXP 0 ?do
    760 i 37 * + 5000 mod 100 + prompt-buf i cells + !
    760 i 37 * + 5000 mod 100 + prompt-edit i cells + !
    760 i 37 * + 5000 mod 100 + prompt-t2 i cells + !
  loop
  \ Edit token 10 for prefix-mismatch check
  999 prompt-edit 10 cells + ! ;

0 Value nv
0 Value logits-ref
0 Value logits-tst
0 Value logits-cpu
0 Value obs-cpu
Variable cmp-diffs
Variable cmp-nonfin
FVariable cmp-maxabs
Variable cmp-tok-diffs
Variable hook-target-blk
Variable hook-target-pos
Variable hook-cur-blk
Variable hook-cur-pos
Variable hook-cap-len
Variable hook-cap-on
0 Value hook-cap-buf
\ Track generated tokens into active buffer
0 Value tok-dst
: tok-noop ( tok idx -- stop? ) 2drop false ;

: tok-recorder ( tok idx -- stop? )
  dup MAXP < if
    cells tok-dst + !
  else 2drop then
  false ;

\ Helper to capture swiglu from CPU/graph=0 via q35-ffn-act-hook
\ Wait: q35-ffn-act-hook doesn't pass blk/pos, so we trigger on the Nth call
\ where N = target-blk (for B=1, single prefill token at pos=0).
Variable hook-call-cnt
: hook-capture-nth ( addr n -- )
  { addr n }
  hook-cap-on @ if
    hook-call-cnt @ hook-target-blk @ = if
      addr hook-cap-buf n 4 * move
      n hook-cap-len !
    then
    1 hook-call-cnt +!
  then ;

: diff-vec ( a b n -- )
  { a b n | ua ub }
  0 cmp-diffs !
  0 cmp-nonfin !
  0e cmp-maxabs f!
  n 0 ?do
    a i 4 * + l@ to ua
    b i 4 * + l@ to ub
    ua ub <> if 1 cmp-diffs +! then
    a i 4 * + sf@ { F: ra }
    b i 4 * + sf@ { F: rb }
    ra ra f<> rb rb f<> or if 1 cmp-nonfin +! then
    ra rb f- fabs { F: df }
    df cmp-maxabs f@ f> if df cmp-maxabs f! then
  loop ;

: diff-toks ( n -- diffs )
  { n | df } 0 to df
  n 0 ?do
    tok-ref i cells + @ tok-tst i cells + @ <> if df 1+ to df then
  loop df ;

: emit-case ( name-a name-u ngen extra-a extra-u -- )
  { na nu ngen ea eu }
  cr ." CASE name=" na nu type ."  "
  ." diffs=" cmp-diffs @ .
  ." max_abs=" cmp-maxabs f@ f.
  ." nonfin=" cmp-nonfin @ .
  ." ngen=" ngen .
  ." tok_diffs=" cmp-tok-diffs @ .
  ea eu type
  cr ;

: set-bf16 ( mode-id -- )
  dup 0 = if drop s" metal-use-bf16-off"    opt-run exit then
  dup 1 = if drop s" metal-use-bf16-auto"   opt-run exit then
  dup 3 = if drop s" metal-use-bf16-strict" opt-run exit then
  drop ;

: run-one { mode-id gflag bsz np maxn buf -- ngen }
  gflag if s" metal-use-graph-on" opt-run else s" metal-use-graph-off" opt-run then
  mode-id set-bf16
  bsz fb-set-batch-size
  fb-reset
  buf to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf np maxn fb-generate-tokens
  ['] tok-noop fb-set-token-hook ;

: check-batch-case { lbl-a lbl-u mode-id bsz np maxn -- }
  { | n0 n1 }
  mode-id 0 bsz np maxn tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  mode-id 1 bsz np maxn tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  lbl-a lbl-u n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case ;

: check-vs-cpu { lbl-a lbl-u mode-id nw bsz np maxn -- }
  { | n0 n1 }
  \ Native CPU R002 reference
  s" metal-use-graph-off" opt-run
  fb-use-native
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  bsz fb-set-batch-size
  fb-reset
  tok-ref to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf np maxn fb-generate-tokens to n0
  ['] tok-noop fb-set-token-hook
  s" cgen-logits-buf" dyn-call0 logits-cpu nv 4 * move

  \ Metal graph=1
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  mode-id 1 bsz np maxn tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-cpu logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  lbl-a lbl-u n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case ;

: check-seeded { mode-id -- }
  { | n0 n1 }
  32 fb-set-batch-size
  40 0.8e 0.95e fb-sampler-prob
  123456789 fb-seed
  mode-id 0 32 17 5 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  123456789 fb-seed
  mode-id 1 32 17 5 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" seeded_p17_g5" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case
  fb-sampler-greedy ;

: check-inc-and-edit-clean { mode-id -- }
  { | n0 n1 reused-inc reused-edit t2len }
  32 fb-set-batch-size
  fb-sampler-greedy

  \ Turn 1 on graph=1: 17 prompt + 4 generated
  s" metal-use-graph-on" opt-run
  mode-id set-bf16
  fb-reset
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf 17 4 fb-generate-tokens to n0
  ['] tok-noop fb-set-token-hook
  17 0 ?do prompt-buf i cells + @ prompt-t2 i cells + ! loop
  n0 0 ?do tok-tst i cells + @ prompt-t2 17 i + cells + ! loop
  5 0 ?do 800 i + prompt-t2 17 n0 + i + cells + ! loop
  17 n0 + 5 + to t2len

  \ Incremental turn 2 (graph=1)
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-t2 t2len 3 fb-generate-tokens-incremental to n1
  ['] tok-noop fb-set-token-hook
  fb-last-reused-tokens to reused-inc
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move

  \ Fresh replay turn 2 (graph=0)
  s" metal-use-graph-off" opt-run
  mode-id set-bf16
  fb-reset
  tok-ref to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-t2 t2len 3 fb-generate-tokens to n0
  ['] tok-noop fb-set-token-hook
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move

  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  cr ." CASE name=inc_vs_fresh_g0 diffs=" cmp-diffs @ .
  ." max_abs=" cmp-maxabs f@ f.
  ." nonfin=" cmp-nonfin @ .
  ." ngen=" n1 .
  ." tok_diffs=" cmp-tok-diffs @ .
  ." reused=" reused-inc .
  cr

  \ Edited-history replay (graph=1): seed with prompt-buf[0..16], then call incremental with prompt-edit[0..16]
  s" metal-use-graph-on" opt-run
  mode-id set-bf16
  fb-reset
  prompt-buf 17 2 fb-generate-tokens drop
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-edit 17 3 fb-generate-tokens-incremental to n1
  ['] tok-noop fb-set-token-hook
  fb-last-reused-tokens to reused-edit
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move

  \ Fresh replay of prompt-edit (graph=0)
  s" metal-use-graph-off" opt-run
  fb-reset
  tok-ref to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-edit 17 3 fb-generate-tokens to n0
  ['] tok-noop fb-set-token-hook
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move

  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  cr ." CASE name=edited_history diffs=" cmp-diffs @ .
  ." max_abs=" cmp-maxabs f@ f.
  ." nonfin=" cmp-nonfin @ .
  ." ngen=" n1 .
  ." tok_diffs=" cmp-tok-diffs @ .
  ." reused=" reused-edit .
  ." full_replay=" fb-last-full-replay? .
  cr ;

: check-intermediate-swiglu { target-blk -- }
  { | ctx ff ndiffs }
  s" q35-d-ff" dyn-var@ to ff
  ff 4 * allocate throw to hook-cap-buf
  target-blk hook-target-blk !
  0 hook-call-cnt !
  1 hook-cap-on !
  ['] hook-capture-nth set-ffn-hook
  s" metal-use-graph-off" opt-run
  s" metal-use-bf16-auto" opt-run
  fb-reset
  prompt-buf 1 1 fb-generate-tokens drop
  0 hook-cap-on !
  ['] 2drop set-ffn-hook

  \ Capture same (blk, pos=0) via gx-obs on graph=1
  s" gx-default-ctx" dyn-call0 to ctx
  ctx target-blk 0 s" gx-obs-enable" dyn-xt execute
  s" metal-use-graph-on" opt-run
  fb-reset
  prompt-buf 1 1 fb-generate-tokens drop
  ctx s" gx-obs-disable" dyn-xt execute

  0 to ndiffs
  ff 0 ?do
    ctx i s" gx-obs@" dyn-xt execute
    hook-cap-buf i 4 * + sf@
    f<> if ndiffs 1+ to ndiffs then
  loop
  cr ." CASE name=swiglu_obs_blk" target-blk .
  ." ff=" ff .
  ." diffs=" ndiffs .
  ." obs_len=" ctx s" gx-obs-count" dyn-xt execute .
  cr
  hook-cap-buf free throw ;

: check-mode-switches { nw is27b? -- }
  { | n0 n1 }
  32 fb-set-batch-size
  fb-sampler-greedy
  \ graph=1 baseline
  1 1 32 17 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  \ switch graph=1 -> graph=0 -> native -> portable -> metal(graph=1)
  0 1 32 17 3 tok-tst run-one drop
  fb-use-native
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  fb-reset prompt-buf 17 3 fb-generate-tokens drop
  fb-use-portable
  is27b? 0= if fb-reset prompt-buf 1 1 fb-generate-tokens drop then
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  1 1 32 17 3 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" mode_switch_roundtrip" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case ;

: check-overflow-recovery { ma mu nw -- }
  { | caught n0 n1 }
  fb-close
  ma mu 16 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-on" opt-run
  s" metal-use-bf16-auto" opt-run
  16 fb-set-batch-size
  fb-sampler-greedy
  \ Deliberately trigger overflow: 12 prompt + 8 max_new = 19 > 16
  prompt-buf 12 8 ['] fb-generate-tokens catch ?dup if
    >r 2drop drop 1 to caught r> drop
  else drop 0 to caught then
  \ Now recover cleanly with valid request on graph=1 vs graph=0
  1 1 16 8 3 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  1 0 16 8 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  cr ." CASE name=overflow_recovery caught=" caught .
  ." diffs=" cmp-diffs @ .
  ." max_abs=" cmp-maxabs f@ f.
  ." nonfin=" cmp-nonfin @ .
  ." ngen=" n1 .
  ." tok_diffs=" cmp-tok-diffs @ .
  cr ;

: main ( -- )
  { | ma mu nw is27b? }
  init-prompts
  s" NQ_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" NQ_WORKERS" getenv dup 0> if s>number? 2drop else 2drop 8 then to nw
  s" NQ_IS27B" getenv dup 0> if s>number? 2drop else 2drop 0 then to is27b?

  ma mu 256 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  fb-sampler-greedy
  fb-model-vocab to nv
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst
  nv 4 * allocate throw to logits-cpu

  ." NQ_START model=" ma mu type ."  vocab=" nv . cr

  \ Batch sizes B=1,2,4,8,16,32 (auto)
  s" auto_b1"  1  1  1 4 check-batch-case
  s" auto_b2"  1  2  2 3 check-batch-case
  s" auto_b4"  1  4  4 3 check-batch-case
  s" auto_b8"  1  8  8 3 check-batch-case
  s" auto_b16" 1 16 16 3 check-batch-case
  s" auto_b32" 1 32 32 3 check-batch-case

  \ Partial final batches
  s" auto_p17_b8"  1  8 17 4 check-batch-case
  s" auto_p55_b32" 1 32 55 5 check-batch-case

  \ Strict & off BF16 policies
  s" off_p55_b32"    0 32 55 5 check-batch-case
  is27b? if
    s" strict_b1"      3  1  1 4 check-batch-case
    s" strict_p17_b8"  3  8 17 4 check-batch-case
    s" strict_p55_b32" 3 32 55 5 check-batch-case
  then

  \ Direct vs native CPU R002
  s" vs_cpu_auto_p17_b8"   1 nw  8 17 4 check-vs-cpu
  s" vs_cpu_auto_p55_b32"  1 nw 32 55 4 check-vs-cpu
  is27b? if
    s" vs_cpu_strict_p17_b8" 3 nw 8 17 4 check-vs-cpu
  then

  \ Seeded sampling
  1 check-seeded

  \ Incremental continuation vs fresh replay & edited-history replay
  1 check-inc-and-edit-clean

  \ Bit-exact FFN intermediate (swiglu) capture
  0 check-intermediate-swiglu
  is27b? if 63 check-intermediate-swiglu else 22 check-intermediate-swiglu then

  \ Backend & mode switch round-trip
  nw is27b? check-mode-switches

  \ Context overflow recovery (reloads with ctx=16)
  ma mu nw check-overflow-recovery

  ." NQ_LIVE_BUFS_OPEN=" s" fbm-live-buffer-count" dyn-call0 .
  ." NQ_LIVE_GRPS_OPEN=" s" fbm-live-group-count" dyn-call0 . cr
  fb-close
  ." NQ_LIVE_BUFS_CLOSED=" s" fbm-live-buffer-count" dyn-call0 .
  ." NQ_LIVE_GRPS_CLOSED=" s" fbm-live-group-count" dyn-call0 . cr
  logits-ref free throw
  logits-tst free throw
  logits-cpu free throw
  ." NQ_DONE" cr ;

main bye
