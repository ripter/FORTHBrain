\ R003.F.4B Whole-Model Numerical Qualification Probe (Section 11)
\ Compares graph=2 (connected residuals+RMSNorm) vs graph=1 (4A) vs graph=0 (3B)
\ vs native CPU R002 with full 248,320-element FP32 logit bit-exactness, max_abs,
\ non-finite counts, generated token equality, BF16 mode switching, incremental
\ continuation, edited-history replay, seeded sampling, and overflow recovery.
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt )
  find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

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
  999 prompt-edit 10 cells + ! ;

0 Value nv
0 Value logits-ref
0 Value logits-tst
0 Value logits-cpu
Variable cmp-diffs
Variable cmp-nonfin
FVariable cmp-maxabs
Variable cmp-tok-diffs
0 Value tok-dst
: tok-noop ( tok idx -- stop? ) 2drop false ;

: tok-recorder ( tok idx -- stop? )
  dup MAXP < if cells tok-dst + ! else 2drop then false ;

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
  dup 2 = if drop s" metal-use-bf16-output" opt-run exit then
  dup 3 = if drop s" metal-use-bf16-strict" opt-run exit then
  drop ;

: set-graph ( gmode -- )
  dup 0 = if drop s" metal-use-graph-off"   opt-run exit then
  dup 1 = if drop s" metal-use-graph-ffn"   opt-run exit then
  dup 2 = if drop s" metal-use-graph-layer" opt-run exit then
  drop ;

: run-one { mode-id gmode bsz np maxn buf -- ngen }
  gmode set-graph
  mode-id set-bf16
  bsz fb-set-batch-size
  fb-reset
  buf to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf np maxn fb-generate-tokens
  ['] tok-noop fb-set-token-hook ;

: check-batch-case { lbl-a lbl-u mode-id g-ref bsz np maxn -- }
  { | n0 n1 }
  mode-id g-ref bsz np maxn tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  mode-id 2     bsz np maxn tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  lbl-a lbl-u n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case ;

: check-vs-cpu { lbl-a lbl-u mode-id nw bsz np maxn -- }
  { | n0 n1 }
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

  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  mode-id 2 bsz np maxn tok-tst run-one to n1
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
  mode-id 2 32 17 5 tok-tst run-one to n1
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

  \ Turn 1 on graph=2: 17 prompt + 4 generated
  2 set-graph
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

  \ Incremental turn 2 (graph=2)
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-t2 t2len 3 fb-generate-tokens-incremental to n1
  ['] tok-noop fb-set-token-hook
  fb-last-reused-tokens to reused-inc
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move

  \ Fresh replay turn 2 (graph=0)
  0 set-graph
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

  \ Edited-history replay (graph=2)
  2 set-graph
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
  0 set-graph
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

: check-mode-switches { nw is27b? -- }
  { | n0 n1 }
  32 fb-set-batch-size
  fb-sampler-greedy
  \ graph=2 baseline
  1 2 32 17 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  \ switch graph=2 -> graph=1 -> graph=0 -> bf16 strict -> bf16 off -> native -> portable -> metal(graph=2, auto)
  1 1 32 17 2 tok-tst run-one drop
  1 0 32 17 2 tok-tst run-one drop
  is27b? if 3 2 32 17 2 tok-tst run-one drop then
  0 2 32 17 2 tok-tst run-one drop
  fb-use-native
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  fb-reset prompt-buf 17 2 fb-generate-tokens drop
  fb-use-portable
  is27b? 0= if fb-reset prompt-buf 1 1 fb-generate-tokens drop then
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  1 2 32 17 3 tok-tst run-one to n1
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
  s" metal-use-graph-layer" opt-run
  s" metal-use-bf16-auto" opt-run
  16 fb-set-batch-size
  fb-sampler-greedy
  \ Deliberately trigger overflow: 12 prompt + 8 max_new = 20 > 16
  prompt-buf 12 8 ['] fb-generate-tokens catch ?dup if
    >r 2drop drop 1 to caught r> drop
  else drop 0 to caught then
  \ Recover cleanly on graph=2 vs graph=0
  1 2 16 8 3 tok-tst run-one to n1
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

  cr ." NQ_START model=" ma mu type ."  vocab=" nv . cr

  \ Batch sizes B=1,2,4,8,16,32 (graph=2 vs graph=0, auto)
  s" auto_b1"   1 0  1  1 4 check-batch-case
  s" auto_b2"   1 0  2  2 3 check-batch-case
  s" auto_b4"   1 0  4  4 3 check-batch-case
  s" auto_b8"   1 0  8  8 3 check-batch-case
  s" auto_b16"  1 0 16 16 3 check-batch-case
  s" auto_b32"  1 0 32 32 3 check-batch-case

  \ Partial final batches (graph=2 vs graph=0 and graph=2 vs graph=1)
  s" auto_p17_b8"      1 0  8 17 4 check-batch-case
  s" auto_p55_b32"     1 0 32 55 5 check-batch-case
  s" vs_g1_p55_b32"    1 1 32 55 5 check-batch-case

  \ BF16 policies (off, output, strict)
  s" off_p55_b32"      0 0 32 55 4 check-batch-case
  is27b? if
    s" output_p17_b8"  2 0  8 17 3 check-batch-case
    s" strict_b1"      3 0  1  1 4 check-batch-case
    s" strict_p17_b8"  3 0  8 17 4 check-batch-case
    s" strict_p55_b32" 3 0 32 55 5 check-batch-case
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

  \ Graph / BF16 / backend mode-switch round-trip
  nw is27b? check-mode-switches

  \ Context overflow recovery (reloads with ctx=16)
  ma mu nw check-overflow-recovery

  cr ." NQ_LIVE_BUFS_OPEN=" s" fbm-live-buffer-count" dyn-call0 .
  ." NQ_LIVE_GRPS_OPEN=" s" fbm-live-group-count" dyn-call0 . cr
  fb-close
  ." NQ_LIVE_BUFS_CLOSED=" s" fbm-live-buffer-count" dyn-call0 .
  ." NQ_LIVE_GRPS_CLOSED=" s" fbm-live-group-count" dyn-call0 .
  ." NQ_DEPTH=" depth .
  ." NQ_FDEPTH=" fdepth . cr
  logits-ref free throw
  logits-tst free throw
  logits-cpu free throw
  ." NQ_DONE" cr ;

main bye
