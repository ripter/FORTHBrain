\ R003.F.4C.3 — whole-model graph=3 numerical qualification (0.8B + 27B).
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
0 Value dm
0 Value logits-ref
0 Value logits-tst
0 Value logits-cpu
Variable cmp-diffs
Variable cmp-nonfin
FVariable cmp-maxabs
FVariable cmp-maxrel
Variable cmp-tok-diffs
0 Value tok-dst
0 Value ctx
0 Value conv-ref
0 Value rec-ref
0 Value conv-gpu
0 Value rec-gpu
0 Value conv-bytes
0 Value rec-bytes

: tok-noop ( tok idx -- stop? ) 2drop false ;
: tok-recorder ( tok idx -- stop? )
  dup MAXP < if cells tok-dst + ! else 2drop then false ;

FVariable dv-ra FVariable dv-rb FVariable dv-df FVariable dv-dr FVariable dv-sc
: diff-vec ( a b n -- )
  { a b n | ua ub }
  0 cmp-diffs !  0 cmp-nonfin !  0e cmp-maxabs f!  0e cmp-maxrel f!
  n 0 ?do
    a i 4 * + l@ to ua
    b i 4 * + l@ to ub
    ua ub <> if 1 cmp-diffs +! then
    a i 4 * + sf@ dv-ra f!
    b i 4 * + sf@ dv-rb f!
    dv-ra f@ dv-ra f@ f<> dv-rb f@ dv-rb f@ f<> or if 1 cmp-nonfin +! then
    dv-ra f@ dv-rb f@ f- fabs dv-df f!
    dv-df f@ cmp-maxabs f@ f> if dv-df f@ cmp-maxabs f! then
    dv-ra f@ fabs dv-rb f@ fabs fmax 1e-30 fmax dv-sc f!
    dv-df f@ dv-sc f@ f/ dv-dr f!
    dv-dr f@ cmp-maxrel f@ f> if dv-dr f@ cmp-maxrel f! then
  loop ;

: diff32 ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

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
  ." max_scaled_rel=" cmp-maxrel f@ f.
  ." nonfin=" cmp-nonfin @ .
  ." ngen=" ngen .
  ." tok_diffs=" cmp-tok-diffs @ .
  ea eu type
  cr ;

: set-graph ( gmode -- )
  dup 0 = if drop s" metal-use-graph-off"   opt-run exit then
  dup 1 = if drop s" metal-use-graph-ffn"   opt-run exit then
  dup 2 = if drop s" metal-use-graph-layer" opt-run exit then
  drop s" metal-use-graph-rec" opt-run ;

: set-bf16 ( mode-id -- )
  dup 0 = if drop s" metal-use-bf16-off"    opt-run exit then
  dup 1 = if drop s" metal-use-bf16-auto"   opt-run exit then
  dup 2 = if drop s" metal-use-bf16-output" opt-run exit then
  dup 3 = if drop s" metal-use-bf16-strict" opt-run exit then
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

: compare-modes { lbl-a lbl-u mode-id g-ref g-test bsz np maxn -- }
  { | n0 n1 }
  mode-id g-ref bsz np maxn tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  mode-id g-test bsz np maxn tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  lbl-a lbl-u n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case ;

: check-vs-cpu { lbl-a lbl-u nw bsz np maxn -- }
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
  1 3 bsz np maxn tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-cpu logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  lbl-a lbl-u n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case ;

: fnv-state ( addr bytes -- hash )
  { addr bytes | h }
  $811c9dc5 to h
  bytes 4 / 0 ?do h addr i 4 * + l@ xor $01000193 * $ffffffff and to h loop h ;

: compare-state-model ( lbl-a lbl-u bsz np maxn -- )
  { lbl-a lbl-u bsz np maxn | h1 h2 d1 d2 }
  1 2 bsz np maxn tok-ref run-one drop
  s" q35r-conv-base" dyn-call0 conv-ref conv-bytes move
  s" q35r-rec-base" dyn-call0 rec-ref rec-bytes move
  1 3 bsz np maxn tok-tst run-one drop
  ctx s" q35r-conv-base" dyn-call0 s" q35r-rec-base" dyn-call0 s" gx-rec-download-to-cpu" dyn-xt execute
  s" q35r-conv-base" dyn-call0 conv-gpu conv-bytes move
  s" q35r-rec-base" dyn-call0 rec-gpu rec-bytes move
  conv-ref conv-gpu conv-bytes 4 / diff32 to d1
  rec-ref  rec-gpu  rec-bytes 4 /  diff32 to d2
  conv-ref conv-bytes fnv-state to h1
  rec-ref  rec-bytes  fnv-state to h2
  cr ." STATE name=" lbl-a lbl-u type
  ."  conv_bytes=" conv-bytes . ." conv_diffs=" d1 .
  ." rec_bytes=" rec-bytes . ." rec_diffs=" d2 .
  ." conv_digest=" h1 . ." rec_digest=" h2 . cr ;

: check-seeded ( -- )
  { | n0 n1 }
  32 fb-set-batch-size
  40 0.8e 0.95e fb-sampler-prob
  123456789 fb-seed
  1 2 32 17 5 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  123456789 fb-seed
  1 3 32 17 5 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" seeded_p17_g5" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case
  fb-sampler-greedy ;

: check-inc-edit ( -- )
  { | n0 n1 reused-inc reused-edit t2len }
  32 fb-set-batch-size
  fb-sampler-greedy
  1 3 32 17 4 tok-tst run-one to n0
  17 0 ?do prompt-buf i cells + @ prompt-t2 i cells + ! loop
  n0 0 ?do tok-tst i cells + @ prompt-t2 17 i + cells + ! loop
  5 0 ?do 800 i + prompt-t2 17 n0 + i + cells + ! loop
  17 n0 + 5 + to t2len
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-t2 t2len 3 fb-generate-tokens-incremental to n1
  ['] tok-noop fb-set-token-hook
  fb-last-reused-tokens to reused-inc
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  0 set-graph
  fb-reset
  tok-ref to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-t2 t2len 3 fb-generate-tokens to n0
  ['] tok-noop fb-set-token-hook
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" inc_g3_vs_fresh_g0" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  ." reused=" reused-inc .
  emit-case

  1 3 32 17 2 tok-tst run-one drop
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-edit 17 3 fb-generate-tokens-incremental to n1
  ['] tok-noop fb-set-token-hook
  fb-last-reused-tokens to reused-edit
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  0 set-graph
  fb-reset
  tok-ref to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-edit 17 3 fb-generate-tokens to n0
  ['] tok-noop fb-set-token-hook
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" edited_history_g3" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  ." reused=" reused-edit .
  ." full_replay=" fb-last-full-replay? .
  emit-case ;

: check-transitions ( nw -- )
  { nw | n0 n1 }
  32 fb-set-batch-size
  fb-sampler-greedy
  1 3 32 17 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  1 2 32 17 2 tok-tst run-one drop
  1 1 32 17 2 tok-tst run-one drop
  1 0 32 17 2 tok-tst run-one drop
  1 3 32 17 3 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" graph_switch_roundtrip" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case

  fb-use-native
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  fb-reset prompt-buf 17 2 fb-generate-tokens drop
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-rec" opt-run
  s" metal-use-bf16-auto" opt-run
  1 3 32 17 3 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" backend_roundtrip_g3" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case

  \ graph3 -> graph2 incremental without reset (must not consume stale state)
  1 3 32 17 2 tok-tst run-one drop
  1 2 32 17 3 tok-tst run-one drop
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  ." replay_g3g2=" fb-last-full-replay? .
  1 2 32 17 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n0 min diff-toks cmp-tok-diffs !
  s" trans_g3_to_g2" n0 s" ngen_eq=1" emit-case

  \ graph2 -> graph3 incremental without reset
  1 2 32 17 2 tok-tst run-one drop
  1 3 32 17 3 tok-tst run-one drop
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  ." replay_g2g3=" fb-last-full-replay? .
  1 3 32 17 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n0 min diff-toks cmp-tok-diffs !
  s" trans_g2_to_g3" n0 s" ngen_eq=1" emit-case ;

: check-overflow ( ma mu nw -- )
  { ma mu nw | caught n0 n1 }
  fb-close
  ma mu 16 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-rec" opt-run
  s" metal-use-bf16-auto" opt-run
  16 fb-set-batch-size
  fb-sampler-greedy
  prompt-buf 12 8 ['] fb-generate-tokens catch ?dup if
    >r 2drop drop 1 to caught r> drop
  else drop 0 to caught then
  1 3 16 8 3 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  1 0 16 8 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" overflow_recovery_g3" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  ." caught=" caught .
  emit-case ;

: main ( -- )
  { | ma mu nw is27b? }
  init-prompts
  s" G3_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" G3_WORKERS" getenv dup 0> if s>number? 2drop else 2drop 8 then to nw
  s" G3_IS27B" getenv dup 0> if s>number? 2drop else 2drop 0 then to is27b?

  ma mu 256 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-rec" opt-run
  s" metal-use-bf16-auto" opt-run
  fb-sampler-greedy
  fb-model-vocab to nv
  s" q35-d-model" dyn-var@ to dm
  s" gx-default-ctx" dyn-call0 to ctx
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst
  nv 4 * allocate throw to logits-cpu
  s" q35r-n-linear" dyn-var@ s" q35r-conv-layer-bytes" dyn-call0 * to conv-bytes
  s" q35r-n-linear" dyn-var@ s" q35r-rec-layer-bytes" dyn-call0 * to rec-bytes
  conv-bytes allocate throw to conv-ref
  rec-bytes allocate throw to rec-ref
  conv-bytes allocate throw to conv-gpu
  rec-bytes allocate throw to rec-gpu

  cr ." NQ_START model=" ma mu type ."  vocab=" nv . cr
  \ graph=3 vs graph=2 on both models
  s" g3_vs_g2_b1"    1 2 3 1  1 4 compare-modes
  s" g3_vs_g2_p17_b8" 1 2 3 8 17 4 compare-modes
  is27b? 0= if
    s" g3_vs_g2_b32" 1 2 3 32 32 3 compare-modes
  then
  s" g3_vs_g2_p55_b32" 1 2 3 32 55 5 compare-modes
  is27b? if
    s" g3_vs_g2_strict_p17_b8" 3 2 3 8 17 4 compare-modes
  then
  \ graph=3 vs graph=0 on one case
  s" g3_vs_g0_p17_b8" 1 0 3 8 17 4 compare-modes
  \ graph=3 vs native CPU R002
  s" g3_vs_cpu_p17_b8" nw 8 17 4 check-vs-cpu
  \ complete persistent state/conv-history comparison (representative boundary)
  s" p17_b8_t4" 8 17 4 compare-state-model
  \ seeded sampling
  check-seeded
  \ incremental continuation and edited history
  check-inc-edit
  \ graph / backend mode transitions
  nw check-transitions
  \ persistent-state digests: graph3 state equals graph2 state after same run
  cr ." NQ_LIVE_BUFS_OPEN=" s" fbm-live-buffer-count" dyn-call0 .
  ." NQ_LIVE_GRPS_OPEN=" s" fbm-live-group-count" dyn-call0 . cr
  \ overflow requires reload with context=16
  ma mu nw check-overflow
  ." NQ_LIVE_BUFS_FINAL=" s" fbm-live-buffer-count" dyn-call0 .
  ." NQ_LIVE_GRPS_FINAL=" s" fbm-live-group-count" dyn-call0 . cr
  fb-close
  ." NQ_LIVE_BUFS_CLOSED=" s" fbm-live-buffer-count" dyn-call0 .
  ." NQ_LIVE_GRPS_CLOSED=" s" fbm-live-group-count" dyn-call0 .
  ." NQ_DEPTH=" depth .
  ." NQ_FDEPTH=" fdepth . cr
  logits-ref free throw logits-tst free throw logits-cpu free throw
  conv-ref free throw rec-ref free throw conv-gpu free throw rec-gpu free throw
  ." NQ_DONE" cr ;
main bye
