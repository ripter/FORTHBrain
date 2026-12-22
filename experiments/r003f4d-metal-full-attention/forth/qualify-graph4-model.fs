\ R003.F.4D — whole-model graph=4 numerical qualification (0.8B + 27B).
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt )
  find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

512 constant MAXP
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
0 Value kv-layer-bytes
0 Value kv-half
0 Value kv-ref
0 Value kv-tst
Variable kv-diffk
Variable kv-diffv
Variable kv-pos-diff
Variable kv-len-ref
Variable kv-len-tst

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
  dup 3 = if drop s" metal-use-graph-rec" opt-run exit then
  drop s" metal-use-graph-full" opt-run ;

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
  1 4 bsz np maxn tok-tst run-one to n1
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

: kv-layer-bytes-calc ( -- n ) s" q35-kv-layer-bytes" dyn-call0 ;
: copy-kv-to ( dst -- )
  { dst | half }
  s" q35-n-full" dyn-var@ kv-layer-bytes-calc * to half
  s" q35-k-base" dyn-call0 dst half move
  s" q35-v-base" dyn-call0 dst half + half move ;
: cmp-kv-layer ( ref tst -- diffs )
  { ra ta | total len slotbytes nfull layerb off }
  s" q35-kv-len" dyn-call0 to len
  s" q35-kv-dim" dyn-var@ len * 4 * to slotbytes
  s" q35-n-full" dyn-var@ to nfull
  kv-layer-bytes-calc to layerb
  0 to total
  nfull 0 ?do
    i layerb * to off
    ra off + ta off + slotbytes 4 / diff32 total + to total
    ra layerb + off + ta layerb + off + slotbytes 4 / diff32 total + to total
  loop
  total ;

: compare-state-model ( lbl-a lbl-u bsz np maxn -- )
  { lbl-a lbl-u bsz np maxn | h1 h2 d1 d2 dk dv dp nlenr nlent }
  1 3 bsz np maxn tok-ref run-one drop
  ctx s" q35r-conv-base" dyn-call0 s" q35r-rec-base" dyn-call0 s" gx-rec-download-to-cpu" dyn-xt execute
  s" q35r-conv-base" dyn-call0 conv-ref conv-bytes move
  s" q35r-rec-base" dyn-call0 rec-ref rec-bytes move
  kv-ref copy-kv-to
  s" q35-kv-len" dyn-call0 to nlenr
  1 4 bsz np maxn tok-tst run-one drop
  s" mt4-kv-sync-all" opt-run
  ctx s" q35r-conv-base" dyn-call0 s" q35r-rec-base" dyn-call0 s" gx-rec-download-to-cpu" dyn-xt execute
  s" q35r-conv-base" dyn-call0 conv-gpu conv-bytes move
  s" q35r-rec-base" dyn-call0 rec-gpu rec-bytes move
  kv-tst copy-kv-to
  s" q35-kv-len" dyn-call0 to nlent
  conv-ref conv-gpu conv-bytes 4 / diff32 to d1
  rec-ref  rec-gpu  rec-bytes 4 /  diff32 to d2
  conv-ref conv-bytes fnv-state to h1
  rec-ref  rec-bytes  fnv-state to h2
  kv-ref kv-tst cmp-kv-layer to dk
  cr ." STATE name=" lbl-a lbl-u type
  ."  conv_bytes=" conv-bytes . ." conv_diffs=" d1 .
  ." rec_bytes=" rec-bytes . ." rec_diffs=" d2 .
  ." conv_digest=" h1 . ." rec_digest=" h2 .
  ." kv_len_ref=" nlenr . ." kv_len_tst=" nlent .
  ." kv_layer_bytes=" kv-layer-bytes-calc . ." kv_diffs=" dk .
  ." kv_pos_last=" s" q35-pos-base" dyn-call0 nlent 1- cells + @ .
  ." kv_state_digest=" kv-ref s" q35-n-full" dyn-var@ kv-layer-bytes-calc * 2 * fnv-state .
  cr ;
: check-seeded ( -- )
  { | n0 n1 }
  32 fb-set-batch-size
  40 0.8e 0.95e fb-sampler-prob
  123456789 fb-seed
  1 2 32 17 5 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  123456789 fb-seed
  1 4 32 17 5 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" seeded_p17_g4" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case
  fb-sampler-greedy ;

: check-inc-edit ( -- )
  { | n0 n1 reused-inc reused-edit t2len }
  32 fb-set-batch-size
  fb-sampler-greedy
  1 4 32 17 4 tok-tst run-one to n0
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
  s" inc_g4_vs_fresh_g0" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  ." reused=" reused-inc .
  emit-case

  1 4 32 17 2 tok-tst run-one drop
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
  s" edited_history_g4" n1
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
  \ graph 4 -> 3 -> 2 -> 1 -> 0 -> 4 cycle, each full replay resets state
  1 4 32 17 2 tok-tst run-one drop
  1 3 32 17 2 tok-tst run-one drop
  1 2 32 17 2 tok-tst run-one drop
  1 1 32 17 2 tok-tst run-one drop
  1 0 32 17 2 tok-tst run-one drop
  1 4 32 17 3 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" graph_switch_roundtrip_g4" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case

  \ backend transition: native CPU -> graph4
  fb-use-native
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  fb-reset prompt-buf 17 2 fb-generate-tokens drop
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-full" opt-run
  s" metal-use-bf16-auto" opt-run
  1 4 32 17 3 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" backend_roundtrip_g4" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case

  \ graph4 -> graph3 incremental without reset (must replay, not consume stale state)
  1 4 32 17 2 tok-tst run-one drop
  1 3 32 17 3 tok-tst run-one drop
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  ." replay_g4g3=" fb-last-full-replay? .
  1 3 32 17 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n0 min diff-toks cmp-tok-diffs !
  s" trans_g4_to_g3" n0 s" ngen_eq=1" emit-case

  \ graph3 -> graph4 incremental without reset
  1 3 32 17 2 tok-tst run-one drop
  1 4 32 17 3 tok-tst run-one drop
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  ." replay_g3g4=" fb-last-full-replay? .
  1 4 32 17 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n0 min diff-toks cmp-tok-diffs !
  s" trans_g3_to_g4" n0 s" ngen_eq=1" emit-case ;
: check-overflow ( ma mu nw -- )
  { ma mu nw | caught n0 n1 }
  fb-close
  ma mu 16 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-full" opt-run
  s" metal-use-bf16-auto" opt-run
  16 fb-set-batch-size
  fb-sampler-greedy
  prompt-buf 12 8 ['] fb-generate-tokens catch ?dup if
    >r 2drop drop 1 to caught r> drop
  else drop 0 to caught then
  1 4 16 8 3 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  1 0 16 8 3 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" overflow_recovery_g4" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  ." caught=" caught .
  emit-case ;

: emit-accounting ( name-a name-u -- )
  { na nu }
  cr ." ACCOUNTING name=" na nu type
  ."  graph=" fb-gpu-graph-mode$ type
  ."  kv_cap=" s" g4-default-cap" dyn-call0 0 .r
  ."  kv_len=" s" g4-default-len" dyn-call0 0 .r
  ."  kv_alloc_b=" s" mt4-stat-kv-allocated-bytes" dyn-call0 0 .r
  ."  kv_populated_b=" s" mt4-stat-kv-populated-bytes" dyn-call0 0 .r
  ."  kv_scratch_b=" s" mt4-stat-scratch-allocated-bytes" dyn-call0 0 .r
  ."  kv_writes=" s" mt4-kv-writes" dyn-var@ 0 .r
  ."  kv_uploads=" s" mt4-kv-uploads" dyn-var@ 0 .r
  ."  kv_downloads=" s" mt4-kv-downloads" dyn-var@ 0 .r
  ."  kv_reset_b=" s" mt4-kv-reset-bytes" dyn-var@ 0 .r
  ."  attn_blocks=" s" mt4-attn-blocks" dyn-var@ 0 .r
  ."  attn_batch_blocks=" s" mt4-attn-batch-blocks" dyn-var@ 0 .r
  ."  attn_fallbacks=" s" mt4-attn-fallbacks" dyn-var@ 0 .r
  ."  rope_build_us=" s" mt4-rope-build-us" dyn-var@ 0 .r cr ;

: main ( -- )
  { | ma mu nw is27b? n0 n1 }
  init-prompts
  s" G4_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" G4_WORKERS" getenv dup 0> if s>number? 2drop else 2drop 8 then to nw
  s" G4_IS27B" getenv dup 0> if s>number? 2drop else 2drop 0 then to is27b?

  ma mu 512 fb-load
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
  s" q35-kv-layer-bytes" dyn-call0 s" q35-n-full" dyn-var@ * 2 * allocate throw to kv-ref
  s" q35-kv-layer-bytes" dyn-call0 s" q35-n-full" dyn-var@ * 2 * allocate throw to kv-tst

  cr ." NQ_START model=" ma mu type ."  vocab=" nv . ." graph_mode=" fb-gpu-graph-mode$ type cr
  \ graph=4 vs graph=3 on both models (complete 248,320-logit vectors)
  s" g4_vs_g3_b1"     1 3 4 1  1 4 compare-modes
  s" g4_vs_g3_p17_b8" 1 3 4 8 17 4 compare-modes
  is27b? 0= if
    s" g4_vs_g3_b32" 1 3 4 32 32 3 compare-modes
  then
  s" g4_vs_g3_p55_b32" 1 3 4 32 55 5 compare-modes
  is27b? if
    s" g4_vs_g3_strict_p17_b8" 3 3 4 8 17 4 compare-modes
  then
  \ graph=4 vs graph=0 on one case
  s" g4_vs_g0_p17_b8" 1 0 4 8 17 4 compare-modes
  \ graph=4 vs native CPU R002
  s" g4_vs_cpu_p17_b8" nw 8 17 4 check-vs-cpu
  \ complete persistent KV/recurrent/conv state comparison
  s" p17_b8_t4" 8 17 4 compare-state-model
  is27b? 0= if
    s" long08b_p400_b32" 1 3 4 32 400 2 compare-modes
    s" long08b_accounting" emit-accounting
    s" long08b_state_p120_b32" 32 120 2 compare-state-model
    s" long08b_state_accounting" emit-accounting
  else
    s" long27b_p166_b32" 1 3 4 32 166 1 compare-modes
    s" long27b_accounting" emit-accounting
  then
  \ seeded sampling
  check-seeded
  \ incremental continuation and edited history
  check-inc-edit
  \ repeated identical prompt + unrelated conversation isolation
  fb-sampler-greedy
  1 4 32 17 3 tok-ref run-one drop
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  fb-reset
  1 4 32 17 3 tok-tst run-one drop
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  s" repeated_p17_g4" 3 s" ngen_eq=1" emit-case
  \ unrelated conversation B (different tokens) then back to A fresh
  is27b? if 1 4 32 60 2 tok-tst run-one drop else 1 4 32 300 2 tok-tst run-one drop then
  1 4 32 17 3 tok-tst run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  s" unrelated_isolation_g4" n0 s" ngen_eq=1" emit-case
  \ graph / backend mode transitions
  nw check-transitions
  \ persistent-state digests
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
  kv-ref free throw kv-tst free throw
  ." NQ_DONE" cr ;
main bye
