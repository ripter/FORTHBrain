\ R003.G.2A — whole-model direct comparison of the original and optimized
\ strict graph=4 V accumulation, selector-switch state-signature rules, and
\ complete logits/KV/recurrent/conv state equality.
\ Model path/context controlled by G4_MODEL; workers by G4_WORKERS; is27B by
\ G4_IS27B. Uses the production integration loaded by forthbrain.fs.
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: use-vsum-inc ( -- ) s" metal-use-vsum-incumbent" opt-run ;
: use-vsum-opt ( -- ) s" metal-use-vsum-optimized" opt-run ;

512 constant MAXP
Create prompt-buf MAXP cells allot
Create prompt-t2 MAXP cells allot
Create tok-ref MAXP cells allot
Create tok-tst MAXP cells allot

: init-prompts ( -- )
  MAXP 0 ?do
    760 i 37 * + 5000 mod 100 + prompt-buf i cells + !
    760 i 37 * + 5000 mod 100 + prompt-t2 i cells + !
  loop ;

0 Value nv
0 Value dm
0 Value logits-ref
0 Value logits-tst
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
Variable cmp-diffs
Variable cmp-nonfin
FVariable cmp-maxabs
FVariable cmp-maxrel
Variable cmp-tok-diffs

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
  dup 3 = if drop s" metal-use-graph-rec"   opt-run exit then
  drop s" metal-use-graph-full" opt-run ;

Variable run-opt-before Variable run-opt-after
Variable run-inc-before Variable run-inc-after
Variable run-fb-before  Variable run-fb-after

: set-selector ( useopt -- )
  if use-vsum-opt else use-vsum-inc then ;

: run-one { useopt bsz np maxn buf -- ngen }
  set-selector
  4 set-graph
  bsz fb-set-batch-size
  fb-reset
  buf to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf np maxn fb-generate-tokens
  ['] tok-noop fb-set-token-hook ;

: compare-selectors { lbl-a lbl-u bsz np maxn | n0 n1 dr_opt dr_inc dr_fb dt_opt dt_inc dt_fb }
  s" fb-g4-vsum-opt-calls" dyn-call0 run-opt-before !
  s" fb-g4-vsum-inc-calls" dyn-call0 run-inc-before !
  s" fb-g4-vsum-fallbacks" dyn-call0 run-fb-before !
  false 4 bsz np maxn tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  s" fb-g4-vsum-opt-calls" dyn-call0 run-opt-before @ - to dr_opt
  s" fb-g4-vsum-inc-calls" dyn-call0 run-inc-before @ - to dr_inc
  s" fb-g4-vsum-fallbacks" dyn-call0 run-fb-before @ - to dr_fb
  s" fb-g4-vsum-opt-calls" dyn-call0 run-opt-before !
  s" fb-g4-vsum-inc-calls" dyn-call0 run-inc-before !
  s" fb-g4-vsum-fallbacks" dyn-call0 run-fb-before !
  true 4 bsz np maxn tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  s" fb-g4-vsum-opt-calls" dyn-call0 run-opt-before @ - to dt_opt
  s" fb-g4-vsum-inc-calls" dyn-call0 run-inc-before @ - to dt_inc
  s" fb-g4-vsum-fallbacks" dyn-call0 run-fb-before @ - to dt_fb
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  lbl-a lbl-u n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case
  ." VSUM_USE name=" lbl-a lbl-u type
  ."  ref_inc_calls=" dr_inc .
  ."  ref_opt_calls=" dr_opt .
  ."  ref_fallbacks=" dr_fb .
  ."  tst_inc_calls=" dt_inc .
  ."  tst_opt_calls=" dt_opt .
  ."  tst_fallbacks=" dt_fb . cr ;

: compare-selectors-seeded ( -- )
  { | n0 n1 dr_opt dr_inc dr_fb dt_opt dt_inc dt_fb }
  32 fb-set-batch-size
  40 0.8e 0.95e fb-sampler-prob
  123456789 fb-seed
  s" fb-g4-vsum-opt-calls" dyn-call0 run-opt-before !
  s" fb-g4-vsum-inc-calls" dyn-call0 run-inc-before !
  s" fb-g4-vsum-fallbacks" dyn-call0 run-fb-before !
  false 4 32 17 5 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  s" fb-g4-vsum-opt-calls" dyn-call0 run-opt-before @ - to dr_opt
  s" fb-g4-vsum-inc-calls" dyn-call0 run-inc-before @ - to dr_inc
  s" fb-g4-vsum-fallbacks" dyn-call0 run-fb-before @ - to dr_fb
  s" fb-g4-vsum-opt-calls" dyn-call0 run-opt-before !
  s" fb-g4-vsum-inc-calls" dyn-call0 run-inc-before !
  s" fb-g4-vsum-fallbacks" dyn-call0 run-fb-before !
  123456789 fb-seed
  true 4 32 17 5 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  s" fb-g4-vsum-opt-calls" dyn-call0 run-opt-before @ - to dt_opt
  s" fb-g4-vsum-inc-calls" dyn-call0 run-inc-before @ - to dt_inc
  s" fb-g4-vsum-fallbacks" dyn-call0 run-fb-before @ - to dt_fb
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  s" seeded_selectors" n1
  n0 n1 = if s" ngen_eq=1" else s" ngen_eq=0" then
  emit-case
  ." VSUM_USE name=seeded_selectors"
  ."  ref_inc_calls=" dr_inc .
  ."  ref_opt_calls=" dr_opt .
  ."  ref_fallbacks=" dr_fb .
  ."  tst_inc_calls=" dt_inc .
  ."  tst_opt_calls=" dt_opt .
  ."  tst_fallbacks=" dt_fb . cr
  fb-sampler-greedy ;

\ ---- complete persistent state comparison between selectors -----------------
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

: compare-selector-state ( -- )
  { | n0 n1 h1 h2 d1 d2 dk nlenr nlent }
  false 4 8 17 4 tok-ref run-one to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  s" mt4-kv-sync-all" opt-run
  ctx s" q35r-conv-base" dyn-call0 s" q35r-rec-base" dyn-call0 s" gx-rec-download-to-cpu" dyn-xt execute
  s" q35r-conv-base" dyn-call0 conv-ref conv-bytes move
  s" q35r-rec-base" dyn-call0 rec-ref rec-bytes move
  kv-ref copy-kv-to
  s" q35-kv-len" dyn-call0 to nlenr
  true 4 8 17 4 tok-tst run-one to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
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
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  cr ." STATE_SELECTORS conv_bytes=" conv-bytes . ." conv_diffs=" d1 .
  ." rec_bytes=" rec-bytes . ." rec_diffs=" d2 .
  ." conv_digest=" h1 . ." rec_digest=" h2 .
  ." kv_len_ref=" nlenr . ." kv_len_tst=" nlent .
  ." kv_layer_bytes=" kv-layer-bytes-calc . ." kv_diffs=" dk .
  ." logit_diffs=" cmp-diffs @ . ." tok_diffs=" cmp-tok-diffs @ .
  ." kv_state_digest=" kv-ref s" q35-n-full" dyn-var@ kv-layer-bytes-calc * 2 * fnv-state .
  cr ;

\ ---- selector switch must invalidate cached state, not reuse stale state ---
: selector-switch-test ( -- )
  { | n0 n1 nref valid0 valid1 reused0 replay0 t2len }
  fb-sampler-greedy
  32 fb-set-batch-size
  use-vsum-inc
  4 set-graph
  fb-reset
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf 17 3 fb-generate-tokens to n0
  ['] tok-noop fb-set-token-hook
  s" fb-cache-valid?" dyn-call0 0<> to valid0
  17 n0 + 5 + to t2len
  17 0 ?do prompt-buf i cells + @ prompt-t2 i cells + ! loop
  n0 0 ?do tok-tst i cells + @ prompt-t2 17 i + cells + ! loop
  5 0 ?do 800 i + prompt-t2 17 n0 + i + cells + ! loop
  use-vsum-opt
  s" fb-cache-valid?" dyn-call0 0<> to valid1
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-t2 t2len 3 fb-generate-tokens-incremental to n1
  ['] tok-noop fb-set-token-hook
  fb-last-reused-tokens to reused0
  fb-last-full-replay? to replay0
  cr ." SWITCH_INC valid_before=" valid0 . ." valid_after=" valid1 .
  ." reused=" reused0 . ." full_replay=" replay0 .
  ." reason=" fb-last-replay-reason$ type
  ."  ngen=" n1 . cr
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  use-vsum-opt
  4 set-graph
  fb-reset
  tok-ref to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-t2 t2len 3 fb-generate-tokens to nref
  ['] tok-noop fb-set-token-hook
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n1 nref min diff-toks cmp-tok-diffs !
  cr ." SWITCH_INC_DIFF diffs=" cmp-diffs @ .
  ." nonfin=" cmp-nonfin @ . ." tok_diffs=" cmp-tok-diffs @ .
  ." ngen_ref=" nref . cr ;

: main ( -- )
  { | ma mu nw is27b? }
  init-prompts
  s" G4_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" G4_WORKERS" 8 env-u to nw
  s" G4_IS27B" 0 env-u to is27b?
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
  nv 248320 <> if s" unexpected vocabulary size" exception throw then
  s" q35-d-model" dyn-var@ to dm
  s" gx-default-ctx" dyn-call0 to ctx
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst
  s" q35r-n-linear" dyn-var@ s" q35r-conv-layer-bytes" dyn-call0 * to conv-bytes
  s" q35r-n-linear" dyn-var@ s" q35r-rec-layer-bytes" dyn-call0 * to rec-bytes
  conv-bytes allocate throw to conv-ref
  rec-bytes allocate throw to rec-ref
  conv-bytes allocate throw to conv-gpu
  rec-bytes allocate throw to rec-gpu
  s" q35-kv-layer-bytes" dyn-call0 s" q35-n-full" dyn-var@ * 2 * allocate throw to kv-ref
  s" q35-kv-layer-bytes" dyn-call0 s" q35-n-full" dyn-var@ * 2 * allocate throw to kv-tst

  cr ." VSUM_SEL_START model=" ma mu type ."  vocab=" nv . ." graph_mode=" fb-gpu-graph-mode$ type cr
  s" sel_b1_p17_b4"       4 17 4 compare-selectors
  s" sel_batch_b8_p17"    8 17 4 compare-selectors
  s" sel_batch_b32_p55"  32 55 5 compare-selectors
  s" sel_partial_p67_b32" 32 67 3 compare-selectors
  s" sel_seq_b1_p55"      1 55 4 compare-selectors
  is27b? if
    s" sel_long_p166_b32" 32 166 2 compare-selectors
  else
    s" sel_long_p200_b32" 32 200 2 compare-selectors
  then
  compare-selectors-seeded
  compare-selector-state
  selector-switch-test
  ." VSUM_SEL_LIVE_BUFS=" fb-gpu-live-buffers .
  ."  LIVE_GRPS=" fb-gpu-live-groups . cr
  fb-close
  ." VSUM_SEL_CLOSED_BUFS=" fb-gpu-live-buffers .
  ."  LIVE_GRPS=" fb-gpu-live-groups .
  ."  DEPTH=" depth . ."  FDEPTH=" fdepth . cr
  logits-ref free throw logits-tst free throw
  conv-ref free throw rec-ref free throw conv-gpu free throw rec-gpu free throw
  kv-ref free throw kv-tst free throw
  ." VSUM_SEL_DONE" cr ;

main bye
