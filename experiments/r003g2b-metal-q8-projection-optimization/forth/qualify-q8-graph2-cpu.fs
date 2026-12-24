\ R003.G.2B — complete-logit comparison of q8opt graph=2 against native CPU
\ R002 on both supported models, including B=1, batched B=8, partial B=7,
\ incremental continuation and edited-history replay.
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

256 constant MAXP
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
0 Value tok-dst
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
  0 cmp-diffs ! 0 cmp-nonfin ! 0e cmp-maxabs f! 0e cmp-maxrel f!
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

: diff-toks ( n -- diffs )
  { n | df } 0 to df
  n 0 ?do tok-ref i cells + @ tok-tst i cells + @ <> if df 1+ to df then loop df ;

: emit-case ( name-a name-u ngen -- )
  { na nu ngen }
  cr ." G2CASE name=" na nu type ."  "
  ." diffs=" cmp-diffs @ .
  ." max_abs=" cmp-maxabs f@ f.
  ." max_scaled_rel=" cmp-maxrel f@ f.
  ." nonfin=" cmp-nonfin @ .
  ." ngen=" ngen .
  ." tok_diffs=" cmp-tok-diffs @ . cr ;

: run-native { bsz np maxn buf -- ngen }
  fb-use-native
  10 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  bsz fb-set-batch-size
  fb-reset
  buf to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf np maxn fb-generate-tokens
  ['] tok-noop fb-set-token-hook ;

: run-g2 { bsz np maxn buf -- ngen }
  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-q8opt" opt-run
  s" metal-use-graph-layer" opt-run
  s" metal-use-bf16-auto" opt-run
  bsz fb-set-batch-size
  fb-reset
  buf to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf np maxn fb-generate-tokens
  ['] tok-noop fb-set-token-hook ;

: compare-g2-cpu { lbl-a lbl-u bsz np maxn | n0 n1 }
  bsz np maxn tok-ref run-native to n0
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  bsz np maxn tok-tst run-g2 to n1
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  logits-ref logits-tst nv diff-vec
  n0 n1 min diff-toks cmp-tok-diffs !
  lbl-a lbl-u n1 emit-case ;

 : g2-incremental { useincremental -- }
  { | n0 n1 nref reused t2len }
  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-q8opt" opt-run
  s" metal-use-graph-layer" opt-run
  s" metal-use-bf16-auto" opt-run
  fb-sampler-greedy
  32 fb-set-batch-size
  fb-reset
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  prompt-buf 17 3 fb-generate-tokens to n0
  ['] tok-noop fb-set-token-hook
  17 n0 + 5 + to t2len
  17 0 ?do prompt-buf i cells + @ prompt-t2 i cells + ! loop
  n0 0 ?do tok-tst i cells + @ prompt-t2 17 i + cells + ! loop
  5 0 ?do 800 i + prompt-t2 17 n0 + i + cells + ! loop
  tok-tst to tok-dst
  ['] tok-recorder fb-set-token-hook
  useincremental if
    prompt-t2 t2len 3 fb-generate-tokens-incremental to n1
  else
    prompt-edit 17 3 fb-generate-tokens-incremental to n1
  then
  ['] tok-noop fb-set-token-hook
  fb-last-reused-tokens to reused
  cr ." G2INCINC reused=" reused . ." reason=" fb-last-replay-reason$ type ."  ngen=" n1 . cr
  s" cgen-logits-buf" dyn-call0 logits-tst nv 4 * move
  fb-reset
  tok-ref to tok-dst
  ['] tok-recorder fb-set-token-hook
  useincremental if
    prompt-t2 t2len 3 fb-generate-tokens to nref
  else
    prompt-edit 17 3 fb-generate-tokens to nref
  then
  ['] tok-noop fb-set-token-hook
  s" cgen-logits-buf" dyn-call0 logits-ref nv 4 * move
  logits-ref logits-tst nv diff-vec
  n1 nref min diff-toks cmp-tok-diffs !
  s" g2_inc" n1 emit-case ;

: main ( -- )
  { | ma mu nw }
  init-prompts
  s" G4_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then to mu to ma
  s" G4_WORKERS" 10 env-u to nw
  ma mu 512 fb-load
  nw fb-set-workers
  fb-model-vocab to nv
  nv 4 * allocate throw to logits-ref
  nv 4 * allocate throw to logits-tst
  fb-sampler-greedy
  cr ." G2CPU_START vocab=" nv . cr
  s" g2_b1_p17_cpu" 1 17 4 compare-g2-cpu
  s" g2_b8_p17_cpu" 8 17 4 compare-g2-cpu
  s" g2_b7_partial_p55_cpu" 7 55 2 compare-g2-cpu
  s" g2_b32_p55_cpu" 32 55 2 compare-g2-cpu
  true g2-incremental
  false g2-incremental
  ." G2CPU_LIVE_BUFS=" s" fbm-live-buffer-count" dyn-call0 .
  ."  LIVE_GRPS=" s" fbm-live-group-count" dyn-call0 . cr
  fb-close
  ." G2CPU_CLOSED_BUFS=" s" fbm-live-buffer-count" dyn-call0 .
  ."  LIVE_GRPS=" s" fbm-live-group-count" dyn-call0 .
  ."  DEPTH=" depth . ."  FDEPTH=" fdepth . cr
  logits-ref free throw logits-tst free throw
  ." G2CPU_DONE" cr ;

main bye
