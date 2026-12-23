\ R003.G.1 — Verify diagnostic profiling instrumentation preserves graph
\ topology, batching, state-reuse signatures, and complete-logit output.
\ Compares profiling OFF vs ON (timeline + CPU timers + per-kernel counters)
\ on a fresh process, both supported models and graphs=4/2.
\ Requires the diagnostic profile bridge in FORTHBRAIN_LIBDIR.
require ../../../forthbrain.fs
require profile-kernels.fs

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-var@ ( a u -- val ) dyn-xt execute @ ;
: dyn-var! ( val a u -- ) dyn-xt execute ! ;
: dyn-call0 ( a u -- val ) dyn-xt execute ;
: dyn-call1 ( x a u -- ) dyn-xt execute ;
: env-s ( a u da du -- a u ) { a u da du } a u getenv dup 0= if 2drop da du then ;
: env-u ( a u def -- n ) { a u def } a u getenv dup 0= if 2drop def exit then 0 0 2swap >number nip 0= if d>s else 2drop def then ;

256 constant MAXP
Create p40 MAXP cells allot
Variable p40-len 40 p40-len !
: init-p40 ( -- ) MAXP 0 ?do 760 i 37 * + 5000 mod 100 + p40 i cells + ! loop ;
: load-prompt-file ( pa pu -- )
  { pa pu | fa fn pos ch val ind }
  0 p40-len !
  pa pu slurp-file to fn to fa
  0 to pos  0 to val  0 to ind
  begin pos fn < while
    fa pos + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if
      val 10 * ch [char] 0 - + to val 1 to ind
    else
      ind if p40-len @ MAXP < if val p40 p40-len @ cells + ! 1 p40-len +! then 0 to val 0 to ind then
    then
    pos 1+ to pos
  repeat
  ind if p40-len @ MAXP < if val p40 p40-len @ cells + ! 1 p40-len +! then then
  fa free throw ;
: tok-noop ( tok idx -- stop? ) 2drop false ;

0 Value logits0
0 Value logits1
Create toks0 MAXP cells allot
Create toks1 MAXP cells allot

: tok-rec0 ( tok idx -- stop? ) { tok idx } idx 0>= idx MAXP < and if tok toks0 idx cells + ! then false ;
: tok-rec1 ( tok idx -- stop? ) { tok idx } idx 0>= idx MAXP < and if tok toks1 idx cells + ! then false ;

: diff-logits ( a b n -- nd )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

: diff-toks ( n -- nd )
  { n | nd } 0 to nd
  n 0 ?do toks0 i cells + @ toks1 i cells + @ <> if nd 1+ to nd then loop nd ;

: setup ( -- )
  { | ma mu nw grp }
  s" PV_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s to mu to ma
  s" PV_WORKERS" 10 env-u to nw
  s" PV_GRAPH" 4 env-u to grp
  ma mu 4096 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  grp 2 = if s" metal-use-graph-layer" opt-run else s" metal-use-graph-full" opt-run then
  32 fb-set-batch-size
  0 fb-set-stream
  fb-sampler-greedy ;

: main ( -- )
  { | nv npt mn t0 w0 w1 eid0 eid1 req0 req1 compat0 compat1 cb0 cb1 dp0 dp1 gb0 gb1 gr0 gr1 eb0 eb1 logd tokd n0 n1 }
  init-p40
  s" PV_PROMPT_FILE" s" " env-s { pa pu }
  pu 0> if pa pu load-prompt-file then
  setup
  fb-model-vocab to nv
  s" PV_PROMPT_N" 40 env-u to npt
  npt p40-len @ > if p40-len @ to npt then
  s" PV_MAX_NEW" 4 env-u to mn
  nv 4 * allocate throw to logits0
  nv 4 * allocate throw to logits1

  \ Warmup with profiling never enabled.
  p40 8 2 fb-generate-tokens drop
  fb-reset
  s" fbm-prof-count" dyn-call0 0= s" timeline profiler must be inactive after warmup" must
  kprof-count 0= s" kernel profiler must be inactive after warmup" must

  \ Profiling OFF
  fb-reset
  s" metal-stats-reset" opt-run
  0 s" mt-prof-on" dyn-var!
  0 s" fbm-prof-set-enabled" dyn-call1
  0 s" q35-prof-on" dyn-var!
  0 s" q35r-prof-on" dyn-var!
  0 kprof-enable
  s" q35m-ops-batch-compatible?" dyn-call0 to compat0
  s" mt-exec-id" dyn-call0 to eid0
  s" mt-reuse-qualified?" dyn-call0 to req0
  ['] tok-rec0 fb-set-token-hook
  utime drop to t0
  p40 npt mn fb-generate-tokens to n0
  utime drop t0 - to w0
  ['] tok-noop fb-set-token-hook
  fb-last-effective-batch to eb0
  fb-last-gpu-cmd-buffers to cb0
  fb-last-gpu-dispatches to dp0
  fb-last-gpu-graph-barriers to gb0
  fb-last-gpu-graph-chains to gr0
  s" cgen-logits-buf" dyn-call0 logits0 nv 4 * move

  \ Profiling ON
  fb-reset
  s" metal-stats-reset" opt-run
  s" fbm-prof-reset" opt-run
  s" q35-prof-reset" opt-run
  s" q35r-prof-reset" opt-run
  kprof-reset
  1 s" mt-prof-on" dyn-var!
  1 s" fbm-prof-set-enabled" dyn-call1
  1 s" q35-prof-on" dyn-var!
  1 s" q35r-prof-on" dyn-var!
  1 kprof-enable
  s" q35m-ops-batch-compatible?" dyn-call0 to compat1
  s" mt-exec-id" dyn-call0 to eid1
  s" mt-reuse-qualified?" dyn-call0 to req1
  ['] tok-rec1 fb-set-token-hook
  utime drop to t0
  p40 npt mn fb-generate-tokens to n1
  utime drop t0 - to w1
  ['] tok-noop fb-set-token-hook
  fb-last-effective-batch to eb1
  fb-last-gpu-cmd-buffers to cb1
  fb-last-gpu-dispatches to dp1
  fb-last-gpu-graph-barriers to gb1
  fb-last-gpu-graph-chains to gr1
  0 kprof-enable
  0 s" mt-prof-on" dyn-var!
  0 s" fbm-prof-set-enabled" dyn-call1
  0 s" q35-prof-on" dyn-var!
  0 s" q35r-prof-on" dyn-var!
  s" cgen-logits-buf" dyn-call0 logits1 nv 4 * move
  logits0 logits1 nv diff-logits to logd
  n1 diff-toks to tokd

  compat0 compat1 = s" batch compatibility unchanged" must
  compat1 s" batch compatible must remain true" must
  eid0 eid1 = s" exec-id unchanged" must
  req0 req1 = s" reuse-qualified unchanged" must
  eb0 eb1 = s" effective batch unchanged" must
  eb1 32 = s" effective batch must remain 32" must
  cb0 cb1 = s" cmd_bufs unchanged" must
  dp0 dp1 = s" dispatches unchanged" must
  gb0 gb1 = s" barriers unchanged" must
  gr0 gr1 = s" graph chains unchanged" must
  n0 n1 = s" generated token count unchanged" must
  tokd 0= s" generated token sequence identical" must
  logd 0= s" complete logits bit-identical" must
  kprof-count 0> s" kernel counters recorded when enabled" must

  cr ." PROF_VERIFY_PASS model=" fb-model-config$ type
  ."  graph=" fb-gpu-graph-mode$ type
  ."  prompt_n=" fb-last-prompt-tokens 0 .r
  ."  gen_n=" n1 0 .r
  ."  compat_eq=1 exec_id_eq=1 reuse_eq=1 eff_b=" eb1 0 .r
  ."  cmd_bufs=" cb1 0 .r
  ."  dispatches=" dp1 0 .r
  ."  barriers=" gb1 0 .r
  ."  chains=" gr1 0 .r
  ."  logit_diffs=" logd 0 .r
  ."  token_diffs=" tokd 0 .r
  ."  wall_off_us=" w0 0 .r
  ."  wall_on_us=" w1 0 .r
  ."  prof_recs=" s" fbm-prof-count" dyn-call0 0 .r
  ."  kprof_entries=" kprof-count 0 .r
  ."  live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr

  logits0 free throw logits1 free throw
  fb-close
  ." DONE live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
