\ R003.F.4B Milestone 6 — Verify non-wrapping profiler preserves dispatch,
\ execution signature, batch compatibility, effective batch, reuse, and logits under graph=2.
require ../../../forthbrain.fs

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing dynamic word" exception throw then name>interpret ;
: dyn-var@ ( a u -- val ) dyn-xt execute @ ;
: dyn-var! ( val a u -- ) dyn-xt execute ! ;
: dyn-call0 ( a u -- val ) dyn-xt execute ;
: dyn-call1 ( x a u -- ) dyn-xt execute ;

Create p40 40 cells allot
: init-p40 40 0 ?do 760 i 37 * + 5000 mod 100 + p40 i cells + ! loop ;

0 Value logits0
0 Value logits1

: diff-logits ( a b n -- ndiffs )
  { a b n | nd } 0 to nd
  n 0 ?do
    a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then
  loop nd ;

: main ( -- )
  { | ma mu nv compat0 compat1 eid0 eid1 req0 req1 eb0 eb1 cb0 cb1 dp0 dp1 w0 w1 t0 }
  init-p40
  s" PV_MODEL" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then to mu to ma
  ma mu 512 fb-load
  10 fb-set-workers
  fb-use-metal
  10 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-layer" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-model-vocab to nv
  nv 4 * allocate throw to logits0
  nv 4 * allocate throw to logits1

  \ Warmup
  p40 8 2 fb-generate-tokens drop
  fb-reset

  \ Profiling OFF
  0 s" mt-prof-on" dyn-var!
  0 s" fbm-prof-set-enabled" dyn-call1
  0 s" q35-prof-on" dyn-var!
  0 s" q35r-prof-on" dyn-var!
  s" q35m-ops-batch-compatible?" dyn-call0 to compat0
  s" mt-exec-id" dyn-call0 to eid0
  s" mt-reuse-qualified?" dyn-call0 to req0
  utime drop to t0
  p40 40 4 fb-generate-tokens drop
  utime drop t0 - to w0
  fb-last-effective-batch to eb0
  fb-last-gpu-cmd-buffers to cb0
  fb-last-gpu-dispatches to dp0
  s" cgen-logits-buf" dyn-call0 logits0 nv 4 * move

  \ Profiling ON
  fb-reset
  s" fbm-prof-reset" opt-run
  s" q35-prof-reset" opt-run
  s" q35r-prof-reset" opt-run
  1 s" mt-prof-on" dyn-var!
  1 s" fbm-prof-set-enabled" dyn-call1
  1 s" q35-prof-on" dyn-var!
  1 s" q35r-prof-on" dyn-var!
  s" q35m-ops-batch-compatible?" dyn-call0 to compat1
  s" mt-exec-id" dyn-call0 to eid1
  s" mt-reuse-qualified?" dyn-call0 to req1
  utime drop to t0
  p40 40 4 fb-generate-tokens drop
  utime drop t0 - to w1
  fb-last-effective-batch to eb1
  fb-last-gpu-cmd-buffers to cb1
  fb-last-gpu-dispatches to dp1
  s" cgen-logits-buf" dyn-call0 logits1 nv 4 * move
  0 s" mt-prof-on" dyn-var!
  0 s" fbm-prof-set-enabled" dyn-call1
  0 s" q35-prof-on" dyn-var!
  0 s" q35r-prof-on" dyn-var!

  compat0 compat1 = s" batch compat unchanged" must
  compat1 s" batch compat must be true" must
  eid0 eid1 = s" exec-id unchanged" must
  req0 req1 = s" reuse-qualified unchanged" must
  eb0 eb1 = s" effective batch unchanged" must
  eb1 32 = s" effective batch must be 32" must
  cb0 cb1 = s" cmd_bufs unchanged" must
  dp0 dp1 = s" dispatches unchanged" must
  logits0 logits1 nv diff-logits 0= s" logits must be bit-identical" must

  cr ." PROF_VERIFY_PASS model=" fb-model-config$ type
  ."  gmode=" fb-gpu-graph-mode$ type
  ."  compat=" compat1 if 1 else 0 then 0 .r
  ."  exec_id_eq=1 reuse_eq=1 eff_b=" eb1 0 .r
  ."  cmd_bufs=" cb1 0 .r
  ."  dispatches=" dp1 0 .r
  ."  logit_diffs=0"
  ."  wall_off_us=" w0 0 .r
  ."  wall_on_us=" w1 0 .r
  ."  prof_recs=" s" fbm-prof-count" dyn-call0 0 .r cr

  logits0 free throw  logits1 free throw
  fb-close
  ." DONE live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
