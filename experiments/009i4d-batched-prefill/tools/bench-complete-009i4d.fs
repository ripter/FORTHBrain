\ Experiment 009I.4D Milestone D — Complete-Model Sequential vs Batched Prefill Benchmark.
\ Env vars:
\   FB_BENCH_KIND     : qwen08b | qwen27b | smollm2
\   FB_BENCH_PATH     : optional model path override
\   FB_BENCH_WORKERS  : worker count
\   FB_BENCH_CAP      : context capacity (default 320)
\   FB_BENCH_WORKLOAD : len8 | w2_13 | len32 | w3_55 | len128 | len256
\   FB_BENCH_GEN      : generated tokens per pass (default 8)
\   FB_BENCH_REPS     : timed repetitions per batch size (default 3)
\   FB_BENCH_BATCHES  : comma-separated batch sizes, e.g. "1,2,4,8,16" or "8"
\   FB_DUMP_HIDDEN    : optional binary output path (for single-batch run)
\   FB_DUMP_LOGITS    : optional binary output path (for single-batch run)

require ../../../forthbrain.fs

: env-or ( a u da du -- a2 u2 )
  { da du } getenv dup 0= if 2drop da du then ;

: env-int-or ( a u dflt -- n )
  { dflt } getenv dup 0= if 2drop dflt exit then
  0 0 2swap >number nip 0= if d>s else 2drop dflt then ;

: kind$ ( -- a u ) s" FB_BENCH_KIND" s" qwen08b" env-or ;
: work$ ( -- a u ) s" FB_BENCH_WORKLOAD" s" len32" env-or ;
: batches$ ( -- a u ) s" FB_BENCH_BATCHES" s" 1,2,4,8,16" env-or ;

: default-path$ ( -- a u )
  kind$ s" smollm2" str= if
    s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" exit
  then
  kind$ s" qwen27b" str= if
    s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" exit
  then
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" ;

: model-path$ ( -- a u ) s" FB_BENCH_PATH" default-path$ env-or ;
: default-workers ( -- n )
  kind$ s" qwen27b" str= if 10 exit then
  kind$ s" qwen08b" str= if 8 exit then
  1 ;

: write-bin ( addr bytes path-a path-u -- )
  w/o create-file throw >r
  r@ write-file throw
  r> close-file throw ;

Create p-ids 512 cells allot
Variable p-len 0 p-len !

: set-w2-13 ( -- )
  13 p-len !
  248045 p-ids  0 cells + !  846    p-ids  1 cells + !  198    p-ids  2 cells + !
  12675  p-ids  3 cells + !  248046 p-ids  4 cells + !  198    p-ids  5 cells + !
  248045 p-ids  6 cells + !  74455  p-ids  7 cells + !  198    p-ids  8 cells + !
  248068 p-ids  9 cells + !  271    p-ids 10 cells + !  248069 p-ids 11 cells + !
  271    p-ids 12 cells + ! ;

: set-w3-55 ( -- )
  55 p-len !
  248045 p-ids  0 cells + !  8678   p-ids  1 cells + !  198    p-ids  2 cells + !
  18844  p-ids  3 cells + !  10926  p-ids  4 cells + !  9522   p-ids  5 cells + !
  321    p-ids  6 cells + !  57879  p-ids  7 cells + !  13     p-ids  8 cells + !
  248046 p-ids  9 cells + !  198    p-ids 10 cells + !  248045 p-ids 11 cells + !
  846    p-ids 12 cells + !  198    p-ids 13 cells + !  814    p-ids 14 cells + !
  20139  p-ids 15 cells + !  303    p-ids 16 cells + !  2250   p-ids 17 cells + !
  2716   p-ids 18 cells + !  16916  p-ids 19 cells + !  3387   p-ids 20 cells + !
  3069   p-ids 21 cells + !  41275  p-ids 22 cells + !  4779   p-ids 23 cells + !
  32288  p-ids 24 cells + !  2485   p-ids 25 cells + !  82     p-ids 26 cells + !
  211342 p-ids 27 cells + !  45157  p-ids 28 cells + !  3349   p-ids 29 cells + !
  3992   p-ids 30 cells + !  1558   p-ids 31 cells + !  3817   p-ids 32 cells + !
  9191   p-ids 33 cells + !  383    p-ids 34 cells + !  13540  p-ids 35 cells + !
  11     p-ids 36 cells + !  321    p-ids 37 cells + !  30982  p-ids 38 cells + !
  829    p-ids 39 cells + !  7320   p-ids 40 cells + !  494    p-ids 41 cells + !
  3074   p-ids 42 cells + !  33686  p-ids 43 cells + !  16401  p-ids 44 cells + !
  13     p-ids 45 cells + !  248046 p-ids 46 cells + !  198    p-ids 47 cells + !
  248045 p-ids 48 cells + !  74455  p-ids 49 cells + !  198    p-ids 50 cells + !
  248068 p-ids 51 cells + !  271    p-ids 52 cells + !  248069 p-ids 53 cells + !
  271    p-ids 54 cells + ! ;

: fill-synth-prompt ( n -- )
  dup p-len !
  kind$ s" smollm2" str= if
    0 ?do
      i 8 mod case
        0 of 1 endof  1 of 450 endof  2 of 3437 endof  3 of 310 endof
        4 of 278 endof  5 of 1904 endof  6 of 338 endof  29889
      endcase p-ids i cells + !
    loop
  else
    0 ?do
      i 8 mod case
        0 of 760 endof   1 of 3841 endof  2 of 13477 endof 3 of 2614 endof
        4 of 315 endof   5 of 279 endof   6 of 1614 endof  374
      endcase p-ids i cells + !
    loop
  then ;

: prepare-workload ( -- )
  work$ s" w2_13"  str= if set-w2-13 exit then
  work$ s" w3_55"  str= if set-w3-55 exit then
  work$ s" len8"   str= if 8   fill-synth-prompt exit then
  work$ s" len32"  str= if 32  fill-synth-prompt exit then
  work$ s" len128" str= if 128 fill-synth-prompt exit then
  work$ s" len256" str= if 256 fill-synth-prompt exit then
  32 fill-synth-prompt ;

: run-one-batch ( bsz ngen reps -- )
  { bsz ngen reps }
  bsz fb-set-batch-size
  \ 1 warmup pass for this batch size (also allocates lazy batch scratch once)
  p-ids p-len @ 1 fb-generate-tokens drop

  reps 0 ?do
    p-ids p-len @ ngen fb-generate-tokens { ng }
    ." CM_SAMPLE bsz=" bsz 0 .r
    ."  eff=" fb-last-effective-batch 0 .r
    ."  fb=" fb-last-batch-fallback$ type
    ."  rep=" i 0 .r
    ."  np=" fb-last-prompt-tokens 0 .r
    ."  new_np=" fb-last-new-prompt-tokens 0 .r
    ."  prefill_us=" fb-last-prefill-us 0 .r
    ."  ttft_us=" fb-last-ttft-us 0 .r
    ."  decode_us=" fb-last-decode-us 0 .r
    ."  total_us=" fb-last-total-us 0 .r
    ."  ng=" ng 0 .r
    ."  batch_scratch=" fb-batch-scratch-bytes 0 .r
    ."  ids=" ng 0 ?do i 0> if ." ," then i fb-last-token-id 0 .r loop cr
  loop ;

: run-csv-batches ( a u ngen reps -- )
  { a u ngen reps | st val }
  0 to st
  u 0 ?do
    a i + c@ [char] , = if
      0 0 a st + i st - >number 2drop d>s to val
      val ngen reps run-one-batch
      i 1+ to st
    then
  loop
  u st > if
    0 0 a st + u st - >number 2drop d>s to val
    val ngen reps run-one-batch
  then ;

: run-complete-bench ( -- )
  default-workers { nw }
  s" FB_BENCH_WORKERS" nw env-int-or to nw
  s" FB_BENCH_CAP" 320 env-int-or { cap }
  s" FB_BENCH_GEN" 8 env-int-or { ngen }
  s" FB_BENCH_REPS" 3 env-int-or { reps }

  kind$ s" smollm2" str= 0= if
    fb-use-native
    nw fb-set-workers
  else
    nw 1 > if fb-use-native nw fb-set-workers then
  then

  utime drop { t0 }
  kind$ s" qwen27b" str= if
    model-path$ cap fb-open-experimental-27b
  else
    model-path$ cap fb-open
  then
  utime drop t0 - { open-us }

  fb-sampler-greedy
  0 fb-set-stream
  prepare-workload

  ." CM_META kind=" kind$ type
  ."  workload=" work$ type
  ."  workers=" fb-worker-count 0 .r
  ."  cap=" fb-context-capacity 0 .r
  ."  open_us=" open-us 0 .r
  ."  profile=" fb-profile$ type
  ."  model_scratch=" arch-model-scratch-bytes 0 .r
  ."  ctx_bytes=" arch-context-bytes 0 .r
  arch-ops-summary cr
  arch-ops-info

  batches$ ngen reps run-csv-batches

  s" FB_DUMP_HIDDEN" getenv dup 0> if
    { hp hu }
    kind$ s" smollm2" str= if
      s" kv-step-norm" evaluate fb-model-width 4 * hp hu write-bin
    else
      s" q35m-hidden" evaluate hp hu write-bin
    then
  else 2drop then

  s" FB_DUMP_LOGITS" getenv dup 0> if
    { lp lu }
    cgen-logits-buf fb-model-vocab 4 * lp lu write-bin
  else 2drop then

  fb-close
  ." CM_DONE" cr ;

run-complete-bench
bye
