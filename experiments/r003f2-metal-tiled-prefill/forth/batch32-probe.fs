\ R003.F.2 Section 8 — Standalone B=32 whole-model feasibility probe.
\ Does NOT alter production MT-MAX-QUALIFIED-BATCH (16).
\ Temporarily raises kernel-contract-q8 max-b to 32 and Metal scratch caps
\ to 1 MiB / 8 MiB inside this probe process only.

require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: preload-r003f2-metal ( -- )
  s" metal-backend-active" find-name 0<> if exit then
  s" experiments/r003f2-metal-tiled-prefill/forth/metal-backend.fs" arch-source-abs included ;

Create b-ids 2048 cells allot
: load-ids ( pa pu -- n )
  slurp-file { buf len | i n ch val in-num }
  0 to i  0 to n  0 to val  0 to in-num
  begin i len < while
    buf i + c@ to ch
    ch [char] 0 >= ch [char] 9 <= and if
      val 10 * ch [char] 0 - + to val  1 to in-num
    else
      in-num if val b-ids n cells + !  n 1+ to n  0 to val  0 to in-num then
    then
    i 1+ to i
  repeat
  in-num if val b-ids n cells + !  n 1+ to n then
  buf free throw  n ;

0 Value lbuf
: dump-l ( pa pu -- )
  { pa pu | fd }
  lbuf s" q35m-logits" find-name name>interpret execute
  pa pu w/o create-file throw to fd
  lbuf fb-model-vocab 4 * fd write-file throw
  fd close-file throw ;

: main ( -- )
  s" B32_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" B32_IDS" s" " env-s { ia iu }
  s" B32_OUT" s" " env-s { oa ou }
  s" B32_BATCH" 32 env-u { bs }
  s" B32_WORKERS" 10 env-u { nw }
  s" B32_TAG" s" probe" env-s { ta tu }

  ia iu load-ids { np }
  0 fb-set-stream
  fb-sampler-greedy
  preload-r003f2-metal
  fb-use-metal
  nw fb-set-workers
  ma mu 4096 fb-load
  s" forthbrain-parallel-r002-gemm" find-name ?dup if nw swap name>interpret execute then
  s" forthbrain-elem-on" find-name ?dup if name>interpret execute then
  s" mt-overlay-q8" find-name ?dup if name>interpret execute then
  s" metal-use-opt" find-name ?dup if name>interpret execute then

  bs 16 > if
    1048576 s" mt-ensure-input"  find-name name>interpret execute
    8388608 s" mt-ensure-output" find-name name>interpret execute
    bs kernel-contract-q8 contract-max-b !
  then
  bs fb-set-batch-size
  1 fb-set-state-reuse
  fb-model-vocab 4 * allocate throw to lbuf

  \ Warmup
  fb-reset
  b-ids np 1 fb-generate-tokens drop

  \ Measured prefill + 1 token
  fb-reset
  s" metal-stats-reset" find-name name>interpret execute
  b-ids np 1 fb-generate-tokens drop
  ou 0> if oa ou dump-l then

  ." B32ROW tag=" ta tu type
  ."  batch_cfg=" bs 0 .r
  ."  eff_batch=" fb-last-effective-batch 0 .r
  ."  fb=" fb-last-batch-fallback$ type
  ."  np=" np 0 .r
  ."  prefill_us=" fb-last-prefill-us 0 .r
  ."  gpu_exec_us=" fb-last-gpu-execution-us 0 .r
  ."  gpu_wait_us=" fb-last-gpu-wait-us 0 .r
  ."  gpu_cmds=" fb-last-gpu-cmd-buffers 0 .r
  ."  gpu_waits=" fb-last-gpu-sync-waits 0 .r
  ."  gpu_gemm=" fb-last-gpu-gemm-calls 0 .r
  ."  gpu_gemv=" fb-last-gpu-gemv-calls 0 .r
  ."  batch_scratch=" fb-batch-scratch-bytes 0 .r
  ."  mt_in_cap=" s" mt-input-cap" find-name name>interpret execute 0 .r
  ."  mt_out_cap=" s" mt-output-cap" find-name name>interpret execute 0 .r
  ."  top1=" lbuf fb-model-vocab op-select-token 0 .r cr

  \ Check incremental reuse on identical replay at B=bs
  b-ids np 1 fb-generate-tokens-incremental drop
  ." B32INC tag=" ta tu type
  ."  reused=" fb-last-reused-tokens 0 .r
  ."  new=" fb-last-new-prompt-tokens 0 .r
  ."  reason=" fb-last-replay-reason$ type cr

  lbuf free throw
  fb-close
  ." B32DONE live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
