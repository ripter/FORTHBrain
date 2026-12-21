\ R003.F.2 Milestone 3 — Explicit B=1..32 contract qualification test.
\ Validates BOTH Qwen3.5-0.8B and Qwen3.8-27B:
\   1. Complete 248,320-float logits at B=32 vs B=16 and cpu_r002 across
\      partial p17 (17t), multi-chunk partial p55 (32+23), and card185 (5*32+6).
\   2. Incremental continuation & B=16 <-> B=32 switching reuse (reason=none).
\   3. Over-max enforcement: B=33 fails q35m-batch-max-b-ok? (GATE-FAIL-MAX-B)
\      and contract-check-dispatch throws.
\   4. MTL_DEBUG_LAYER=1 direct_close & group_wait fault at B=32 (no leaks).

require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: opt-run ( a u -- )
  find-name ?dup if name>interpret execute then ;

: must ( flag a u -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

Create b-ids 512 cells allot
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

Create p17 32 cells allot
Create p25 32 cells allot
Create p55 64 cells allot
: init-p ( -- )
  248045 p17  0 cells + !  846    p17  1 cells + !  198    p17  2 cells + !
  12675  p17  3 cells + !  248046 p17  4 cells + !  198    p17  5 cells + !
  248045 p17  6 cells + !  872    p17  7 cells + !  198    p17  8 cells + !
  9419   p17  9 cells + !  248046 p17 10 cells + !  198    p17 11 cells + !
  248045 p17 12 cells + !  74455  p17 13 cells + !  198    p17 14 cells + !
  248068 p17 15 cells + !  248069 p17 16 cells + !
  p17 p25 17 cells move
  271   p25 17 cells + !  9707  p25 18 cells + !  0     p25 19 cells + !
  198   p25 20 cells + !  248046 p25 21 cells + ! 198   p25 22 cells + !
  248045 p25 23 cells + ! 872   p25 24 cells + !
  p17 p55 17 cells move
  55 17 ?do 760 i 37 * + 5000 mod 100 + p55 i cells + ! loop ;

0 Value lbuf
Create pbuf 512 allot
: dump-logit ( da du na nu -- )
  { da du na nu | fd }
  da pbuf du move
  [char] / pbuf du + c!
  na pbuf du 1+ + nu move
  s" .f32" pbuf du 1+ nu + + swap move
  lbuf s" q35m-logits" find-name name>interpret execute
  pbuf du 1+ nu + 4 + w/o create-file throw to fd
  lbuf fb-model-vocab 4 * fd write-file throw
  fd close-file throw ;

: setup-metal ( ma mu nw -- )
  { ma mu nw }
  fb-use-metal
  nw fb-set-workers
  ma mu 1024 fb-load
  s" forthbrain-parallel-r002-gemm" find-name ?dup if nw swap name>interpret execute then
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-opt" opt-run
  1 fb-set-state-reuse
  fb-gpu-kernel$ s" opt" str= s" expected opt kernel" must ;

: main ( -- )
  init-p
  s" BQ_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" BQ_MODE" s" qual" env-s { mo-a mo-u }
  s" BQ_DIR" s" build/tmp/r003f2/b32qual" env-s { da du }
  s" BQ_CARD" s" " env-s { ca cu }
  s" BQ_WORKERS" 10 env-u { nw }
  0 fb-set-stream
  fb-sampler-greedy

  mo-a mo-u s" qual" str= if
    ma mu nw setup-metal
    fb-model-vocab 4 * allocate throw to lbuf
    \ Check MT-MAX-QUALIFIED-BATCH = 32 & over-max B=33 enforcement
    kernel-contract-q8 contract-max-b @ 32 = s" max-b != 32" must
    33 q35m-batch-max-b-ok? 0= s" B=33 unexpectedly accepted" must
    contract-gate-fail-code @ GATE-FAIL-MAX-B = s" expected GATE-FAIL-MAX-B for B=33" must
    \ Verify contract-check-dispatch throws on B=33
    kernel-contract-q8 33 64 64 0 ['] contract-check-dispatch catch
    0= if 2drop 2drop drop s" contract-check-dispatch did not throw for B=33" 0 swap must then
    2drop 2drop drop
    ." B32Q_OVERMAX ok=1 max_b=32 b33_rejected=1" cr

    \ Dump B=16 and B=32 logits for p17, p55, and card185
    16 fb-set-batch-size
    fb-reset  p17 17 1 fb-generate-tokens drop  da du s" b16_p17" dump-logit
    fb-reset  p55 55 1 fb-generate-tokens drop  da du s" b16_p55" dump-logit
    cu 0> if
      ca cu load-ids { nc }
      fb-reset  b-ids nc 1 fb-generate-tokens drop  da du s" b16_card" dump-logit
    then

    32 fb-set-batch-size
    fb-reset  p17 17 1 fb-generate-tokens drop  da du s" b32_p17" dump-logit
    ." B32Q_CASE tag=b32_p17 eff=" fb-last-effective-batch 0 .r ."  fb=" fb-last-batch-fallback$ type cr
    fb-reset  p55 55 1 fb-generate-tokens drop  da du s" b32_p55" dump-logit
    ." B32Q_CASE tag=b32_p55 eff=" fb-last-effective-batch 0 .r ."  fb=" fb-last-batch-fallback$ type cr
    cu 0> if
      ca cu load-ids { nc }
      fb-reset  b-ids nc 1 fb-generate-tokens drop  da du s" b32_card" dump-logit
      ." B32Q_CASE tag=b32_card eff=" fb-last-effective-batch 0 .r ."  fb=" fb-last-batch-fallback$ type cr
    then

    \ Incremental reuse: B=32 -> repeat (32) -> ext_p25 (32) -> switch B=16 repeat (16) -> switch B=32 repeat (32)
    fb-reset  p17 17 1 fb-generate-tokens drop
    p17 17 1 fb-generate-tokens-incremental drop  da du s" inc_b32_repeat" dump-logit
    ." B32Q_INC tag=b32_repeat reused=" fb-last-reused-tokens 0 .r ."  reason=" fb-last-replay-reason$ type cr
    p25 25 1 fb-generate-tokens-incremental drop  da du s" inc_b32_ext25" dump-logit
    ." B32Q_INC tag=b32_ext25 reused=" fb-last-reused-tokens 0 .r ."  reason=" fb-last-replay-reason$ type cr
    16 fb-set-batch-size
    p25 25 1 fb-generate-tokens-incremental drop  da du s" inc_b32_to_b16" dump-logit
    ." B32Q_INC tag=b32_to_b16 reused=" fb-last-reused-tokens 0 .r ."  reason=" fb-last-replay-reason$ type cr
    32 fb-set-batch-size
    p25 25 1 fb-generate-tokens-incremental drop  da du s" inc_b16_to_b32" dump-logit
    ." B32Q_INC tag=b16_to_b32 reused=" fb-last-reused-tokens 0 .r ."  reason=" fb-last-replay-reason$ type cr

    lbuf free throw
    fb-close
    ." B32Q_DONE live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr exit
  then

  mo-a mo-u s" debug" str= if
    depth fdepth { d0 fd0 }
    ma mu nw setup-metal
    32 fb-set-batch-size
    p55 55 2 fb-generate-tokens 0> s" b32 debug gen failed" must
    fb-close
    fb-gpu-live-buffers 0= s" b32 debug live bufs" must
    fb-gpu-live-groups  0= s" b32 debug live grps" must
    depth d0 = fdepth fd0 = and s" b32 debug stack" must
    ." PASS test=b32_debug live_bufs=0 live_grps=0" cr exit
  then

  mo-a mo-u s" fault" str= if
    ma mu nw setup-metal
    32 fb-set-batch-size
    p55 55 1 ['] fb-generate-tokens catch { errc }
    errc 0= if drop s" expected group_wait fault at B=32" 0 swap must then
    2drop drop
    fb-gpu-live-groups 0= s" b32 fault live grps" must
    fb-close
    fb-gpu-live-buffers 0= s" b32 fault live bufs" must
    fb-gpu-live-groups  0= s" b32 fault post-close grps" must
    ." PASS test=b32_fault err=" errc 0 .r ."  live_bufs=0 live_grps=0" cr exit
  then

  ." FAIL: unknown BQ_MODE" cr 1 (bye) ;

main bye
