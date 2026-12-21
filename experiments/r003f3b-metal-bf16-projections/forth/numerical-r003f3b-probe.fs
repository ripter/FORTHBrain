\ R003.F.3B Milestone 4 — Whole-model complete 248,320-float logit qualification
\ & lifecycle/transition probe for BOTH Qwen3.5-0.8B and Qwen3.8-27B.
\
\ Environment:
\   R3B_MODEL       path to GGUF
\   R3B_MODE        cpu | metal_bf16_off | metal_bf16_auto | metal_bf16_output
\                   | metal_bf16_strict | metal_bf16_strict_nogroup | metal_bf16_qkv
\                   | metal_inc | metal_transitions | dd_exp | f32_exp
\   R3B_BATCH       batch size (default 32)
\   R3B_LOGIT_DIR   output directory for raw .f32 logit dumps
\   R3B_CONTEXT     context size (default 1024)
\   R3B_WORKERS     CPU workers (default 10)

require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

Create path-buf 512 allot
: make-logit-path ( dir-a dir-u name-a name-u -- a u )
  { da du na nu }
  da path-buf du move
  [char] / path-buf du + c!
  na path-buf du 1+ + nu move
  s" .f32" path-buf du 1+ nu + + swap move
  path-buf du 1+ nu + 4 + ;

: q-logits ( buf -- ) s" q35m-logits" find-name name>interpret execute ;
: q-prefill ( ids np buf -- ) s" q35m-prefill" find-name name>interpret execute ;
: q-step ( tok buf -- ) s" q35m-step" find-name name>interpret execute ;
: q-valid? ( -- flag ) s" q35m-valid?" find-name name>interpret execute ;

0 Value dump-buf
: dump-logits ( dir-a dir-u name-a name-u -- )
  { da du na nu | fd }
  dump-buf q-logits
  da du na nu make-logit-path w/o create-file throw to fd
  dump-buf fb-model-vocab 4 * fd write-file throw
  fd close-file throw ;

: print-gen ( n -- )
  0 ?do i if [char] , emit then i fb-last-token-id 0 .r loop ;

Create p17 64 cells allot
Create p25 64 cells allot
Create p55 64 cells allot
Create p17-edit 64 cells allot
: init-prompts ( -- )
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
  p17 p17-edit 17 cells move
  9707 p17-edit 9 cells + !
  p17 p55 17 cells move
  55 17 ?do 760 i 37 * + 5000 mod 100 + p55 i cells + ! loop ;

: apply-r002-cpu ( nw -- )
  { nw }
  fb-use-native
  nw fb-set-workers
  s" forthbrain-parallel-r002-gemm" find-name ?dup if
    nw swap name>interpret execute
  then
  s" forthbrain-elem-on" opt-run ;

Variable rg-n
: run-suite-dumps ( da du prefix-a prefix-u -- )
  { da du pa pu }
  \ 1. p17 prefill
  fb-reset
  p17 17 dump-buf q-prefill
  da du s" p17_prefill" dump-logits
  \ 2. p55 prefill + 8 greedy decode steps
  fb-reset
  fb-sampler-greedy
  p55 55 8 fb-generate-tokens rg-n !
  da du s" p55_after8" dump-logits
  ." GEN " pa pu type ."  p55_greedy=" rg-n @ print-gen
  ."  bf16_gpu=" fb-gpu-bf16-projection-calls 0 .r
  ."  bf16_cpu=" fb-gpu-bf16-cpu-calls 0 .r
  ."  eff_b=" fb-last-effective-batch 0 .r cr
  \ 3. p25 seeded probabilistic generation (8 tokens)
  fb-reset
  $12345678 fb-seed
  40 0.8e 0.9e fb-sampler-prob
  p25 25 8 fb-generate-tokens rg-n !
  ." SEEDED " pa pu type ."  p25_s=" rg-n @ print-gen cr ;

: run-inc-checks ( da du -- )
  { da du }
  1 fb-set-state-reuse
  fb-sampler-greedy
  \ Turn 1: p17 -> 8 tokens
  fb-reset
  p17 17 8 fb-generate-tokens-incremental rg-n !
  ." INC t1_reused=" fb-last-reused-tokens 0 .r ."  t1_reason=" fb-last-replay-reason$ type
  ."  t1_ids=" rg-n @ print-gen cr
  da du s" inc_t1" dump-logits
  \ Genuine Turn 2: append actual generated tokens? Here test exact prefix p17 -> p25
  p25 25 4 fb-generate-tokens-incremental rg-n !
  ." INC t2_reused=" fb-last-reused-tokens 0 .r ."  t2_reason=" fb-last-replay-reason$ type
  ."  t2_full=" fb-last-full-replay? if 1 else 0 then 0 .r
  ."  t2_ids=" rg-n @ print-gen cr
  da du s" inc_t2" dump-logits
  \ Fresh p25 replay to compare against inc_t2
  fb-reset
  p25 25 4 fb-generate-tokens rg-n !
  ." INC fresh_p25_ids=" rg-n @ print-gen cr
  da du s" inc_fresh_p25" dump-logits
  \ Edited history replay -> must invalidate prefix (prefix-mismatch)
  p17-edit 17 4 fb-generate-tokens-incremental rg-n !
  ." INC edit_reused=" fb-last-reused-tokens 0 .r ."  edit_reason=" fb-last-replay-reason$ type
  ."  edit_full=" fb-last-full-replay? if 1 else 0 then 0 .r cr
  da du s" inc_edit" dump-logits
  \ Context overflow recovery (prompt + max_new > ctx triggers clean throw; model stays usable)
  p17 17 2000 ['] fb-generate-tokens-incremental catch 0<>
  ." INC overflow_threw=" if 1 else 0 then 0 .r cr
  fb-reset
  p17 17 2 fb-generate-tokens rg-n !
  ." INC post_overflow_ok=" rg-n @ 2 = if 1 else 0 then 0 .r cr ;

: run-transitions ( -- )
  { | v1 v2 v3 v4 v5 }
  fb-reset
  p17 17 dump-buf q-prefill
  q-valid? to v1
  s" metal-use-bf16-strict" opt-run
  q-valid? to v2
  fb-reset p17 17 dump-buf q-prefill
  s" metal-use-bf16-output" opt-run
  q-valid? to v3
  fb-reset p17 17 dump-buf q-prefill
  s" metal-use-bf16-off" opt-run
  q-valid? to v4
  fb-reset p17 17 dump-buf q-prefill
  fb-use-native
  q-valid? to v5
  ." TRANSITIONS v1=" v1 0 .r ."  v2_after_strict=" v2 0 .r
  ."  v3_after_output=" v3 0 .r ."  v4_after_off=" v4 0 .r
  ."  v5_after_cpu=" v5 0 .r cr ;

: main ( -- )
  { | ma mu mda mdu da du nw bs ctx }
  init-prompts
  s" R3B_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s to mu to ma
  s" R3B_MODE" s" metal_bf16_auto" env-s to mdu to mda
  s" R3B_LOGIT_DIR" s" build/tmp/r003f3b/logits" env-s to du to da
  s" R3B_WORKERS" 10 env-u to nw
  s" R3B_BATCH" 32 env-u to bs
  s" R3B_CONTEXT" 1024 env-u to ctx

  ma mu ctx fb-load
  fb-model-vocab 4 * allocate throw to dump-buf

  \ Note: setenv is not a standard Gforth word; configure via direct Metal selectors!
  mda mdu s" cpu" str= if
    nw apply-r002-cpu 8 fb-set-batch-size
  else
    nw fb-set-workers
    fb-use-metal
    s" forthbrain-parallel-r002-gemm" find-name ?dup if
      nw swap name>interpret execute
    then
    s" forthbrain-elem-on" opt-run
    s" mt-overlay-q8" opt-run
    mda mdu s" metal_bf16_off" str= if s" metal-use-bf16-off" opt-run
    else mda mdu s" metal_bf16_output" str= if s" metal-use-bf16-output" opt-run
    else mda mdu s" metal_bf16_strict" str= if s" metal-use-bf16-strict" opt-run 1 s" metal-use-bf16-group" find-name name>interpret execute
    else mda mdu s" metal_bf16_strict_nogroup" str= if s" metal-use-bf16-strict" opt-run 0 s" metal-use-bf16-group" find-name name>interpret execute
    else mda mdu s" metal_bf16_qkv" str= if s" metal-use-bf16-qkv" opt-run
    else mda mdu s" dd_exp" str= if s" metal-use-bf16-dd-exp" opt-run
    else mda mdu s" f32_exp" str= if s" metal-use-bf16-f32-exp" opt-run
    else s" metal-use-bf16-auto" opt-run
    then then then then then then then
    bs fb-set-batch-size
  then

  ." META model=" fb-model-config$ type ."  mode=" mda mdu type
  ."  bf16=" fb-gpu-bf16-mode$ type ."  batch=" fb-batch-size 0 .r
  ."  reuse_ok=" s" mt-reuse-qualified?" find-name ?dup if name>interpret execute if 1 else 0 then else 1 then 0 .r cr

  mda mdu s" metal_inc" str= if
    da du run-inc-checks
  else mda mdu s" metal_transitions" str= if
    run-transitions
  else
    da du mda mdu run-suite-dumps
  then then

  dump-buf free throw
  fb-close
  ." DONE live_bufs=" fb-gpu-live-buffers 0 .r ."  live_grps=" fb-gpu-live-groups 0 .r cr ;

main bye
