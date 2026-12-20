\ R003.F.2 Milestone 2 — Whole-model complete 248,320-float logit dump probe.
\ Works for BOTH Qwen3.5-0.8B and Qwen3.8-27B.
\ Loads R003.F.2 metal-backend.fs BEFORE fb-use-metal so the R003.F.1 guard
\ skips loading the incumbent backend during pre-wiring qualification.
\
\ Environment:
\   R003F2_MODEL        path to GGUF model
\   R003F2_MODE         fresh_cpu | fresh_metal_sync | fresh_metal_b | inc_metal | sgmm_exp
\   R003F2_KERNEL       opt | opt_f1 | b1 | b4 | simd_exp | sgmm_exp (default opt)
\   R003F2_BATCH        1|2|4|8|16|32
\   R003F2_LOGIT_DIR    output directory for raw .f32 files
\   R003F2_CONTEXT      default 1024
\   R003F2_WORKERS      default 10
\   R003F2_OVERLAY_R002 0|1 (default 0)

require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: opt-run ( a u -- )
  find-name ?dup if name>interpret execute then ;

: must ( flag msg-a msg-u -- )
  { fl ma mu }
  fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

: preload-r003f2-metal ( -- )
  s" metal-backend-active" find-name 0<> if exit then
  s" experiments/r003f2-metal-tiled-prefill/forth/metal-backend.fs" arch-source-abs included ;

Create path-buf 512 allot
: make-logit-path ( dir-a dir-u name-a name-u -- a u )
  { da du na nu }
  da path-buf du move
  [char] / path-buf du + c!
  na path-buf du 1+ + nu move
  s" .f32" path-buf du 1+ nu + + swap move
  path-buf du 1+ nu + 4 + ;

: q-logits ( buf -- )  s" q35m-logits"  find-name name>interpret execute ;
: q-prefill ( ids np buf -- ) s" q35m-prefill" find-name name>interpret execute ;
: q-step ( tok buf -- ) s" q35m-step" find-name name>interpret execute ;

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
Create p16 64 cells allot
Create p55 64 cells allot
Create p25 64 cells allot
Create p17-edit 64 cells allot

: init-prompts ( -- )
  248045 p17  0 cells + !  846    p17  1 cells + !  198    p17  2 cells + !
  12675  p17  3 cells + !  248046 p17  4 cells + !  198    p17  5 cells + !
  248045 p17  6 cells + !  872    p17  7 cells + !  198    p17  8 cells + !
  9419   p17  9 cells + !  248046 p17 10 cells + !  198    p17 11 cells + !
  248045 p17 12 cells + !  74455  p17 13 cells + !  198    p17 14 cells + !
  248068 p17 15 cells + !  248069 p17 16 cells + !
  p17 p16 16 cells move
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

: apply-kern-env ( -- )
  s" R003F2_KERNEL" s" opt" env-s { ka ku }
  ka ku s" b1" str= if s" metal-use-b1" opt-run exit then
  ka ku s" b4" str= if s" metal-use-b4" opt-run exit then
  ka ku s" opt_f1" str= if s" metal-use-opt-f1" opt-run exit then
  ka ku s" simd_exp" str= if s" metal-use-simd-exp" opt-run exit then
  ka ku s" sgmm_exp" str= if s" metal-use-sgmm-exp" opt-run exit then
  s" metal-use-opt" opt-run ;

: apply-metal-base ( nw grouped? -- )
  { nw grp? }
  preload-r003f2-metal
  fb-use-metal
  nw fb-set-workers
  s" R003F2_OVERLAY_R002" 0 env-u 0<> if
    s" forthbrain-parallel-r002-gemm" find-name ?dup if
      nw swap name>interpret execute
    then
    s" forthbrain-elem-on" opt-run
    s" mt-overlay-q8" opt-run
  then
  grp? if s" metal-use-grouped" opt-run else s" metal-use-sync" opt-run then
  apply-kern-env ;

Create tag-buf 128 allot
: make-tag-step ( ta tu step -- a u )
  { ta tu st }
  ta tag-buf tu move
  [char] _ tag-buf tu + c!
  [char] s tag-buf tu 1+ + c!
  [char] 0 st + tag-buf tu 2 + + c!
  tag-buf tu 3 + ;

: run-case-dump ( ids np dir-a dir-u tag-a tag-u -- )
  { ids np da du ta tu | tok }
  fb-reset
  ids np dump-buf q-prefill
  da du ta tu 0 make-tag-step dump-logits
  ." CASE tag=" ta tu type
  ."  np=" np 0 .r
  ."  eff=" fb-last-effective-batch 0 .r
  ."  fb=" fb-last-batch-fallback$ type
  ."  kern=" s" metal-kernel$" find-name ?dup if name>interpret execute type else ." none" then
  ."  steps="
  dump-buf fb-model-vocab op-select-token to tok
  tok 0 .r
  4 1 do
    tok dump-buf q-step
    da du ta tu i make-tag-step dump-logits
    dump-buf fb-model-vocab op-select-token to tok
    [char] , emit tok 0 .r
  loop
  cr ;

: check-overflow-recover ( da du ctx -- )
  { da du ctx | big-buf ov-code }
  ctx 32 + cells allocate throw to big-buf
  ctx 32 + 0 do 760 big-buf i cells + ! loop
  big-buf ctx 32 + 1 ['] fb-generate-tokens-incremental catch to ov-code
  ov-code 0= if 2drop drop s" expected overflow reject" 0 swap must then
  2drop drop
  big-buf free throw
  p17 17 1 fb-generate-tokens-incremental drop
  da du s" inc_recover_s0" dump-logits
  ." INC tag=overflow_recover ov_code=" ov-code 0 .r
  ."  prompt=" fb-last-prompt-tokens 0 .r
  ."  reused=" fb-last-reused-tokens 0 .r
  ."  new=" fb-last-new-prompt-tokens 0 .r
  ."  reason=" fb-last-replay-reason$ type cr ;

: main ( -- )
  init-prompts
  s" R003F2_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" R003F2_MODE" s" fresh_metal_b" env-s { mode-a mode-u }
  s" R003F2_LOGIT_DIR" s" build/tmp/r003f2/logits" env-s { da du }
  s" R003F2_BATCH" 16 env-u { bs }
  s" R003F2_CONTEXT" 1024 env-u { ctx }
  s" R003F2_WORKERS" 10 env-u { nw }

  0 fb-set-stream
  fb-sampler-greedy

  mode-a mode-u s" fresh_cpu" str= if
    fb-use-native
    nw fb-set-workers
    ma mu ctx fb-load
    nw apply-r002-cpu
    8 fb-set-batch-size
    fb-model-vocab 4 * allocate throw to dump-buf
    p17 17 da du s" cpu_p17" run-case-dump
    p16 16 da du s" cpu_p16" run-case-dump
    p55 55 da du s" cpu_p55" run-case-dump
    p25 25 da du s" cpu_p25" run-case-dump
    p17-edit 17 da du s" cpu_p17_edit" run-case-dump
    fb-reset
    p17 17 8 fb-generate-tokens { ng }
    ." STREAM tag=cpu_greedy ids=" ng print-gen cr
    16 1.0e 0.95e fb-sampler-prob 2026 fb-seed
    fb-reset
    p17 17 8 fb-generate-tokens to ng
    ." STREAM tag=cpu_seeded ids=" ng print-gen cr
    dump-buf free throw
    fb-close
    ." PROBE_DONE mode=fresh_cpu" cr exit
  then

  mode-a mode-u s" fresh_metal_sync" str= if
    preload-r003f2-metal
    fb-use-metal
    nw fb-set-workers
    ma mu ctx fb-load
    nw false apply-metal-base
    1 fb-set-batch-size
    fb-model-vocab 4 * allocate throw to dump-buf
    p17 17 da du s" sync_p17" run-case-dump
    dump-buf free throw
    fb-close
    ." PROBE_DONE mode=fresh_metal_sync" cr exit
  then

  mode-a mode-u s" fresh_metal_b" str= if
    preload-r003f2-metal
    fb-use-metal
    nw fb-set-workers
    ma mu ctx fb-load
    nw true apply-metal-base
    bs fb-set-batch-size
    fb-model-vocab 4 * allocate throw to dump-buf
    p17 17 da du s" mb_p17" run-case-dump
    bs 1 = bs 8 = or bs 16 = or if
      p16 16 da du s" mb_p16" run-case-dump
      p55 55 da du s" mb_p55" run-case-dump
      p25 25 da du s" mb_p25" run-case-dump
      p17-edit 17 da du s" mb_p17_edit" run-case-dump
    then
    bs 16 = if
      fb-reset
      p17 17 8 fb-generate-tokens { ng }
      ." STREAM tag=metal_b16_greedy ids=" ng print-gen cr
      16 1.0e 0.95e fb-sampler-prob 2026 fb-seed
      fb-reset
      p17 17 8 fb-generate-tokens to ng
      ." STREAM tag=metal_b16_seeded ids=" ng print-gen cr
    then
    dump-buf free throw
    fb-close
    ." PROBE_DONE mode=fresh_metal_b" cr exit
  then

  mode-a mode-u s" sgmm_exp" str= if
    preload-r003f2-metal
    fb-use-metal
    nw fb-set-workers
    ma mu ctx fb-load
    nw true apply-metal-base
    s" metal-use-sgmm-exp" opt-run
    fb-gpu-kernel$ s" sgmm_exp" str= s" r003f2 backend not active (sgmm_exp)" must
    16 fb-set-batch-size
    fb-model-vocab 4 * allocate throw to dump-buf
    p17 17 da du s" sgmm_p17" run-case-dump
    fb-reset
    p17 17 8 fb-generate-tokens { ng }
    ." STREAM tag=sgmm_greedy ids=" ng print-gen cr
    dump-buf free throw
    fb-close
    ." PROBE_DONE mode=sgmm_exp" cr exit
  then

  mode-a mode-u s" inc_metal" str= if
    preload-r003f2-metal
    fb-use-metal
    nw fb-set-workers
    ma mu ctx fb-load
    nw true apply-metal-base
    16 fb-set-batch-size
    1 fb-set-state-reuse
    \ Sanity-verify r003f2 metal-backend.fs (not r003f1) is active
    s" metal-use-opt-f1" find-name 0<> s" r003f2 backend not active" must
    fb-model-vocab 4 * allocate throw to dump-buf

    fb-reset
    p17 17 1 fb-generate-tokens drop
    ." INC tag=t1 prompt=" fb-last-prompt-tokens 0 .r
    ."  reused=" fb-last-reused-tokens 0 .r
    ."  new=" fb-last-new-prompt-tokens 0 .r
    ."  reason=" fb-last-replay-reason$ type
    ."  kern=" s" metal-kernel$" find-name name>interpret execute type cr

    p17 17 1 fb-generate-tokens-incremental drop
    da du s" inc_repeat_s0" dump-logits
    ." INC tag=repeat prompt=" fb-last-prompt-tokens 0 .r
    ."  reused=" fb-last-reused-tokens 0 .r
    ."  new=" fb-last-new-prompt-tokens 0 .r
    ."  reason=" fb-last-replay-reason$ type cr

    16 0.9e 0.95e fb-sampler-prob 77 fb-seed
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" inc_samp_s0" dump-logits
    ." INC tag=samp_change prompt=" fb-last-prompt-tokens 0 .r
    ."  reused=" fb-last-reused-tokens 0 .r
    ."  new=" fb-last-new-prompt-tokens 0 .r
    ."  reason=" fb-last-replay-reason$ type cr
    fb-sampler-greedy

    p25 25 1 fb-generate-tokens-incremental drop
    da du s" inc_p25_s0" dump-logits
    ." INC tag=ext_p25 prompt=" fb-last-prompt-tokens 0 .r
    ."  reused=" fb-last-reused-tokens 0 .r
    ."  new=" fb-last-new-prompt-tokens 0 .r
    ."  reason=" fb-last-replay-reason$ type cr

    p17-edit 17 1 fb-generate-tokens-incremental drop
    da du s" inc_edit_s0" dump-logits
    ." INC tag=edit prompt=" fb-last-prompt-tokens 0 .r
    ."  reused=" fb-last-reused-tokens 0 .r
    ."  new=" fb-last-new-prompt-tokens 0 .r
    ."  reason=" fb-last-replay-reason$ type cr

    da du ctx check-overflow-recover

    \ opt -> opt_f1 -> repeat -> b1 -> repeat -> opt -> b4 -> repeat -> opt
    s" metal-use-opt-f1" opt-run
    fb-gpu-kernel$ s" opt_f1" str= s" kernel$ opt_f1" must
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_opt_to_f1_s0" dump-logits
    ." TRANS tag=opt_to_f1 reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=f1_repeat reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-b1" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_f1_to_b1_s0" dump-logits
    ." TRANS tag=f1_to_b1 reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=b1_repeat reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-opt" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_b1_to_opt_s0" dump-logits
    ." TRANS tag=b1_to_opt reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-b4" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=opt_to_b4 reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr
    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=b4_repeat reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-opt" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_b4_to_opt_s0" dump-logits
    ." TRANS tag=b4_to_opt reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-simd-exp" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=opt_to_simd reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr
    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=simd_repeat reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-opt" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_simd_to_opt_s0" dump-logits
    ." TRANS tag=simd_to_opt reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-sgmm-exp" opt-run
    fb-gpu-kernel$ s" sgmm_exp" str= s" kernel$ sgmm_exp" must
    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=opt_to_sgmm reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr
    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=sgmm_repeat reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-opt" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_sgmm_to_opt_s0" dump-logits
    ." TRANS tag=sgmm_to_opt reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    fb-use-native
    p17 17 1 fb-generate-tokens-incremental drop
    ." TRANS tag=m2n reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    fb-use-metal
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_n2m_s0" dump-logits
    ." TRANS tag=n2m reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-sync" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_g2s_s0" dump-logits
    ." TRANS tag=g2s reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    s" metal-use-grouped" opt-run
    p17 17 1 fb-generate-tokens-incremental drop
    da du s" trans_s2g_s0" dump-logits
    ." TRANS tag=s2g reason=" fb-last-replay-reason$ type
    ."  reused=" fb-last-reused-tokens 0 .r cr

    dump-buf free throw
    fb-close
    ." PROBE_DONE mode=inc_metal" cr exit
  then

  ." FAIL: unknown R003F2_MODE" cr 1 (bye) ;

main bye
