\ R003.D.3 incremental Metal state reuse & numerical equivalence probe.
\ Dumps complete vocab FP32 logits (248,320 * 4 = 993,280 bytes) for both
\ incremental reuse runs and independent fresh full-replay runs so Python can
\ verify byte-exact equality (max_abs_diff = 0.0, 0 mismatches).

require ../../../forthbrain.fs
require ../../../src/chat-session.fs

512 constant MAX-TOK
Create pbuf1 MAX-TOK cells allot
Create pbuf2 MAX-TOK cells allot
Create out-dir-buf 512 allot
Variable out-dir-len 0 out-dir-len !
Create path-buf 1024 allot
Variable stop-hit 0 stop-hit !
Variable stop-tok -1 stop-tok !

: out-dir! ( -- )
  s" R003_LOGIT_DIR" getenv { a n }
  n 0> n 512 <= and if
    a out-dir-buf n move  n out-dir-len !
  else
    s" build/tmp/r003d3/logits" { da dn }
    da out-dir-buf dn move  dn out-dir-len !
  then ;

: dump-logits ( name-a name-u -- bytes )
  { na nu | len fd }
  fb-model-vocab 4 * to len
  out-dir-buf out-dir-len @ path-buf swap move
  [char] / path-buf out-dir-len @ + c!
  na path-buf out-dir-len @ 1+ + nu move
  s" .bin" path-buf out-dir-len @ 1+ nu + + swap move
  path-buf out-dir-len @ 1+ nu + 4 +
  w/o create-file throw to fd
  cgen-logits-buf len fd write-file throw
  fd close-file throw
  len ;

: print-ids ( -- )
  fb-last-token-count 0 ?do
    i 0> if [char] , emit then
    i fb-last-token-id 0 .r
  loop ;

: log-case ( name-a name-u -- )
  { na nu | bytes }
  na nu dump-logits to bytes
  ." CASE name=" na nu type
  ."  ctx=" fb-context-used 0 .r
  ."  prompt=" fb-last-prompt-tokens 0 .r
  ."  reused=" fb-last-reused-tokens 0 .r
  ."  new=" fb-last-new-prompt-tokens 0 .r
  ."  full_replay=" fb-last-full-replay? if 1 else 0 then 0 .r
  ."  reason=" fb-last-replay-reason$ type
  ."  eff_b=" fb-last-effective-batch 0 .r
  ."  batch_fb=" fb-last-batch-fallback$ type
  ."  req_proj=" fb-last-gpu-projection-calls 0 .r
  ."  req_gemm=" fb-last-gpu-gemm-calls 0 .r
  ."  req_gemv=" fb-last-gpu-gemv-calls 0 .r
  ."  req_tok_proj=" fb-last-gpu-token-projections 0 .r
  ."  req_cmds=" fb-last-gpu-cmd-buffers 0 .r
  ."  req_waits=" fb-last-gpu-sync-waits 0 .r
  ."  live_groups=" fb-gpu-live-groups 0 .r
  ."  logits_bytes=" bytes 0 .r
  ."  ids=" print-ids cr ;

: model-path$ ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" build/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

: setup-serializer ( -- )
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting! ;

: build-toks ( buf -- n )
  { dst | pbuf plen np }
  chat-build-alloc to plen to pbuf
  pbuf plen dst MAX-TOK ['] fb-tokenize catch ?dup if
    >r pbuf free drop r> throw
  then to np
  pbuf free drop
  np ;

: tokenize-raw ( text-a text-u dst -- n )
  { ta tu dst }
  ta tu dst MAX-TOK fb-tokenize ;

: stop-noop ( tok step -- flag ) 2drop false ;

: stop-on-first-hook ( tok step -- stop? )
  swap stop-tok @ = if drop 1 stop-hit ! true else drop false then ;

: init-metal-ctx ( ctx -- )
  { ctx }
  fb-use-metal
  8 fb-set-workers
  16 fb-set-batch-size
  model-path$ ctx fb-load
  0 fb-set-stream
  fb-sampler-greedy
  1 fb-set-state-reuse
  setup-serializer ;

: init-native-r002-ctx ( ctx -- )
  { ctx }
  fb-use-native
  8 fb-set-workers
  8 fb-set-batch-size
  model-path$ ctx fb-load
  s" forthbrain-parallel-r002-strict-gemm" find-name ?dup if
    8 swap name>interpret execute
  then
  s" forthbrain-elem-on" find-name ?dup if name>interpret execute then
  0 fb-set-stream
  fb-sampler-greedy
  1 fb-set-state-reuse
  setup-serializer ;

: check ( flag a u -- ) rot if 2drop else type cr -1 throw then ;

\ Copy n tokens from src to dst
: copy-toks ( src dst n -- ) cells move ;

\ Run fresh helper: reset, run full replay from tokens, log case
: run-fresh ( ids n maxn name-a name-u -- )
  { ids n maxn na nu }
  ids n maxn fb-generate-tokens drop
  na nu log-case ;

\ Run incremental helper
: run-inc ( ids n maxn name-a name-u -- )
  { ids n maxn na nu }
  ids n maxn fb-generate-tokens-incremental drop
  na nu log-case ;

\ Build exact-length synthetic prompt by appending a fixed token ID
: make-seq ( dst start-tok count -- n )
  { dst st cnt }
  cnt 0 ?do
    st i 100 mod + 1000 + dst i cells + !
  loop
  cnt ;

\ Build a prompt from an existing prefix plus extra tokens
: extend-seq ( dst base-n extra -- n' )
  { dst bn ex }
  ex 0 ?do
    2000 bn i + 100 mod + dst bn i + cells + !
  loop
  bn ex + ;

\ ---- Scenario A: incremental matrix (run with Metal reuse ON) --------------
: run-inc-scenarios ( -- )
  512 init-metal-ctx

  \ 1. Repeated identical prompt (max_tokens=1 -> 100% reused, 0 GPU calls; max_tokens=4 -> reuses 17, then repeat replays)
  pbuf1 100 17 make-seq { n17 }
  pbuf1 n17 1 s" repeat_t1" run-inc
  pbuf1 n17 1 s" repeat_same_m1" run-inc
  pbuf1 n17 4 s" repeat_same_m4" run-inc
  pbuf1 n17 4 s" repeat_after_m4" run-inc

  \ 2. Exact final batch (16) and partial final batches (17, 19, 6, 11, 16, 5) across B=1,2,4,8,16,32
  fb-reset
  pbuf1 200 16 make-seq { n16 }
  pbuf1 n16 1 s" exact16_t1" run-inc
  pbuf1 16 17 extend-seq drop
  pbuf1 33 1 s" exact16_plus17_b16" run-inc
  1 fb-set-batch-size
  pbuf1 33 19 extend-seq drop
  pbuf1 52 1 s" partial19_b1" run-inc
  2 fb-set-batch-size
  pbuf1 52 6 extend-seq drop
  pbuf1 58 1 s" partial6_b2" run-inc
  4 fb-set-batch-size
  pbuf1 58 11 extend-seq drop
  pbuf1 69 1 s" partial11_b4" run-inc
  8 fb-set-batch-size
  pbuf1 69 16 extend-seq drop
  pbuf1 85 1 s" exact16_b8" run-inc
  32 fb-set-batch-size
  pbuf1 85 5 extend-seq drop
  pbuf1 90 1 s" fallback_b32" run-inc
  16 fb-set-batch-size

  \ 3. Exact 16-token suffix with B=16 after reset
  fb-reset
  pbuf1 300 16 make-seq drop
  pbuf1 16 1 s" exact_b16_t1" run-inc
  pbuf1 16 16 extend-seq drop
  pbuf1 32 1 s" exact_b16_t2" run-inc

  \ 4. Growing 5-turn conversation with chat-qwen38-27b (prefix-preserving)
  \    (Use max_new=1 or committed matching history so every turn genuinely reuses prior ctx.)
  fb-reset
  setup-serializer
  2 s" You are a concise assistant named Nova. Remember codeword CYAN-42." chat-add
  0 s" Turn one: say ready." chat-add
  pbuf1 build-toks { c1 }
  pbuf1 c1 1 s" conv_t1" run-inc
  1 s" Ready." chat-add
  0 s" Turn two: what is 2+2?" chat-add
  pbuf1 build-toks { c2 }
  pbuf1 c2 1 s" conv_t2" run-inc
  1 s" 4." chat-add
  0 s" Turn three: repeat the codeword." chat-add
  pbuf1 build-toks { c3 }
  pbuf1 c3 1 s" conv_t3" run-inc
  1 s" CYAN-42." chat-add
  2 s" Remember to be brief." chat-add
  0 s" Turn four: name a primary color." chat-add
  pbuf1 build-toks { c4 }
  pbuf1 c4 1 s" conv_t4" run-inc
  1 s" Blue." chat-add
  0 s" Turn five: count 1 2 3." chat-add
  pbuf1 build-toks { c5 }
  pbuf1 c5 1 s" conv_t5" run-inc

  \ 5. Sampling parameter changes (must reuse without invalidation!)
  0.8e 0.95e 40 fb-sampler-prob  12345 fb-seed
  pbuf1 c5 1 s" samp_change_reuse" run-inc
  \ Seeded generation multi-turn
  fb-reset
  pbuf1 100 17 make-seq drop
  pbuf1 17 1 s" seeded_t1" run-inc
  12345 fb-seed
  pbuf1 17 9 extend-seq drop
  pbuf1 26 5 s" seeded_t2" run-inc
  fb-sampler-greedy

  \ 6. Real committed decode boundary (prefill + 4 committed decode steps = max_new 5)
  fb-reset
  pbuf1 150 18 make-seq drop
  pbuf1 18 5 s" decode_boundary_t1" run-inc
  \ Pending-token continuation (fb-continue) from decode_boundary_t1!
  4 fb-continue drop
  s" pending_continue" log-case

  \ 7. Edited earlier user message, edited assistant + Continue nudge, regeneration, shortened history
  setup-serializer
  2 s" You are a concise assistant." chat-add
  0 s" List A, B, C." chat-add
  pbuf1 build-toks { e1 }
  pbuf1 e1 6 s" edit_base" run-inc
  \ Edit earlier user message
  setup-serializer
  2 s" You are a concise assistant." chat-add
  0 s" List X, Y, Z." chat-add
  pbuf1 build-toks { e2 }
  pbuf1 e2 6 s" edit_user" run-inc
  \ Establish 2-turn base then edit assistant + Continue nudge
  1 s" X, Y, Z." chat-add
  0 s" What comes next?" chat-add
  pbuf1 build-toks { e3 }
  pbuf1 e3 6 s" edit_asst_base" run-inc
  setup-serializer
  2 s" You are a concise assistant." chat-add
  0 s" List X, Y, Z." chat-add
  1 s" X, Y, W." chat-add
  0 s" What comes next?" chat-add
  1 s" After W comes" chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  pbuf1 build-toks { e4 }
  pbuf1 e4 6 s" edit_asst_continue" run-inc
  \ Shortened history
  setup-serializer
  2 s" You are a concise assistant." chat-add
  0 s" List X, Y, Z." chat-add
  pbuf1 build-toks { e5 }
  pbuf1 e5 6 s" shortened_hist" run-inc
  \ Interspersed system message mid-history (replays!)
  setup-serializer
  2 s" You are a concise assistant." chat-add
  2 s" Mid-history note." chat-add
  0 s" List X, Y, Z." chat-add
  pbuf1 build-toks { e6 }
  pbuf1 e6 6 s" mid_system_splice" run-inc

  \ 8. Alternating unrelated conversations (A -> B -> A)
  setup-serializer
  2 s" Codeword is ALPHA-1." chat-add
  0 s" Say the codeword." chat-add
  pbuf1 build-toks { a1 }
  pbuf1 a1 6 s" alt_conv_a1" run-inc
  setup-serializer
  2 s" Codeword is BETA-2." chat-add
  0 s" Say the codeword." chat-add
  pbuf2 build-toks { b1 }
  pbuf2 b1 6 s" alt_conv_b" run-inc
  pbuf1 a1 6 s" alt_conv_a2" run-inc

  \ 9. Context overflow rejection followed by valid continuation
  fb-reset
  pbuf1 400 20 make-seq drop
  pbuf1 20 1 s" overflow_base" run-inc
  pbuf2 410 512 make-seq drop
  pbuf2 512 2 ['] fb-generate-tokens-incremental catch 0<>
    s" overflow request rejected" check
  2drop drop
  pbuf1 20 8 extend-seq drop
  pbuf1 28 1 s" overflow_recovery" run-inc

  \ 10. Stop-token boundary (via on-gen-token) and generation-length boundary
  fb-reset
  pbuf1 450 20 make-seq drop
  pbuf1 20 1 s" len_bound_t1" run-inc
  pbuf1 20 6 extend-seq drop
  pbuf1 26 4 s" len_bound_t2" run-inc
  fb-reset
  pbuf1 460 20 make-seq drop
  pbuf1 20 1 fb-generate-tokens-incremental drop
  0 fb-last-token-id stop-tok !
  0 stop-hit !
  ['] stop-on-first-hook fb-set-token-hook
  pbuf1 20 5 s" stop_hook_t1" run-inc
  ['] stop-noop fb-set-token-hook
  pbuf1 20 1 extend-seq drop
  pbuf1 21 3 s" stop_hook_t2" run-inc

  \ 11. Reuse-disabled explicit replay check
  0 fb-set-state-reuse
  pbuf1 21 3 s" reuse_off_check" run-inc
  1 fb-set-state-reuse

  fb-close
  depth 0= s" inc data stack balanced" check
  fdepth 0= s" inc FP stack balanced" check
  ." R003D3_INC_SCENARIOS_OK" cr ;

\ ---- Scenario B: fresh independent replays (Metal OR Native R002) ----------
: run-fresh-scenarios ( use-native? -- )
  if 512 init-native-r002-ctx else 512 init-metal-ctx then
  0 fb-set-state-reuse

  pbuf1 100 17 make-seq { n17 }
  pbuf1 n17 1 s" repeat_t1" run-fresh
  pbuf1 n17 4 s" repeat_same_m4" run-fresh
  pbuf1 n17 4 s" repeat_after_m4" run-fresh

  pbuf1 200 16 make-seq drop
  pbuf1 16 17 extend-seq drop
  pbuf1 33 1 s" exact16_plus17_b16" run-fresh
  pbuf1 33 19 extend-seq drop
  pbuf1 52 1 s" partial19_b1" run-fresh
  pbuf1 52 6 extend-seq drop
  pbuf1 58 1 s" partial6_b2" run-fresh
  pbuf1 58 11 extend-seq drop
  pbuf1 69 1 s" partial11_b4" run-fresh
  pbuf1 69 16 extend-seq drop
  pbuf1 85 1 s" exact16_b8" run-fresh
  pbuf1 85 5 extend-seq drop
  pbuf1 90 1 s" fallback_b32" run-fresh

  pbuf1 300 16 make-seq drop
  pbuf1 16 16 extend-seq drop
  pbuf1 32 1 s" exact_b16_t2" run-fresh

  setup-serializer
  2 s" You are a concise assistant named Nova. Remember codeword CYAN-42." chat-add
  0 s" Turn one: say ready." chat-add
  pbuf1 build-toks { c1 }
  pbuf1 c1 1 s" conv_t1" run-fresh
  1 s" Ready." chat-add
  0 s" Turn two: what is 2+2?" chat-add
  pbuf1 build-toks { c2 }
  pbuf1 c2 1 s" conv_t2" run-fresh
  1 s" 4." chat-add
  0 s" Turn three: repeat the codeword." chat-add
  pbuf1 build-toks { c3 }
  pbuf1 c3 1 s" conv_t3" run-fresh
  1 s" CYAN-42." chat-add
  2 s" Remember to be brief." chat-add
  0 s" Turn four: name a primary color." chat-add
  pbuf1 build-toks { c4 }
  pbuf1 c4 1 s" conv_t4" run-fresh
  1 s" Blue." chat-add
  0 s" Turn five: count 1 2 3." chat-add
  pbuf1 build-toks { c5 }
  pbuf1 c5 1 s" conv_t5" run-fresh

  0.8e 0.95e 40 fb-sampler-prob  12345 fb-seed
  pbuf1 c5 1 s" samp_change_reuse" run-fresh
  12345 fb-seed
  pbuf1 100 17 make-seq drop
  pbuf1 17 9 extend-seq drop
  pbuf1 26 5 s" seeded_t2" run-fresh
  fb-sampler-greedy

  pbuf1 150 18 make-seq drop
  pbuf1 18 5 s" decode_boundary_t1" run-fresh
  \ Fresh equivalent of decode_boundary_t1 (5) + pending_continue (4) = 9 tokens
  pbuf1 18 9 s" pending_continue" run-fresh

  setup-serializer
  2 s" You are a concise assistant." chat-add
  0 s" List X, Y, Z." chat-add
  pbuf1 build-toks { e2 }
  pbuf1 e2 6 s" edit_user" run-fresh
  1 s" X, Y, W." chat-add
  0 s" What comes next?" chat-add
  1 s" After W comes" chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  pbuf1 build-toks { e4 }
  pbuf1 e4 6 s" edit_asst_continue" run-fresh
  setup-serializer
  2 s" You are a concise assistant." chat-add
  0 s" List X, Y, Z." chat-add
  pbuf1 build-toks { e5 }
  pbuf1 e5 6 s" shortened_hist" run-fresh
  setup-serializer
  2 s" You are a concise assistant." chat-add
  2 s" Mid-history note." chat-add
  0 s" List X, Y, Z." chat-add
  pbuf1 build-toks { e6 }
  pbuf1 e6 6 s" mid_system_splice" run-fresh

  setup-serializer
  2 s" Codeword is BETA-2." chat-add
  0 s" Say the codeword." chat-add
  pbuf2 build-toks { b1 }
  pbuf2 b1 6 s" alt_conv_b" run-fresh
  setup-serializer
  2 s" Codeword is ALPHA-1." chat-add
  0 s" Say the codeword." chat-add
  pbuf1 build-toks { a1 }
  pbuf1 a1 6 s" alt_conv_a2" run-fresh

  pbuf1 400 20 make-seq drop
  pbuf1 20 8 extend-seq drop
  pbuf1 28 1 s" overflow_recovery" run-fresh

  pbuf1 450 20 make-seq drop
  pbuf1 20 6 extend-seq drop
  pbuf1 26 4 s" len_bound_t2" run-fresh

  pbuf1 460 20 make-seq drop
  pbuf1 20 1 extend-seq drop
  pbuf1 21 3 s" stop_hook_t2" run-fresh

  fb-close
  depth 0= s" fresh data stack balanced" check
  fdepth 0= s" fresh FP stack balanced" check
  ." R003D3_FRESH_SCENARIOS_OK" cr ;

\ ---- Scenario C: state transition & invalidation matrix --------------------
: custom-q8-mv ( W X Y M K -- )
  s" (metal-gemv)" find-name name>interpret execute ;
: custom-q8-mm ( W X Y B M K -- )
  s" (metal-gemm)" find-name name>interpret execute ;

: run-transitions ( -- )
  512 init-metal-ctx
  pbuf1 500 17 make-seq drop
  pbuf1 17 8 extend-seq drop \ 25 tokens total

  \ 1. grouped -> sync -> grouped
  pbuf1 17 2 s" tr_grouped_seed" run-inc
  s" metal-use-sync" fb-run-word? drop
  pbuf1 25 2 s" tr_grouped_to_sync" run-inc
  s" metal-use-grouped" fb-run-word? drop
  pbuf1 25 2 s" tr_sync_to_grouped" run-inc

  \ 2. b1 -> b4 -> b4 -> b1
  s" metal-use-b4" fb-run-word? drop
  pbuf1 25 2 s" tr_b1_to_b4" run-inc
  pbuf1 25 2 s" tr_b4_repeat" run-inc
  s" metal-use-b1" fb-run-word? drop
  pbuf1 25 2 s" tr_b4_to_b1" run-inc

  \ 3. metal -> native -> metal
  fb-use-native
  pbuf1 25 2 s" tr_metal_to_native" run-inc
  fb-use-metal
  pbuf1 25 2 s" tr_native_to_metal" run-inc

  \ 4. metal -> portable -> metal (short prompt for portable speed)
  pbuf2 520 5 make-seq drop
  pbuf2 5 1 s" tr_metal_seed_p" run-inc
  fb-use-portable
  pbuf2 5 1 s" tr_metal_to_portable" run-inc
  fb-use-metal
  pbuf2 5 1 s" tr_portable_to_metal" run-inc

  \ 5. Cleared profile -> transition invalidates; repeat reports backend-unqualified
  pbuf1 17 1 s" tr_prof_seed" run-inc
  s" contract-profile-clear" find-name name>interpret execute
  pbuf1 25 1 s" tr_profile_cleared" run-inc
  pbuf1 25 1 s" tr_profile_cleared_repeat" run-inc
  s" TIER-METAL-FUSED2-EXP" evaluate s" contract-profile!" find-name name>interpret execute

  \ 6. Unqualified custom op wrapper -> invalidates; repeat reports backend-unqualified
  pbuf1 17 1 s" tr_custom_seed" run-inc
  s" action-of op-matvec-q8_0" evaluate { orig-mv }
  ['] custom-q8-mv s" is op-matvec-q8_0" evaluate
  pbuf1 25 1 s" tr_custom_op_first" run-inc
  pbuf1 25 1 s" tr_custom_op_repeat" run-inc
  orig-mv s" is op-matvec-q8_0" evaluate

  \ 7. batch-capable = 0 -> transition invalidates; repeat reports backend-unqualified
  pbuf1 17 1 s" tr_bc_seed" run-inc
  s" kernel-contract-q8 contract-batch-capable" evaluate { bc-addr }
  0 bc-addr !
  pbuf1 25 1 s" tr_batch_cap_zero_first" run-inc
  pbuf1 25 1 s" tr_batch_cap_zero_repeat" run-inc
  1 bc-addr !

  \ 8. TIER-EXPERIMENTAL -> transition invalidates; repeat reports backend-unqualified
  pbuf1 17 1 s" tr_exp_seed" run-inc
  s" kernel-contract-q8 contract-tier-field" evaluate { tier-addr }
  tier-addr @ { orig-tier }
  s" TIER-EXPERIMENTAL" evaluate tier-addr !
  pbuf1 25 1 s" tr_tier_exp_first" run-inc
  pbuf1 25 1 s" tr_tier_exp_repeat" run-inc
  orig-tier tier-addr !

  fb-close
  depth 0= s" transitions data stack balanced" check
  fdepth 0= s" transitions FP stack balanced" check
  ." R003D3_TRANSITIONS_OK" cr ;

: run-fresh-tr ( -- )
  512 init-metal-ctx
  0 fb-set-state-reuse
  pbuf1 500 17 make-seq drop
  pbuf1 17 8 extend-seq drop
  pbuf1 25 2 s" tr_ref_m2" run-fresh
  pbuf1 25 1 s" tr_ref_m1" run-fresh
  fb-close
  depth 0= s" fresh-tr data stack balanced" check
  fdepth 0= s" fresh-tr FP stack balanced" check
  ." R003D3_FRESH_TR_OK" cr ;

: run-mode ( -- )
  out-dir!
  s" R003_PROBE_MODE" getenv { ma mu }
  ma mu s" inc" str= if run-inc-scenarios exit then
  ma mu s" fresh-metal" str= if false run-fresh-scenarios exit then
  ma mu s" fresh-native" str= if true run-fresh-scenarios exit then
  ma mu s" transitions" str= if run-transitions exit then
  ma mu s" fresh-tr" str= if run-fresh-tr exit then
  s" R003_PROBE_MODE must be inc|fresh-metal|fresh-native|transitions|fresh-tr" exception throw ;

run-mode bye
