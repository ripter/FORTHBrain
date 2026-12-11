\ FORTHBrain 009I.5C — Complete-model batched prefill and decode benchmark.
\ Compares matched incumbent vs r002-gemm vs r002-strict-gemm sequentially on
\ one resident model instance with alternating rounds and 0-byte logit parity.
\ Usage: PERF_MODEL=08b|27b gforth-fast probes/009i5c-model-perf.fs

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

s" PERF_MODEL" getenv dup 0= [IF] 2drop s" 08b" [THEN]
2constant perf-model-id

perf-model-id s" 27b" str= [IF]
  s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 2constant MODEL-PATH
  10 constant NWORKERS
  1 constant IS-27B
[ELSE]
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant MODEL-PATH
  8 constant NWORKERS
  0 constant IS-27B
[THEN]

fb-use-native NWORKERS fb-set-workers 8 fb-set-batch-size
MODEL-PATH 4096 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

248320 4 * constant LOGIBS
LOGIBS allocate throw Constant ref-pre
LOGIBS allocate throw Constant ref-dec
LOGIBS allocate throw Constant tmp-pre
LOGIBS allocate throw Constant tmp-dec

Create buf-w2     128 cells allot  Variable len-w2
Create buf-l32    128 cells allot  Variable len-l32
Create buf-card   600 cells allot  Variable len-card
Create buf-card27 256 cells allot  Variable len-card27

s\" <|im_start|>user\nExplain the water cycle in three clear sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
buf-w2 128 fb-tokenize len-w2 !

s\" <|im_start|>user\nCompare mountain rivers, glacial lakes, tidal estuaries, and limestone aquifers in plain structured prose with concise everyday examples and clear distinctions.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
buf-l32 128 fb-tokenize len-l32 !

s\" <|im_start|>system\nYou are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics. Example exchange: when asked about kerosene reserves, list exact liters in Tank A and Tank B, active wick count, and generator refill schedule.<|im_end|>\n<|im_start|>user\nSera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule across instrument logging and heaters, and the safest plan for clearing the mast once visibility returns.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
buf-card 600 fb-tokenize len-card !

s\" <|im_start|>system\nYou are Sera Voss, quartermaster at the northern basalt weather station. Character: pragmatic, concise, exact with inventory counts and barometer readings.<|im_end|>\n<|im_start|>user\nSera, two crates of lithium backup cells missed the winch sled before the fog closed in. Give tonight's battery rationing plan and shelter check.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
buf-card27 256 fb-tokenize len-card27 !

." PERF_INIT model=" perf-model-id type
."  nw=" NWORKERS .
."  scratch_bytes=" fb-batch-scratch-bytes .
."  len_w2=" len-w2 @ .
."  len_l32=" len-l32 @ .
."  len_card=" len-card @ .
."  len_card27=" len-card27 @ . cr

: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

\ cfg: 0=incumbent, 1=r002-gemm, 2=r002-strict-gemm
: sel-cfg ( cfg -- )
  { cfg }
  cfg 0 = if NWORKERS forthbrain-parallel-on then
  cfg 1 = if NWORKERS forthbrain-parallel-r002-gemm then
  cfg 2 = if NWORKERS forthbrain-parallel-r002-strict-gemm then
  q35m-snapshot ;

\ Verify actual production BF16 candidate invocation on 27B (restored immediately after)
Variable bf16-raw-calls 0 bf16-raw-calls !
: proxy-bf16-raw ( W X Y B M K ldy -- ) 1 bf16-raw-calls atomic+!@ drop r002-gemm-bf16-raw ;
kernel-contract-bf16 CONTRACT-RAW ' proxy-bf16-raw TIER-FUSED2 contract-qualify-kernel

IS-27B [IF]
  : verify-27b-invocation ( -- )
    NWORKERS forthbrain-parallel-r002-gemm
    kernel-contract-bf16 ['] pool-gemv-bf16 ['] proxy-bf16-raw ['] r002-gemm-bf16-forth-neon
    ['] pool-gemm-bf16 pool-bf16-kernel s" pool-gemv-bf16" s" pool-gemm-bf16" contract-publish-pooled-fused2
    q35m-snapshot
    q35m-ops-batch-compatible? s" 27B gate compatible" check
    8 fb-set-batch-size
    0 bf16-raw-calls !
    fb-reset
    buf-w2 len-w2 @ 0 fb-generate-tokens drop
    bf16-raw-calls @ 0> s" 27B actually invoked r002-gemm-bf16-raw" check
    ." PERF_27B_INVOCATION bf16_raw_calls=" bf16-raw-calls @ .
    ."  eff=" fb-last-effective-batch .
    ."  fb=" fb-last-batch-fallback$ type cr
    0 sel-cfg fb-reset ;
  verify-27b-invocation
[THEN]

Variable ref-ngen
: capture-ref ( pb plen B -- )
  { pb plen B }
  0 sel-cfg B fb-set-batch-size
  fb-reset pb plen 0 fb-generate-tokens drop cgen-logits-buf ref-pre LOGIBS move
  fb-reset pb plen 8 fb-generate-tokens dup 1 >= s" ref gen >=1" check ref-ngen !
  cgen-logits-buf ref-dec LOGIBS move ;

: check-prefill-parity ( pb plen B cfg pla plu -- )
  { pb plen B cfg pla plu | dpre }
  cfg sel-cfg B fb-set-batch-size
  fb-reset pb plen 0 fb-generate-tokens drop
  ref-pre cgen-logits-buf LOGIBS bytes-diff to dpre
  ." PERF_PARITY prompt=" pla plu type ."  B=" B . ." cfg=" cfg .
  ."  pre_diff=" dpre . cr
  stdout flush-file drop
  dpre 0= s" complete-model 0-byte prefill parity" check ;

: run-one ( pb plen B cfg round pla plu -- )
  { pb plen B cfg round pla plu | pus dus tus ngen ddec }
  cfg sel-cfg B fb-set-batch-size
  fb-reset
  pb plen 8 fb-generate-tokens to ngen
  ngen ref-ngen @ = s" run gen matches ref" check
  fb-last-prefill-us to pus
  fb-last-decode-us  to dus
  fb-last-ttft-us    to tus
  ref-dec cgen-logits-buf LOGIBS bytes-diff to ddec
  ." PERF_RUN model=" perf-model-id type
  ."  prompt=" pla plu type
  ."  toks=" plen .
  ."  B=" B .
  ."  cfg=" cfg .
  ."  round=" round .
  ."  eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type
  ."  prefill_us=" pus .
  ."  ttft_us=" tus .
  ."  decode_us=" dus .
  ."  gen=" ngen .
  ."  scratch=" fb-batch-scratch-bytes .
  ."  dec_diff=" ddec . cr
  stdout flush-file drop
  ddec 0= s" rep dec_diff=0" check ;

: bench-shape ( pb plen B nrounds pla plu -- )
  { pb plen B nrounds pla plu }
  pb plen B capture-ref
  \ Verify 0-byte prefill parity + warm all 3 configs
  3 0 ?do pb plen B i pla plu check-prefill-parity loop
  \ Alternating rounds: forward (0,1,2) on even round, reverse (2,1,0) on odd round
  nrounds 0 ?do
    i 1 and 0= if
      0 1 2
    else
      2 1 0
    then
    { c0 c1 c2 }
    pb plen B c0 i pla plu run-one
    pb plen B c1 i pla plu run-one
    pb plen B c2 i pla plu run-one
  loop ;

IS-27B [IF]
  buf-w2     len-w2 @     8 3 s" w2"       bench-shape
  buf-w2     len-w2 @     4 2 s" w2"       bench-shape
  buf-card27 len-card27 @ 8 2 s" charcard" bench-shape
[ELSE]
  buf-w2   len-w2 @   8 4 s" w2"       bench-shape
  buf-w2   len-w2 @   4 4 s" w2"       bench-shape
  buf-l32  len-l32 @  8 3 s" long32"   bench-shape
  buf-l32  len-l32 @  4 3 s" long32"   bench-shape
  buf-card len-card @ 8 2 s" charcard" bench-shape
  buf-card len-card @ 4 2 s" charcard" bench-shape
[THEN]

fb-close
depth 0= fdepth 0= and s" perf stack clean" check
." 009I5C_MODEL_PERF_DONE model=" perf-model-id type cr bye
