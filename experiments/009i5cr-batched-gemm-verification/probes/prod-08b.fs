\ FORTHBrain 009I.5C.R — Bounded Qwen3.5-0.8B production prefill comparison
\ (incumbent vs r002-gemm) plus LM-head cost measurement.
\
\ Complete-logit comparisons (not generated text). Alternating forward/reverse
\ rounds on one resident model instance. Bounded: 2 prompts x 2 rounds.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B
8 constant NWORK

fb-use-native NWORK fb-set-workers 8 fb-set-batch-size
M08B 4096 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

248320 4 * constant LOGIBS
LOGIBS allocate throw Constant ref-pre
LOGIBS allocate throw Constant ref-dec
LOGIBS allocate throw Constant tmp-buf

Create buf-w2   256 cells allot  Variable len-w2
Create buf-card 600 cells allot  Variable len-card

s\" <|im_start|>user\nExplain the water cycle in three clear sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
buf-w2 256 fb-tokenize len-w2 !

s\" <|im_start|>system\nYou are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics.<|im_end|>\n<|im_start|>user\nSera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule, and the safest plan for clearing the mast once visibility returns.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
buf-card 600 fb-tokenize len-card !

." P8_INIT nw=" NWORK . ."  scratch=" fb-batch-scratch-bytes .
."  len_w2=" len-w2 @ . ."  len_card=" len-card @ . cr flushout

: bytes-diff ( a b n -- cnt ) { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

: sel-cfg ( cfg -- ) { cfg }
  cfg 0 = if NWORK forthbrain-parallel-on then
  cfg 1 = if NWORK forthbrain-parallel-r002-gemm then
  q35m-snapshot ;

Variable ref-ngen
: capture-ref ( pb plen B -- ) { pb plen B }
  0 sel-cfg B fb-set-batch-size
  fb-reset pb plen 0 fb-generate-tokens drop
  cgen-logits-buf ref-pre LOGIBS move
  fb-reset pb plen 8 fb-generate-tokens dup 1 >= s" ref gen >=1" check ref-ngen !
  cgen-logits-buf ref-dec LOGIBS move ;

: run-one ( pb plen B cfg round pla plu -- )
  { pb plen B cfg round pla plu | pus dus ngen dpre ddec }
  cfg sel-cfg B fb-set-batch-size
  fb-reset
  pb plen 0 fb-generate-tokens drop
  ref-pre cgen-logits-buf LOGIBS bytes-diff to dpre
  fb-reset
  pb plen 8 fb-generate-tokens to ngen
  ngen ref-ngen @ = s" run gen matches ref" check
  fb-last-prefill-us to pus
  fb-last-decode-us  to dus
  ref-dec cgen-logits-buf LOGIBS bytes-diff to ddec
  ." P8_RUN prompt=" pla plu type ."  toks=" plen . ."  B=" B .
  ."  cfg=" cfg . ."  round=" round .
  ."  eff=" fb-last-effective-batch .
  ."  fb=" fb-last-batch-fallback$ type
  ."  prefill_us=" pus . ."  decode_us=" dus .
  ."  gen=" ngen . ."  pre_diff=" dpre . ."  dec_diff=" ddec . cr flushout
  dpre 0= s" 0-byte prefill logit parity" check
  ddec 0= s" 0-byte decode logit parity" check ;

: bench-shape ( pb plen B nrounds pla plu -- ) { pb plen B nrounds pla plu }
  pb plen B capture-ref
  nrounds 0 ?do
    i 1 and 0= if 0 1 else 1 0 then { c0 c1 }
    pb plen B c0 i pla plu run-one
    pb plen B c1 i pla plu run-one
  loop ;

buf-w2   len-w2 @   8 2 s" w2"      bench-shape
buf-card len-card @ 8 2 s" charcard" bench-shape

fb-close
depth 0= fdepth 0= and s" perf stack clean" check

\ --- LM-head cost at 27B shape (BF16 5120 x 248320), synthetic -------------
10 forthbrain-parallel-on
Variable t-us
: med3 ( a b c -- n ) 2dup min -rot 2dup max -rot min max min ;
: lm-head ( qB qreps -- us ) { qB qreps }
  5120 248320 2 * * allocate throw { qW }
  qB 5120 * 4 *     allocate throw { qX }
  qB 248320 * 4 *   allocate throw { qY }
  qW 5120 248320 2 * * 0 fill
  qX qB 5120 * 4 * 0 fill
  qY qB 248320 * 4 * 0 fill
  qW qX qY qB 248320 5120 pool-gemm-bf16
  3 0 ?do
    utime drop { t0 }
    qreps 0 ?do qW qX qY qB 248320 5120 pool-gemm-bf16 loop
    utime drop t0 - qreps /
    i 0 = if t-us ! else t-us @ med3 t-us ! then
  loop
  t-us @
  qW free throw qX free throw qY free throw ;
1 lm-head  ." P8_LMHEAD bf16 M=248320 K=5120 B=1 us=" . cr flushout
forthbrain-parallel-off
." P8_DONE" cr flushout bye
