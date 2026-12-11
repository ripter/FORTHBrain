\ FORTHBrain 009I.5C — Qwen3.5-0.8B batch-size, partial-final-batch, and worker
\ matrix validation across B in {1,2,4,8,16}, nw in {1,8,10}, and configs
\ {incumbent, r002-gemm, r002-strict-gemm}.
\ Verifies complete 993,280-byte prefill AND committed-decode logit parity.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
M08B 512 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

248320 4 * constant LOGIBS
Create pbuf-16  64 cells allot
Create pbuf-15  64 cells allot
Create pbuf-22  64 cells allot
Variable len16  Variable len15  Variable len22

\ Tokenize complete non-EOG ChatML prompts: 16 (full batch), 15 (odd partial), 22 (multi-chunk partial)
s\" <|im_start|>user\nCount to five.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
pbuf-16 64 fb-tokenize len16 !
len16 @ 16 = s" pbuf-16 has 16 tokens" check

s\" <|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
pbuf-15 64 fb-tokenize len15 !
len15 @ 15 = s" pbuf-15 has 15 tokens" check

s\" <|im_start|>user\nExplain the water cycle in three clear sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
pbuf-22 64 fb-tokenize len22 !
len22 @ 22 = s" pbuf-22 has 22 tokens" check

LOGIBS allocate throw Constant ref16-pre
LOGIBS allocate throw Constant ref16-dec
LOGIBS allocate throw Constant ref15-pre
LOGIBS allocate throw Constant ref15-dec
LOGIBS allocate throw Constant ref22-pre
LOGIBS allocate throw Constant ref22-dec
LOGIBS allocate throw Constant tmp-pre
LOGIBS allocate throw Constant tmp-dec

: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

\ Select cfg: 0=incumbent, 1=r002-gemm, 2=r002-strict-gemm
: select-cfg ( cfg nw -- )
  { cfg nw }
  nw fb-set-workers
  cfg 0 = if
    nw 1 <= if forthbrain-use-native else nw forthbrain-parallel-on then
  then
  cfg 1 = if
    nw 1 <= if forthbrain-use-r002-gemm else nw forthbrain-parallel-r002-gemm then
  then
  cfg 2 = if
    nw 1 <= if forthbrain-use-r002-strict-gemm else nw forthbrain-parallel-r002-strict-gemm then
  then
  q35m-snapshot ;

\ Capture reference from incumbent nw=8 B=1 (sequential baseline)
0 8 select-cfg  1 fb-set-batch-size
pbuf-16 16 0 fb-generate-tokens drop  cgen-logits-buf ref16-pre LOGIBS move
pbuf-16 16 4 fb-generate-tokens 4 = s" ref16 gen 4" check  cgen-logits-buf ref16-dec LOGIBS move
ref16-pre ref16-dec LOGIBS bytes-diff 0> s" ref16 decode ran" check

pbuf-15 15 0 fb-generate-tokens drop  cgen-logits-buf ref15-pre LOGIBS move
pbuf-15 15 4 fb-generate-tokens 4 = s" ref15 gen 4" check  cgen-logits-buf ref15-dec LOGIBS move
ref15-pre ref15-dec LOGIBS bytes-diff 0> s" ref15 decode ran" check

pbuf-22 22 0 fb-generate-tokens drop  cgen-logits-buf ref22-pre LOGIBS move
pbuf-22 22 4 fb-generate-tokens 4 = s" ref22 gen 4" check  cgen-logits-buf ref22-dec LOGIBS move
ref22-pre ref22-dec LOGIBS bytes-diff 0> s" ref22 decode ran" check

Variable g-cases 0 g-cases !
Variable g-fail  0 g-fail !

: run-case ( pbuf plen rpre rdec plabel-a plabel-u cfg nw B -- )
  { pb plen rp rd pla plu cfg nw B | eff fb dpre ddec pvd }
  cfg nw select-cfg
  B fb-set-batch-size
  pb plen 0 fb-generate-tokens drop
  cgen-logits-buf tmp-pre LOGIBS move
  fb-last-effective-batch to eff
  fb-last-batch-fallback to fb
  pb plen 4 fb-generate-tokens 4 = s" case gen 4" check
  cgen-logits-buf tmp-dec LOGIBS move
  rp tmp-pre LOGIBS bytes-diff to dpre
  rd tmp-dec LOGIBS bytes-diff to ddec
  tmp-pre tmp-dec LOGIBS bytes-diff to pvd
  1 g-cases +!
  dpre 0<> ddec 0<> pvd 0= or or if 1 g-fail +! then
  B 1 > if
    eff B plen min <> fb ARCH-BATCH-FB-NONE <> or if
      1 g-fail +!
      ." BATCH_GATE_FAIL cfg=" cfg . ." B=" B . ." eff=" eff . ." fb=" fb . cr
    then
  else
    eff 1 <> fb ARCH-BATCH-FB-SEQUENTIAL <> or if
      1 g-fail +!
      ." SEQ_GATE_FAIL cfg=" cfg . ." B=" B . ." eff=" eff . ." fb=" fb . cr
    then
  then
  ." BM_CASE cfg=" cfg . ." nw=" nw . ." req_B=" B . ." prompt=" pla plu type
  ."  len=" plen . ." eff_B=" eff . ." fb=" fb arch-batch-fallback$ type
  ."  pre_diff=" dpre . ." dec_diff=" ddec . ." pre_vs_dec=" pvd . cr ;

: run-prompt-batches ( pb plen rp rd pla plu nw -- )
  { pb plen rp rd pla plu nw }
  3 0 ?do
    i { cfg }
    pb plen rp rd pla plu cfg nw 1  run-case
    pb plen rp rd pla plu cfg nw 2  run-case
    pb plen rp rd pla plu cfg nw 4  run-case
    pb plen rp rd pla plu cfg nw 8  run-case
    pb plen rp rd pla plu cfg nw 16 run-case
  loop ;

\ Full B={1,2,4,8,16} matrix at nw=8 for full16, partial15, partial22
pbuf-16 16 ref16-pre ref16-dec s" full16"    8 run-prompt-batches
pbuf-15 15 ref15-pre ref15-dec s" partial15" 8 run-prompt-batches
pbuf-22 22 ref22-pre ref22-dec s" partial22" 8 run-prompt-batches

\ Representative nw=1 and nw=10 checks across configs at B=4 and B=8
: run-nw-checks ( -- )
  3 0 ?do
    i { cfg }
    pbuf-22 22 ref22-pre ref22-dec s" partial22" cfg 1  4 run-case
    pbuf-22 22 ref22-pre ref22-dec s" partial22" cfg 1  8 run-case
    pbuf-22 22 ref22-pre ref22-dec s" partial22" cfg 10 4 run-case
    pbuf-22 22 ref22-pre ref22-dec s" partial22" cfg 10 8 run-case
  loop ;
run-nw-checks

fb-close
depth 0= fdepth 0= and s" stack balanced" check
." 009I5C_BM_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
g-fail @ 0<> [IF] ."  status=FAIL" cr 1 (bye) [ELSE] ."  status=PASS" cr 0 (bye) [THEN]
bye
