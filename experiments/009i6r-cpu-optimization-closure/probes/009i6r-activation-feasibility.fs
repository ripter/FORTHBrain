\ FORTHBrain 009I.6.R — activation observation / intervention feasibility at HEAD.
\
\ The archived example `examples/activation-research-demo.fs` no longer loads at HEAD
\ (it references removed engine internals). This probe checks, with the current public
\ engine API plus the unchanged `src/act-probe.fs` words, that on SmolLM2-135M:
\   1. a SwiGLU activation can be observed at a chosen token position without changing
\      the complete logits;
\   2. an additive single-element intervention changes the complete logits;
\   3. clearing the intervention and restoring the hooks reproduces the baseline logits
\      bit-for-bit.
\
\ Run from the repository root with FORTHBRAIN_LIBDIR=$PWD/build.

require ../../../forthbrain.fs
require ../../../src/act-probe.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;
: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 2constant MSM
Create pbuf 64 cells allot  Variable plen 0 plen !

fb-use-native
MSM 256 fb-open
fb-sampler-greedy 0 fb-set-stream
fb-model-vocab 4 * constant LOGIBS
LOGIBS allocate throw constant ref

s" The sentiment is" pbuf 64 fb-tokenize plen !
plen @ 0 > s" prompt tokenized" check

\ 1. Baseline complete logits
fb-reset
pbuf plen @ 0 fb-generate-tokens drop
cgen-logits-buf ref LOGIBS move

\ 2. Observation at the final prompt token (must not change logits)
plen @ 1- act-obs-enable
fb-reset
pbuf plen @ 0 fb-generate-tokens drop
." ACT_OBSERVED prompt_tokens=" plen @ . ."  blk22_elem75=" 22 75 act-obs@ f. cr flushout
act-obs-disable
ref cgen-logits-buf LOGIBS bytes-diff 0= s" observation preserves logits" check

\ 3. Additive intervention at blk 22, element 75, all token positions
22 75 ACT-OP-ADD ACT-POS-ALL 0 5.0e act-int-set
act-info
fb-reset
pbuf plen @ 0 fb-generate-tokens drop
ref cgen-logits-buf LOGIBS bytes-diff constant db-int
." ACT_INTERVENED bytes_differ=" db-int . cr flushout
db-int 0 <> s" intervention changes logits" check

\ 4. Restore and re-check
act-int-clear act-restore
fb-reset
pbuf plen @ 0 fb-generate-tokens drop
ref cgen-logits-buf LOGIBS bytes-diff 0= s" restore reproduces baseline bit-for-bit" check
." ACT_RESTORED bytes_differ=0" cr flushout

fb-close
ref free throw
depth 0= fdepth 0= and s" top-level stack balanced" check
." ACT_FEASIBILITY_PASS" cr flushout bye
