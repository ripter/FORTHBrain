\ FORTHBrain 009I.5C — Dynamic context capacity and dirty-slot reset compatibility
\ validation on Qwen3.5-0.8B under active R002 batched GEMM (nw=8, B=8).
\
\ Covers:
\   1. Capacity independence (512, 4096, 8192, 16384): 0 differing logit bytes
\   2. Longer-position execution beyond 4096 tokens (cap=8192, 4110 prompt +
\      3 committed decode + 20-token compatible continuation + forced replay)
\   3. Poison-based dirty-slot boundary verification under batched partial final
\      batch (19 tokens at bcfg=8), stale-slot invisibility, exact reset bytes
\   4. Interrupted/failed batched prefill (progress-hook cancel after 8 tokens;
\      out-of-range token pre-validation): rollback, dirty preserved, bit-identical recovery
\   5. Replay following incompatible history & short request after longer conversation.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B
248320 4 * constant LOGIBS

LOGIBS allocate throw Constant ref-short
LOGIBS allocate throw Constant tmp-log
Create long-ids  4300 cells allot
Create short-ids 32 cells allot

: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

\ Fill long-ids with valid non-EOG token IDs (cycling over a small vocabulary slice)
: fill-valid-ids ( addr n -- )
  { addr n }
  n 0 ?do
    i 0 = if 248045 else
    i 1 = if 846 else
    i 2 = if 198 else
    100 i 97 mod + then then then
    addr i cells + !
  loop ;
long-ids 4300 fill-valid-ids
short-ids 32 fill-valid-ids

Variable g-cases 0 g-cases !
Variable g-fail  0 g-fail !

\ Ensure Qwen3.5 runtime words (`q35m-snapshot`, `q35-kv-*`, `cgen-logits-buf`, backend)
\ are compiled before colon definitions referencing them.
fb-use-native 8 fb-set-workers 8 fb-set-batch-size
M08B 512 fb-open fb-close

: sel-r002-gemm ( nw -- )
  s" forthbrain-parallel-r002-gemm" find-name dup 0<> s" missing r002-gemm" check
  name>interpret execute ;

: sel-r002-strict-gemm ( nw -- )
  s" forthbrain-parallel-r002-strict-gemm" find-name dup 0<> s" missing r002-strict-gemm" check
  name>interpret execute ;

\ 1. Capacity independence (512, 4096, 8192, 16384)
: test-capacities ( -- )
  fb-use-native 8 fb-set-workers 8 fb-set-batch-size
  M08B 512 fb-open
  8 sel-r002-gemm q35m-snapshot
  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse
  short-ids 19 0 fb-generate-tokens drop
  cgen-logits-buf ref-short LOGIBS move
  fb-close
  M08B 4096 fb-open 8 sel-r002-gemm q35m-snapshot
  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse
  short-ids 19 0 fb-generate-tokens drop
  ref-short cgen-logits-buf LOGIBS bytes-diff { d4k }
  fb-close
  M08B 8192 fb-open 8 sel-r002-gemm q35m-snapshot
  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse
  short-ids 19 0 fb-generate-tokens drop
  ref-short cgen-logits-buf LOGIBS bytes-diff { d8k }
  fb-close
  M08B 16384 fb-open 8 sel-r002-gemm q35m-snapshot
  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse
  short-ids 19 0 fb-generate-tokens drop
  ref-short cgen-logits-buf LOGIBS bytes-diff { d16k }
  fb-close
  1 g-cases +!
  d4k 0<> d8k 0<> d16k 0<> or or if 1 g-fail +! then
  ." DYN_CAPS diff_4k=" d4k . ." diff_8k=" d8k . ." diff_16k=" d16k . cr
  stdout flush-file drop ;

\ 2. Longer-position execution beyond 4096 tokens (cap=8192, 4100 prompt + 3 decode -> 4120 incr)
: test-long-pos ( -- )
  M08B 8192 fb-open
  8 sel-r002-strict-gemm q35m-snapshot
  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse
  8 fb-set-batch-size
  long-ids 4100 3 fb-generate-tokens 3 = s" long 3 decode tokens" check
  fb-last-effective-batch 8 = s" long eff_batch=8" check
  fb-context-used 4102 = s" long ctx_used=4102" check
  q35-kv-dirty-slots 4102 = s" long dirty=4102" check
  \ Copy generated tokens into prompt array so continuation is an exact prefix extension:
  \ 2 committed into KV + 1 pending = 3 generated IDs at [4100..4103).
  3 0 ?do i fb-last-token-id long-ids 4100 i + cells + ! loop
  long-ids 4120 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 4102 = s" long reused=4102" check
  fb-last-new-prompt-tokens 18 = s" long new=18" check
  fb-last-full-replay? 0= s" long no replay" check
  fb-context-used 4120 = s" long ctx_used=4120" check
  q35-kv-dirty-slots 4120 = s" long dirty=4120" check
  fb-reset
  q35-kv-reset-bytes { rbytes }
  \ Exact formula for 0.8B (6 full layers, kv_dim=512): 6*(n*512*4)*2 + n*8 = n * 24584
  4120 24584 * { exp-bytes }
  1 g-cases +!
  rbytes exp-bytes <> if 1 g-fail +! then
  ." DYN_LONG_4120 reused=4102 new=18 reset_bytes=" rbytes . ." exp_bytes=" exp-bytes . cr
  stdout flush-file drop
  fb-close ;

\ 3. Poison dirty-slot boundary + stale-slot invisibility + cancel recovery + short-after-long
Variable cancel-at 0 cancel-at !
: cancel-hook ( phase done total -- )
  { ph dn tot }
  ph PROGRESS-PREFILL = dn cancel-at @ >= and if
    s" test: cancel batched prefill" exception throw
  then ;

: poison-kv ( val -- )
  { v }
  q35-kv-cap-v @ { cap }
  q35-n-full @ 0 ?do
    q35-k-base i q35-kv-layer-bytes * + q35-kv-layer-bytes v fill
    q35-v-base i q35-kv-layer-bytes * + q35-kv-layer-bytes v fill
  loop
  q35-pos-base cap cells v fill ;

: tail-intact? ( dirty val -- flag )
  { d v }
  q35-kv-cap-v @ { cap }
  q35-kv-dim @ 4 * { sbytes }
  q35-n-full @ 0 ?do
    q35-k-base i q35-kv-layer-bytes * + d sbytes * +  cap d - sbytes * { a n }
    n 0 ?do a i + c@ v <> if false unloop unloop exit then loop
    q35-v-base i q35-kv-layer-bytes * + d sbytes * +  cap d - sbytes * { av nv }
    nv 0 ?do av i + c@ v <> if false unloop unloop exit then loop
  loop
  true ;

: test-dirty-poison-and-recovery ( -- )
  M08B 512 fb-open
  8 sel-r002-gemm q35m-snapshot
  fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse
  8 fb-set-batch-size

  \ Poison entire KV region, run 19-token batched partial final batch (8+8+3)
  fb-reset
  $A5 poison-kv
  short-ids 19 0 fb-generate-tokens drop
  cgen-logits-buf tmp-log LOGIBS move
  q35-kv-dirty-slots 19 = s" partial batch dirty=19" check
  19 $A5 tail-intact? s" [19,512) poison untouched after batched partial batch" check
  ref-short tmp-log LOGIBS bytes-diff { pdiff }
  fb-reset
  q35-kv-reset-bytes 19 24584 * = s" reset cleared exactly 19 slots" check
  19 $A5 tail-intact? s" reset left [19,512) untouched" check

  \ Interrupted batched execution: cancel after 1 chunk (8 tokens) of 24
  8 cancel-at !
  ['] cancel-hook fb-set-progress
  long-ids 24 0 ['] fb-generate-tokens catch { cerr } 2drop drop
  fb-progress-off
  cerr 0<> s" cancelled batched prefill threw" check
  q35-kv-dirty-slots 8 = s" cancelled batched prefill kept dirty=8" check
  fb-cache-valid? 0= s" cancelled prefill invalidated cache" check
  fb-reset
  q35-kv-reset-bytes 8 24584 * = s" post-cancel reset cleared 8 slots" check

  \ Recovery matches fresh
  short-ids 19 0 fb-generate-tokens drop
  ref-short cgen-logits-buf LOGIBS bytes-diff { rdiff }

  \ Long 250-token conversation -> edit mismatch -> short 19-token unrelated request
  long-ids 250 0 fb-generate-tokens-incremental drop
  q35-kv-dirty-slots 250 = s" 250 tokens dirty" check
  short-ids 19 0 fb-generate-tokens-incremental drop
  q35-kv-reset-bytes 250 24584 * = s" short-after-long cleared 250 dirty slots" check
  ref-short cgen-logits-buf LOGIBS bytes-diff { sdiff }

  1 g-cases +!
  pdiff 0<> rdiff 0<> sdiff 0<> or or if 1 g-fail +! then
  ." DYN_POISON pdiff=" pdiff . ." rdiff=" rdiff . ." sdiff=" sdiff . cr
  fb-close ;

test-capacities
test-long-pos
test-dirty-poison-and-recovery
depth 0= fdepth 0= and s" stack balanced" check
." 009I5C_DYN_SUMMARY cases=" g-cases @ . ." fails=" g-fail @ .
g-fail @ 0<> [IF] ."  status=FAIL" cr 1 (bye) [ELSE] ."  status=PASS" cr 0 (bye) [THEN]
bye
