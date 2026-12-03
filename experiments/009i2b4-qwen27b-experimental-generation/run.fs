\ Bounded Qwen3.8-27B probe. Run by absolute source path from the repository
\ root, with FB_EXPERIMENTAL_27B=1, FB_QWEN_MODEL and an existing FB_OUTDIR.
require ../../src/qwen35-model.fs
require ../../src/tokenizer.fs
require ../../src/sampler.fs
require ../../src/chat-session.fs

64 constant q27-cap
16 constant q27-max-new
create q27-fixed 760 , 3841 , 13477 ,
create q27-fixed-rows 3 cells allot
create q27-prompt 8192 allot
create q27-ids q27-cap cells allot
create q27-decode-times q27-max-new cells allot
create q27-path 4096 allot
0 value q27-outdir-len
0 value q27-logits
0 value q27-next-layer
0 value q27-transcript

: q27-check ( flag msg len -- )
  rot if 2drop else exception throw then ;

: q27-flush ( -- ) outfile-id flush-file throw ;

: q27-path$ ( name len -- path len )
  { name len }
  q27-outdir-len len + 1+ dup 4096 <= s" 009I.2B.4: output path too long" q27-check
  name q27-path q27-outdir-len 1+ + len move
  q27-path swap ;

: q27-write ( data bytes name len -- )
  q27-path$ w/o create-file throw { fd }
  fd write-file fd close-file swap throw throw ;

: q27-indexed-name ( index prefix len -- name len )
  { index prefix len }
  index s>d <# s" .bin" holds #s prefix len holds #> ;

: q27-finite ( addr bytes -- )
  over + swap ?do
    i l@ $7f800000 and $7f800000 <> s" 009I.2B.4: nonfinite FP32" q27-check
  4 +loop ;

: q27-zero? ( addr bytes -- flag )
  over + swap ?do i l@ if false unloop exit then 4 +loop true ;

: q27-live-row ( addr bytes -- )
  2dup q27-finite q27-zero? 0= s" 009I.2B.4: state row is all zero" q27-check ;

: q27-stacks ( -- )
  depth 0= fdepth 0= and s" 009I.2B.4: unbalanced stacks" q27-check ;

: q27-layer ( addr bytes block -- )
  q27-next-layer = s" 009I.2B.4: unexpected trunk layer order" q27-check
  q27-finite
  q27-next-layer 1+ to q27-next-layer ;

: q27-check-kv-row ( block slot -- )
  { block slot }
  block slot q35-kv-k-ptr q35-kv-dim-size 4 * q27-live-row
  block slot q35-kv-v-ptr q35-kv-dim-size 4 * q27-live-row ;

: q27-check-state ( expected-ids len -- )
  { ids n }
  q27-stacks
  q35m-valid? q35-kv-valid? and q35r-valid? and s" 009I.2B.4: invalid hybrid state" q27-check
  q35m-pos0-v @ 0= q35r-last-pos @ n 1- = and s" 009I.2B.4: wrong absolute position" q27-check
  q35m-len n = q35-kv-len n = and q35r-len @ n = and s" 009I.2B.4: wrong state lengths" q27-check
  q35m-history cells ids n cells compare 0= s" 009I.2B.4: wrong committed history" q27-check
  n 0 ?do i q35-kv-pos i = s" 009I.2B.4: wrong KV position" q27-check loop
  n 0= if exit then
  q35m-layers 0 do
    i q35-full? if
      i n 1- q27-check-kv-row
    else
      i 0 q35r-state-ptr q35r-rec-layer-bytes q27-live-row
      i 0 q35r-conv-ptr q35r-conv-layer-bytes q27-live-row
    then
  loop ;

: q27-step ( ids n logits-or-0 -- us )
  { ids n logits }
  0 to q27-next-layer
  utime drop { t0 }
  ids n 1- cells + @ logits q35m-step
  utime drop t0 - { elapsed }
  q27-stacks
  q27-next-layer q35m-layers = s" 009I.2B.4: incomplete trunk" q27-check
  q35m-hidden q27-finite
  logits if logits q35m-logits-bytes q27-finite then
  ids n q27-check-state
  elapsed ;

5 constant q27-state-regions-max
create q27-state-regions q27-state-regions-max 2 * cells allot
0 value q27-region-count
0 value q27-region-bytes

: q27-region ( addr bytes -- )
  { addr bytes }
  q27-region-count q27-state-regions-max < s" 009I.2B.4: too many state regions" q27-check
  q27-state-regions q27-region-count 2 * cells + { region }
  addr region ! bytes region cell+ !
  q27-region-count 1+ to q27-region-count
  q27-region-bytes bytes + to q27-region-bytes ;

: q27-state-regions-init ( -- )
  q35r-rec-base q35r-n-linear @ q35r-rec-layer-bytes * q27-region
  q35r-conv-base q35r-n-linear @ q35r-conv-layer-bytes * q27-region
  q35-k-base q35-n-full @ q35-kv-layer-bytes * q27-region
  q35-v-base q35-n-full @ q35-kv-layer-bytes * q27-region
  q35-pos-base q35-kv-cap cells q27-region ;

: q27-region@ ( index -- addr bytes )
  2 * cells q27-state-regions + dup @ swap cell+ @ ;

: q27-snapshot ( -- copy )
  q27-region-bytes allocate throw { copy }
  copy { cursor }
  q27-region-count 0 do
    i q27-region@ { addr bytes }
    addr cursor bytes move
    cursor bytes + to cursor
  loop
  copy ;

: q27-match-snapshot ( copy -- )
  { cursor }
  q27-region-count 0 do
    i q27-region@ { addr bytes }
    addr bytes cursor bytes compare 0= s" 009I.2B.4: replay state bytes differ" q27-check
    cursor bytes + to cursor
  loop ;

: q27-reset ( -- )
  q35m-reset
  q27-fixed 0 q27-check-state
  q27-region-count 0 do
    i q27-region@ q27-zero? s" 009I.2B.4: reset left persistent state bytes" q27-check
  loop
  ." RESET len=0 last_pos=-1 recurrent=valid kv=valid state_zero=1 depth=0 fdepth=0" cr q27-flush ;

: q27-fixed-step ( index replay? -- )
  { index replay }
  q27-fixed index 1+ q27-logits q27-step { elapsed }
  q27-fixed-rows index cells + { entry }
  q35m-logits-bytes { bytes }
  q35m-hidden { hidden hidden-bytes }
  replay if
    entry @ { saved }
    q27-logits bytes saved bytes compare 0= s" 009I.2B.4: replay logits differ" q27-check
    hidden hidden-bytes saved bytes + hidden-bytes compare 0= s" 009I.2B.4: replay hidden differs" q27-check
    saved free throw
  else
    bytes hidden-bytes + allocate throw { saved }
    q27-logits saved bytes move
    hidden saved bytes + hidden-bytes move
    saved entry !
    q27-logits bytes index s" fixed-logits-" q27-indexed-name q27-write
    hidden hidden-bytes index s" fixed-hidden-" q27-indexed-name q27-write
  then
  ." FIXED replay=" replay abs . ." token=" q27-fixed index cells + @ .
  ." pos=" index . ." len=" q35m-len . ." history="
  q35m-history 0 ?do dup i cells + @ . loop drop
  ." layers=" q27-next-layer . ." recurrent=valid kv=valid finite=1 depth=0 fdepth=0 us=" elapsed . cr q27-flush ;

: q27-verify ( -- )
  q27-reset
  3 0 do i false q27-fixed-step loop
  q27-snapshot { snapshot }
  q27-reset
  3 0 do i true q27-fixed-step loop
  snapshot q27-match-snapshot
  snapshot free throw
  ." REPLAY_OK equal_hidden_rows=3 equal_logits_rows=3 equal_persistent_state_bytes=" q27-region-bytes . cr q27-flush
  q27-reset ;

: q27-prompt-ids ( -- n )
  tok-init
  s" tokenizer.chat_template" brain-kv-find dup 0>= s" 009I.2B.4: no chat template" q27-check
  brain-kv-str chat-select-template drop
  chat-active-id s" qwen38-27b" compare 0= s" 009I.2B.4: wrong chat serializer" q27-check
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  0 s" Hi" chat-add
  q27-prompt 8192 chat-build { bytes }
  q27-stacks
  q27-prompt bytes s" prompt.txt" q27-write
  q27-prompt bytes q27-ids q27-cap true false tok-encode { n }
  n 0> n q27-max-new + q27-cap <= and s" 009I.2B.4: prompt does not fit" q27-check
  ." CHAT_ID=" chat-active-id type cr
  ." THINKING=0 PROMPT_BYTES=" bytes . cr
  ." PROMPT_IDS=" n 0 do q27-ids i cells + @ . loop cr q27-flush
  n ;

: q27-prefill ( prompt-n -- )
  { n }
  0 { total }
  n 0 do
    q27-ids i 1+ i n 1- = if q27-logits else 0 then q27-step { elapsed }
    elapsed total + to total
    ." PREFILL pos=" i . ." us=" elapsed . cr q27-flush
  loop
  ." PREFILL_MODEL_US=" total . cr q27-flush ;

: q27-emit ( addr len -- )
  2dup type q27-flush
  q27-transcript write-file throw q27-transcript flush-file throw ;

: q27-generate ( prompt-n -- )
  { n }
  s" transcript.txt" q27-path$ w/o create-file throw to q27-transcript
  ['] q27-emit is tok-emit-fn
  tok-stream-reset
  ." TEXT_BEGIN" cr q27-flush
  0 { gen }
  0 { decode-us }
  false { eog }
  q27-max-new 0 do
    q27-logits q35m-logits-bytes i s" gen-logits-" q27-indexed-name q27-write
    q27-logits q35m-vocab sample-greedy { token }
    token q27-ids n i + cells + !
    i 1+ to gen
    token tok-eog? to eog
    eog if leave then
    token false tok-stream-push q27-stacks
    gen q27-max-new = if leave then
    q27-ids n gen + q27-logits q27-step
    dup q27-decode-times i cells + ! decode-us + to decode-us
  loop
  tok-stream-flush
  q27-transcript close-file throw
  cr ." TEXT_END" cr
  ." GEN_IDS=" gen 0 do q27-ids n i + cells + @ . loop cr
  ." STOP=" eog if ." EOG" else ." LIMIT" then cr
  ." DECODE_STEP_US=" gen 1- 0 ?do q27-decode-times i cells + @ . loop cr
  ." DECODE_MODEL_US=" decode-us . cr
  ." COMMITTED_LEN=" q35m-len . ." SAMPLED_NOT_COMMITTED=" q27-ids n gen + 1- cells + @ . cr
  q27-flush ;

: q27-run ( -- )
  s" FB_EXPERIMENTAL_27B" getenv s" 1" compare 0= s" 009I.2B.4: set FB_EXPERIMENTAL_27B=1" q27-check
  s" FB_OUTDIR" getenv dup 0> over 4096 < and s" 009I.2B.4: set FB_OUTDIR" q27-check
  dup to q27-outdir-len q27-path swap move
  [char] / q27-path q27-outdir-len + c!
  native-backend-active @ 0<> s" 009I.2B.4: Apple native backend must be active" q27-check
  s" FB_QWEN_MODEL" getenv brain-open
  brain-map-size @ 31457991680 = s" 009I.2B.4: unexpected GGUF size" q27-check
  q35m-validate-target-27b
  bf16-act-reference
  q35m-use-rmsnorm-ggml
  ['] q27-layer is q35m-layer-hook
  q35m-init
  q27-cap q35m-alloc
  q35m-logits-bytes allocate throw to q27-logits
  q27-state-regions-init
  ." MAP_BYTES=" brain-map-size @ . ." ALLOC_BYTES=" q35m-alloc-bytes . ." LOGITS_BYTES=" q35m-logits-bytes . cr
  ." CAP=" q35m-cap . ." LAYERS=" q35m-layers . ." REC=" q35r-n-linear @ . ." FULL=" q35-n-full @ . cr
  ." WORKERS=1 BF16_ACT=" bf16-act-mode . cr
  q35m-ops-info
  ."   op-bf16-prepare -> " action-of op-bf16-prepare .xt-name cr
  q27-flush
  q27-verify
  q27-prompt-ids { n }
  n q27-prefill
  n q27-generate
  tok-free q27-logits free throw q35m-free brain-close
  q27-stacks
  ." Q27B_GENERATE_OK depth=0 fdepth=0" cr ;

q27-run
bye
