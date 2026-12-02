\ Experiment 009G.3 — focused public-engine generation contract checks.
\
\ Uses only forthbrain.fs (public engine) plus the model-independent chat-session
\ interface. Loads the validated Qwen3.5-0.8B reference Brain through arch-select.
\ Prints machine-readable flags; the Python driver asserts them and compares the
\ generated IDs with the pinned llama.cpp reference.
\
\ Runs in bounded time with the short raw prompt "Hello" (one token) except for
\ the chat-prompt tokenization check, which does not execute the model.

require ../forthbrain.fs
require ../src/chat-session.fs

: .flag ( f -- ) if 1 . else 0 . then ;
: err$ ( n -- ) error$ type ;

Variable np
Variable cplen
Variable cpn
Variable g1n
Variable g2n
Variable t1
Variable t2
Variable sent-len
Variable nused
Create ids   128 cells allot
Create ids2  128 cells allot
Create g1     64 cells allot
Create g2     64 cells allot
Create sent 65536 allot
Create dbuf 65536 allot
Create cbuf 8192 allot

: emit-capture ( a n -- )
  { a n }
  sent-len @ n + 65536 > if s" capture overflow" exception throw then
  a sent sent-len @ + n move
  sent-len @ n + sent-len ! ;

: gen-direct ( max -- n )
  { maxn }
  ids np @ maxn ['] fb-generate-tokens catch ?dup if
    ." GEN_ERR=" err$ cr  0 exit
  then ;

: save-gen ( dst -- n )
  { dst | n }
  fb-last-token-count to n
  n 0 ?do i fb-last-token-id dst i cells + ! loop
  n ;
: .ids ( a n -- )
  { a n } n 0 ?do a i cells + @ . loop ;
: ids-eq? ( a b n -- flag )
  { a b n | eq }
  true to eq
  n 0 ?do
    a i cells + @ b i cells + @ <> if false to eq leave then
  loop
  eq ;
: saved-decode ( a n -- len )
  { a n } a n dbuf 65536 fb-decode ;
: bytes-eq? ( a na b nb -- flag )
  { a na b nb }
  na nb = if a na b nb compare 0= else false then ;

: probe-hook ( addr n layer -- ) 2drop drop ;
: set-probe-hook ( -- ) s" ' probe-hook is q35m-layer-hook" evaluate ;
: set-noop-hook ( -- ) s" ' q35m-noop-layer-hook is q35m-layer-hook" evaluate ;
: bye-clean ( -- ) fb-close ." CLOSED=" fb-loaded? 0= .flag cr bye ;

: run ( -- )
s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
  2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
then 64 ['] fb-open catch ?dup if
  drop ." OPEN_FAILED=1" cr bye
then
." OPEN_OK=1" cr
." ARCH=" arch-selected-id type cr
." LAYERS=" fb-model-layers . ." WIDTH=" fb-model-width .
." VOCAB=" fb-model-vocab . ." CAP=" fb-context-capacity . cr

\ ---- tokenization -------------------------------------------------------
s" Hello" ids 128 fb-tokenize np !
." TOK_NP=" np @ . ." TOK0=" ids @ . cr

\ ---- model-specific EOG handling ---------------------------------------
." EOG_EOS=" 248046 tok-eog? .flag
." EOG_ENDOFTEXT=" 248044 tok-eog? .flag
." EOG_IMSTART=" 248045 tok-eog? .flag
." EOG_THINK=" 248068 tok-eog? .flag cr

\ ---- chat template identity and prompt tokenization (no model execution) --
s" qwen35-0.8b" chat-select-id drop chat-init
." CHAT_ID=" chat-active-id type ."  THINKING_DEFAULT=" CHAT-SET-THINKING chat-setting@ .flag cr
0 s" Hi" chat-add
cbuf 8192 chat-build cplen !
." CHAT_BYTES=" cplen @ . cr
s" FB_PROMPT_OUT" getenv dup 0= if
  2drop
else
  w/o create-file throw >r
  cbuf cplen @ r@ write-file throw
  r> close-file throw
then
cbuf cplen @ ids2 128 fb-tokenize cpn !
." CHAT_NP=" cpn @ . ." CHAT_FIRST=" ids2 @ .
." CHAT_LAST=" ids2 cpn @ 1- cells + @ . cr
." CHAT_IDS=" ids2 cpn @ .ids cr

\ ---- greedy generation, stream capture, pending accounting --------------
fb-sampler-greedy
0 sent-len !
['] emit-capture fb-set-emit
1 fb-set-stream
2 gen-direct drop
g1 save-gen g1n !
." GREEDY_N=" g1n @ . ." GREEDY_IDS=" g1 g1n @ .ids cr
." GREEDY_STOP=" fb-stop-reason . ." GREEDY_USED=" fb-context-used .
." GREEDY_CACHE_VALID=" fb-cache-valid? .flag cr
." STREAM_LEN=" sent-len @ . ." STREAM_BYTES=" sent-len @ 0 ?do sent i + c@ . loop cr
\ complete decode of the same IDs must equal the streamed bytes
g1 g1n @ saved-decode dbuf swap sent sent-len @ bytes-eq?
." STREAM_DECODE_MATCH=" .flag cr
\ pending-token accounting: prefill 1 + one committed step
." USED_EQ_PREFILL_PLUS_ONE=" fb-context-used 2 = .flag cr

\ ---- reset and replay ---------------------------------------------------
fb-reset
2 gen-direct drop
g2 save-gen g2n !
." REPLAY_IDS=" g2 g2n @ .ids cr
." REPLAY_MATCH=" g1n @ g2n @ = g1 g2 g1n @ ids-eq? and .flag cr

\ ---- one-token limit + continuation ------------------------------------
fb-reset
1 gen-direct drop
t1 save-gen drop
." CONT_FIRST=" t1 @ . cr
1 ['] fb-continue catch ?dup if ." CONT_ERR=" err$ cr else
  t2 save-gen drop
then
." CONT_SECOND=" t2 @ . cr
." CONT_MATCH=" t1 @ g1 @ = t2 @ g1 1 cells + @ = and .flag cr

\ ---- context exhaustion ------------------------------------------------
fb-reset
1 gen-direct drop
64 ['] fb-continue catch ?dup if
  ." EXHAUST_REJECT=1 " err$ cr
else
  drop ." EXHAUST_REJECT=0" cr
then
." EXHAUST_KEEPS_VALID=" fb-cache-valid? .flag cr

\ ---- invalidate hybrid state via an existing model hook -----------------
set-probe-hook
." HOOK_INVALID=" fb-cache-valid? 0= .flag cr
1 ['] fb-continue catch ?dup if
  ." INVALID_CONT_REJECT=1" cr
else
  drop ." INVALID_CONT_REJECT=0" cr
then
set-noop-hook
fb-reset
." RESTORED_VALID=" fb-cache-valid? .flag cr
1 gen-direct drop
." RESTORED_GEN_N=" fb-last-token-count . cr

\ ---- seeded probabilistic sampling -------------------------------------
0.8e 0.95e 40 fb-sampler-prob
4242 fb-seed
fb-reset
3 gen-direct drop
g1 save-gen g1n !
." SEED1_IDS=" g1 g1n @ .ids cr
4242 fb-seed
fb-reset
3 gen-direct drop
g2 save-gen g2n !
." SEED2_IDS=" g2 g2n @ .ids cr
." SEED_MATCH=" g1n @ g2n @ = g1 g2 g1n @ ids-eq? and .flag cr
fb-sampler-greedy

\ ---- response length limit 0 then continuation is rejected -------------
fb-reset
0 gen-direct drop
." MAX0_N=" fb-last-token-count . ." MAX0_STOP=" fb-stop-reason . cr
1 ['] fb-continue catch ?dup if drop ." MAX0_CONT_REJECT=1" cr else drop ." MAX0_CONT_REJECT=0" cr then

bye-clean
;
run
