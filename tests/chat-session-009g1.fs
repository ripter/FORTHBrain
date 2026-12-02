\ 009G.1 — reusable chat session + selective serializer evidence driver.
\ Loads only src/chat-session.fs (no CLI, no tokenizer, no neural execution).

require ../src/chat-session.fs

Create obuf 131072 allot
Create tbuf 16384 allot
Create mbuf 16384 allot
Variable olen
Variable tfd

: slurp ( a u -- a n )
  r/o open-file throw tfd !
  tbuf 16384 tfd @ read-file throw
  tfd @ close-file throw
  tbuf swap ;

: .hex-byte ( b -- )
  dup 4 rshift dup 9 > if 55 + else 48 + then emit
  $0f and dup 9 > if 55 + else 48 + then emit ;
: .hex ( a n -- ) 0 ?do dup i + c@ .hex-byte loop drop ;

: emit-case ( a n -- )
  obuf 131072 chat-build olen !
  ." CASE=" 2dup type
  ." LEN=" olen @ .
  ." HEX=" obuf olen @ .hex cr 2drop ;

: flag. ( f -- ) if 1 . else 0 . then ;
: reject? ( n id -- flag ) ['] chat-setting! catch 0<> ;
: cap. ( id -- ) chat-capability? flag. ;

: select-corrupt ( -- flag )
  s" chat/templates/smollm2.txt" slurp { a n }
  a mbuf n move
  mbuf n 1- + dup c@ 1+ swap c!
  mbuf n ['] chat-select-template catch 0<> ;

: select-short ( -- flag )
  s" chat/templates/smollm2.txt" slurp { a n }
  a mbuf n move
  mbuf n 1- ['] chat-select-template catch 0<> ;

\ ---- no CLI / no neural engine loaded -------------------------------------
: check-standalone ( -- )
  ." CLI_ABSENT=" s" cli-main" find-name 0= if 1 else 0 then . cr
  ." ENGINE_ABSENT=" s" fb-open" find-name 0= if 1 else 0 then . cr
  ." NO_SELECT_BUILD_REJECT="
  obuf 131072 ['] chat-build catch 0<> flag. cr
  ." UNKNOWN_ID_REJECT="
  s" no-such-serializer" ['] chat-select-id catch 0<> flag. cr ;

\ ---- SmolLM2 ChatML -------------------------------------------------------
: smol-cases ( -- )
  s" smollm2" chat-select-id drop
  ." ACTIVE_SMOLLM2=" chat-active-id type cr
  ." SMOLLM2_DEFAULT_CAP=" 0 cap. cr
  ." SMOLLM2_THINKING_CAP=" 1 cap. cr
  ." SMOLLM2_THINKING_REJECT=" 1 0 reject? flag. cr
  chat-init
  0 s" Hello" chat-add
  s" smol-user" emit-case
  chat-init
  s" sys" chat-system! 0 s" u1" chat-add 1 s" a1" chat-add 0 s" u2" chat-add
  s" smol-multi" emit-case
  chat-init
  0 s"    spaced  " chat-add
  s" smol-space" emit-case
  chat-init
  2 s"    A  " chat-add 2 s"   B " chat-add 0 s" u" chat-add
  s" smol-sys2-space" emit-case ;

\ ---- Qwen3.5-0.8B ---------------------------------------------------------
: q08-cases ( -- )
  s" qwen35-0.8b" chat-select-id drop
  ." ACTIVE_Q08=" chat-active-id type cr
  ." Q08_THINKING_CAP=" 1 cap. cr
  ." Q08_EFFORT_CAP=" 2 cap. cr
  ." Q08_PRESERVE_CAP=" 3 cap. cr
  ." Q08_EFFORT_REJECT=" 0 1 reject? flag. cr
  ." Q08_PRESERVE_REJECT=" 0 2 reject? flag. cr
  chat-init
  2 s" A" chat-add 2 s" B" chat-add 0 s" u" chat-add
  ." Q08_MULTISYS_REJECT="
  obuf 131072 ['] chat-build catch 0<> flag. cr
  chat-init
  0 s" Hello, 世界!" chat-add
  s" q08-user-nothink" emit-case
  chat-init
  1 CHAT-SET-THINKING chat-setting!
  0 s" Hello" chat-add
  s" q08-user-think" emit-case
  chat-init
  2 s" You are helpful." chat-add 0 s" Hello" chat-add
  s" q08-system" emit-case
  chat-init
  0 s" u1" chat-add 1 s" a1" chat-add 0 s" u2" chat-add
  s" q08-multi-historical" emit-case
  chat-init
  0 s" u1" chat-add 1 s" a1" chat-add
  s" q08-trailing-assistant" emit-case
  chat-init
  2 s"  leading and trailing  " chat-add
  0 s"   hello   " chat-add
  s" q08-trim" emit-case
  \ Explicit unsupported cases.
  chat-init
  ." Q08_NO_USER_REJECT="
  obuf 131072 ['] chat-build catch 0<> flag. cr
  chat-init
  0 s" u" chat-add 1 s" a</think>b" chat-add
  ." Q08_REASONING_REJECT="
  obuf 131072 ['] chat-build catch 0<> flag. cr ;

\ ---- Qwen3.8-27B (reuses Experiment 009D serializer) ----------------------
: q27-cases ( -- )
  ." QWEN27_WORD_BEFORE_SELECT=" s" qchat-build" find-name 0<> if 1 else 0 then . cr
  s" qwen38-27b" chat-select-id drop
  ." ACTIVE_Q27=" chat-active-id type cr
  ." Q27_THINKING_CAP=" 1 cap. cr
  ." Q27_EFFORT_CAP=" 2 cap. cr
  ." Q27_PRESERVE_CAP=" 3 cap. cr
  ." Q27_EFFORT_INVALID_REJECT=" 3 1 reject? flag. cr
  ." Q27_THINKING_INVALID_REJECT=" 2 0 reject? flag. cr
  chat-init
  2 s" You are helpful." chat-add 2 s" Be concise." chat-add
  0 s" Hello, 世界!" chat-add
  0 CHAT-SET-THINKING chat-setting!
  s" q27-sys2-nothink" emit-case
  chat-init
  0 s" Hello, 世界!" chat-add
  0 CHAT-SET-THINKING chat-setting!
  s" q27-user-nothink" emit-case
  chat-init 1 CHAT-SET-THINKING chat-setting! 0 CHAT-SET-EFFORT chat-setting!
  0 s" Hello" chat-add s" q27-think-xhigh" emit-case
  chat-init 1 CHAT-SET-THINKING chat-setting! 1 CHAT-SET-EFFORT chat-setting!
  0 s" Hello" chat-add s" q27-think-medium" emit-case
  chat-init 1 CHAT-SET-THINKING chat-setting! 2 CHAT-SET-EFFORT chat-setting!
  0 s" Hello" chat-add s" q27-think-low" emit-case
  chat-init 0 CHAT-SET-THINKING chat-setting!
  2 s"    A  " chat-add 2 s"   B " chat-add 0 s" u" chat-add
  s" q27-sys2-space" emit-case
  chat-init 0 CHAT-SET-THINKING chat-setting!
  2 s" sys" chat-add 0 s" u1" chat-add 1 s" a1" chat-add 0 s" u2" chat-add
  s" q27-multi" emit-case
  chat-init 0 CHAT-SET-THINKING chat-setting! 0 CHAT-SET-PRESERVE chat-setting!
  2 s" sys" chat-add 0 s" u1" chat-add 1 s" a1" chat-add 0 s" u2" chat-add
  s" q27-multi-nopreserve" emit-case
  chat-init 0 CHAT-SET-THINKING chat-setting!
  2 s"  leading and trailing  " chat-add 0 s"   hello   " chat-add
  s" q27-trim" emit-case ;

\ ---- exact template identity selection -----------------------------------
: identity-cases ( -- )
  ." SEL_BY_TEMPLATE_SMOLLM2="
  s" chat/templates/smollm2.txt" slurp chat-select-template flag.
  ." ACTIVE=" chat-active-id type cr
  ." SEL_BY_TEMPLATE_Q08="
  s" chat/templates/qwen35-0.8b.txt" slurp chat-select-template flag.
  ." ACTIVE=" chat-active-id type cr
  ." SEL_BY_TEMPLATE_Q27="
  s" chat/templates/qwen38-27b.txt" slurp chat-select-template flag.
  ." ACTIVE=" chat-active-id type cr
  ." CORRUPT_REJECT=" select-corrupt flag. cr
  ." SHORT_REJECT=" select-short flag. cr ;

: run ( -- )
  check-standalone
  smol-cases
  q08-cases
  q27-cases
  identity-cases
  ." CHAT_SESSION_DONE" cr ;

run
bye
