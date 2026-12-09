\ 010C.1 — Model-independent conversation compatibility & serializer tests.
\ Verifies dynamic leading system capacity, interspersed system/developer turns,
\ stack balance (depth / fdepth), transient qchat buffer release, and diagnostics.

require ../src/chat-session.fs

Create c1-out 131072 allot
Create c1-big 2048 allot
: c1-fill-big ( -- ) 2048 0 do [char] A i 26 mod + c1-big i + c! loop ;
: check ( flag a u -- ) rot if 2drop else exception throw then ;
: .hex-byte ( b -- )
  dup 4 rshift dup 9 > if 55 + else 48 + then emit
  $0f and dup 9 > if 55 + else 48 + then emit ;
: .hex ( a n -- ) 0 ?do dup i + c@ .hex-byte loop drop ;
: emit-case ( a u -- )
  c1-out 131072 chat-build { len }
  ." CASE=" type
  ."  LEN=" len 0 .r
  ."  HEX=" c1-out len .hex cr ;

: check-stack-balance ( -- )
  depth { d0 } fdepth { fd0 }
  s" qwen38-27b" chat-select-id drop
  chat-init
  2 s" Card line 1" chat-add
  2 s" Card line 2" chat-add
  0 s" Hello" chat-add
  1 s" Hi there" chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  chat-turns 3 = s" three non-leading turns recorded" check
  chat-system-count 2 = s" two leading system messages recorded" check
  2 chat-turn-role 2 = s" trailing system turn keeps role=2" check
  chat-build-alloc { pbuf plen }
  plen 0> s" build-alloc produced prompt" check
  pbuf free throw
  chat-pop
  chat-turns 2 = s" pop removed trailing system turn" check
  chat-clear
  chat-turns 0= s" clear removed turns" check
  chat-system-count 2 = s" clear kept leading system messages" check
  chat-init
  chat-system-count 0= s" init cleared leading system messages" check
  depth d0 = s" data stack balanced" check
  fdepth fd0 = s" fp stack balanced" check
  ." STACK_BALANCE=1" cr ;

: check-large-leading ( -- )
  c1-fill-big
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  12 0 do
    2 s" Card block entry for testing dynamic leading system growth." chat-add
  loop
  2 c1-big 2048 chat-add
  0 s" Hello" chat-add
  1 s" Working." chat-add
  2 s" [Author's Note: stay brief.]" chat-add
  chat-system-count 13 = s" 13 leading system blocks supported" check
  chat-history-bytes 2700 > s" >2.7 KiB conversation bytes retained" check
  chat-build-alloc { pbuf plen }
  plen 2700 > s" >2.7 KiB serialized prompt" check
  pbuf free throw
  s" qchat-turn-cap @" evaluate 0= s" qchat turns released" check
  s" qchat-sys-cap @" evaluate 0= s" qchat sys buffer released" check
  \ Verify invalid role rejected
  3 s" bad" ['] chat-add catch 0<> s" invalid role rejected" check
  ." LARGE_LEADING_OK=1" cr ;

: run-smol ( -- )
  s" smollm2" chat-select-id drop
  chat-init
  0 s" u1" chat-add
  1 s" a1" chat-add
  2 s" [Author's Note: terse.]" chat-add
  0 s" u2" chat-add
  s" smol-interspersed" emit-case
  chat-init
  2 s" Card sys" chat-add
  1 s" Edited greeting." chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  s" smol-greeting-continue" emit-case ;

: run-q27 ( -- )
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  2 s" Card sys" chat-add
  0 s" u1" chat-add
  1 s" a1" chat-add
  2 s" [Author's Note: terse.]" chat-add
  0 s" u2" chat-add
  s" q27-interspersed" emit-case
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  2 s" Card sys" chat-add
  0 s" u1" chat-add
  1 s" a1-edited" chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  s" q27-continue" emit-case
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  2 s" Card sys" chat-add
  1 s" Greeting edited." chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  s" q27-greeting-continue" emit-case
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  2 s" Sys 1" chat-add
  2 s" Dev 2" chat-add
  0 s" u1" chat-add
  2 s" Dev mid" chat-add
  s" q27-dev-interspersed" emit-case ;

: run-q08 ( -- )
  s" qwen35-0.8b" chat-select-id drop
  chat-init
  2 s" Card sys" chat-add
  0 s" u1" chat-add
  1 s" a1-edited" chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  s" q08-continue" emit-case
  chat-init
  2 s" Card sys" chat-add
  1 s" Greeting edited." chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  ." Q08_NO_USER_CONTINUE_REJECT="
  c1-out 131072 ['] chat-build catch 0<> if 1 else drop 0 then . cr
  chat-init
  2 s" Sys 1" chat-add
  2 s" Sys 2" chat-add
  0 s" u1" chat-add
  ." Q08_MULTI_SYS_REJECT="
  c1-out 131072 ['] chat-build catch 0<> if 1 else drop 0 then . cr ;

check-stack-balance
check-large-leading
run-smol
run-q27
run-q08
." COMPAT_010C1_DONE" cr
bye
