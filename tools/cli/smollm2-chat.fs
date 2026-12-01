\ Optional SmolLM2 conversation-history utility (Experiment 009B).
\ Application layer, not the neural core. Uses the existing SmolLM2 chat
\ formatting primitives from src/tokenizer.fs; does not implement inference.

16 constant CHAT-MAX-TURNS
4096 constant CHAT-TURN-CAP

Create chat-roles CHAT-MAX-TURNS cells allot
Create chat-lens  CHAT-MAX-TURNS cells allot
Create chat-texts CHAT-MAX-TURNS CHAT-TURN-CAP * allot
Create chat-sys 1024 allot
Variable chat-sys-len 0 chat-sys-len !
Variable chat-turn-count 0 chat-turn-count !

: chat-role-name$ ( role -- c-addr u ) 0= if s" user" else s" assistant" then ;
: chat-slot$ ( i -- c-addr u )
  { i }
  i 0< i chat-turn-count @ >= or if s" " exit then
  chat-texts i CHAT-TURN-CAP * +  chat-lens i cells + @ ;
: chat-system$ ( -- c-addr u ) chat-sys chat-sys-len @ ;
: chat-turn$ ( i -- c-addr u ) chat-slot$ ;
: chat-turn-role ( i -- role ) { i } chat-roles i cells + @ ;
: chat-turns ( -- n ) chat-turn-count @ ;

: chat-system! ( a n -- )
  dup 1024 > if 2drop s" chat: system prompt too long" exception throw then
  dup chat-sys-len !  chat-sys swap move ;

: chat-init ( -- )
  0 chat-turn-count !
  smollm2-default-system chat-system! ;

: chat-clear ( -- ) 0 chat-turn-count ! ;

: chat-add ( role a n -- )
  { role a n }
  n CHAT-TURN-CAP >= if s" chat: turn too long" exception throw then
  chat-turn-count @ CHAT-MAX-TURNS >= if s" chat: history full (use /new)" exception throw then
  chat-turn-count @ { idx }
  role chat-roles idx cells + !
  n chat-lens idx cells + !
  a chat-texts idx CHAT-TURN-CAP * + n move
  chat-turn-count @ 1+ chat-turn-count ! ;

: chat-pop ( -- )
  chat-turn-count @ 0> if -1 chat-turn-count +! then ;

\ Format the complete conversation and optional assistant generation prefix.
: chat-build ( dst max-len -- out-len )
  { dst maxl }
  dst chat-dst !  maxl chat-max !  0 chat-len !
  s" system" chat-system$ chat-put-turn
  chat-turn-count @ 0 do
    i chat-turn-role chat-role-name$
    i chat-turn$ chat-put-turn
  loop
  s" <:|im_start|>assistant" chat-put chat-put-nl
  chat-len @ ;
