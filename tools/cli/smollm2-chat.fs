\ Optional SmolLM2 conversation-history utility (Experiment 009B).
\ Application layer, not the neural core. Uses the existing SmolLM2 chat
\ formatting primitives from src/tokenizer.fs; does not implement inference.
\ Experiment 009I.4D.1: dynamic turn metadata and per-message text storage.

1024 constant CHAT-SYS-CAP
3 constant CHAT-TURN-REC-CELLS
8 constant CHAT-INITIAL-TURNS
1 cell 8 * 1- lshift 1- constant SMOLLM2-CHAT-MAX-CELL
: smollm2-chat-turn-max-cap ( -- n )
  SMOLLM2-CHAT-MAX-CELL CHAT-TURN-REC-CELLS cells / ;

0 Value chat-turn-recs
Variable chat-turn-cap 0 chat-turn-cap !
Create chat-sys CHAT-SYS-CAP allot
Variable chat-sys-len 0 chat-sys-len !
Variable chat-turn-count 0 chat-turn-count !

: chat-role-name$ ( role -- c-addr u ) 0= if s" user" else s" assistant" then ;
: chat-turn-rec ( i -- addr ) CHAT-TURN-REC-CELLS * cells chat-turn-recs + ;
: chat-turn-role ( i -- role )
  { i }
  i 0< i chat-turn-count @ >= or if -1 exit then
  i chat-turn-rec @ ;
: chat-turn$ ( i -- c-addr u )
  { i }
  i 0< i chat-turn-count @ >= or if s" " exit then
  i chat-turn-rec 2 cells + @  i chat-turn-rec cell+ @ ;
: chat-system$ ( -- c-addr u ) chat-sys chat-sys-len @ ;
: chat-turns ( -- n ) chat-turn-count @ ;
: chat-turn-capacity ( -- n ) chat-turn-cap @ ;

: chat-turn-grow ( need -- )
  dup 0< if drop s" chat: negative turn capacity request" exception throw then
  dup smollm2-chat-turn-max-cap > if
    drop s" chat: turn capacity overflow" exception throw
  then
  dup chat-turn-cap @ <= if drop exit then
  { need | newcap new }
  chat-turn-cap @ 0= if
    CHAT-INITIAL-TURNS
  else
    chat-turn-cap @ dup smollm2-chat-turn-max-cap 2/ > if
      drop s" chat: turn capacity overflow" exception throw
    then
    2*
  then to newcap
  need newcap > if need to newcap then
  newcap CHAT-TURN-REC-CELLS * cells allocate throw to new
  chat-turn-recs 0<> if
    chat-turn-recs new chat-turn-cap @ CHAT-TURN-REC-CELLS * cells move
    chat-turn-recs free throw
  then
  new to chat-turn-recs
  newcap chat-turn-cap ! ;

: chat-system! ( a n -- )
  dup CHAT-SYS-CAP > if 2drop s" chat: system prompt too long" exception throw then
  dup chat-sys-len !  chat-sys swap move ;

: chat-clear ( -- )
  chat-turn-count @ 0 ?do
    i chat-turn-rec 2 cells + @ ?dup if free drop then
  loop
  chat-turn-recs ?dup if free drop then
  0 to chat-turn-recs
  0 chat-turn-cap !
  0 chat-turn-count ! ;

: chat-init ( -- )
  chat-clear
  smollm2-default-system chat-system! ;

: chat-add ( role a n -- )
  { role a n | idx text }
  n 0< if s" chat: negative turn length" exception throw then
  chat-turn-count @ 1+ chat-turn-grow
  chat-turn-count @ to idx
  n 0= if 1 else n then allocate throw to text
  a text n move
  role idx chat-turn-rec !
  n    idx chat-turn-rec cell+ !
  text idx chat-turn-rec 2 cells + !
  chat-turn-count @ 1+ chat-turn-count ! ;

: chat-pop ( -- )
  chat-turn-count @ 0> if
    chat-turn-count @ 1- { idx }
    idx chat-turn-rec 2 cells + @ ?dup if free drop then
    idx chat-turn-rec 2 cells + 0 swap !
    idx chat-turn-rec cell+ 0 swap !
    idx chat-turn-rec 0 swap !
    idx chat-turn-count !
  then ;

\ Format the complete conversation and optional assistant generation prefix.
: chat-build ( dst max-len -- out-len )
  { dst maxl }
  dst chat-dst !  maxl chat-max !  0 chat-len !
  s" system" chat-system$ chat-put-turn
  chat-turn-count @ 0 do
    i chat-turn-role chat-role-name$
    i chat-turn$ chat-put-turn
  loop
  s" <" chat-put s" |im_start|>assistant" chat-put chat-put-nl
  chat-len @ ;
