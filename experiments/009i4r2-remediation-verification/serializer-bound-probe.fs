\ R9: exercise the size calculation with synthetic length metadata only.
require ../../src/chat-session.fs

: checked-sum-example ( -- ) CHAT-MAX-CELL 1 chat-checked+ drop ;
: check-history-bound ( -- )
  0 s" a" chat-add
  1 s" b" chat-add
  0 s" c" chat-add
  \ Each simulated operand is positive. The unsigned sum is 2^64 + 1.
  \ Do not serialize, dereference text, or allocate from these fake lengths.
  CHAT-MAX-CELL 0 chat-turn-rec cell+ !
  CHAT-MAX-CELL 1 chat-turn-rec cell+ !
  3 2 chat-turn-rec cell+ !
  ." RAW_HISTORY_BYTES=" chat-history-bytes . cr
  ." BUILD_BOUND=" chat-build-bound . cr
  3 0 do 1 i chat-turn-rec cell+ ! loop
  chat-clear ;

chat-init
." CHECKED_ADD_REJECTS=" ' checked-sum-example catch 0<> abs . cr
check-history-bound
bye
