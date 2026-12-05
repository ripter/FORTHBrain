\ FORTHBrain 009I.4R.3 — checked chat-history-bytes accumulation regression.
\
\ The R9 remediation left `chat-history-bytes` as an unchecked raw sum; the
\ derived bound arithmetic used checked add/multiply but could not see a wrap
\ that happened upstream. The accumulation itself is now checked:
\   - ordinary accumulation produces exactly the same values as the raw sum,
\   - a synthetic pre-wrapped record length makes `chat-history-bytes` throw
\     instead of silently returning a wrapped sum.

require ../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

: probe-history ( -- err ) ['] chat-history-bytes catch ;

chat-init

\ --- Part 1: ordinary accumulation matches a raw reference sum ---------------
: raw-sum ( -- n )
  chat-sys-len @
  chat-turns 0 ?do i chat-turn-len + loop ;

0 s" system prompt" chat-system!
0 s" hello" chat-add
1 s" hi there" chat-add
0 s" what is 2+2?" chat-add
1 s" 4" chat-add
0 s" UTF-8: \u00e9\u00e8\u00ea" chat-add

chat-history-bytes raw-sum =
  s" ordinary accumulation equals the raw sum" check
." HISTORY_BYTES=" chat-history-bytes . cr
chat-history-bytes 32 > s" accumulated bytes are sensible" check

\ --- Part 2: synthetic wrap is rejected at the accumulation site --------------
\ Fabricate two record lengths of CHAT-MAX-CELL without allocating text
\ (the serializer-bound probe pattern); a raw sum would silently wrap.
: check-wrap-rejection ( -- )
  CHAT-MAX-CELL 0 chat-turn-rec cell+ !
  CHAT-MAX-CELL 1 chat-turn-rec cell+ !
  probe-history { err }
  err 0<> s" pre-wrapped record lengths rejected by checked accumulation" check
  ." CHECKED_REJECT_CODE=" err . cr ;

check-wrap-rejection
chat-clear

\ --- Part 3: cleared session keeps only the system bytes ----------------------
chat-history-bytes chat-sys-len @ =
  s" cleared conversation accounts system bytes only" check

." 009I4R3_CHAT_HISTORY_BYTES_OK" cr
mark
bye
