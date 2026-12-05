\ Experiment 009I.4D.1 — UTF-8 token-piece streaming and termination behavior.

require ../forthbrain.fs

: small$ ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;
: .hex-byte ( b -- )
  dup 4 rshift dup 9 > if 55 + else 48 + then emit
  $0f and dup 9 > if 55 + else 48 + then emit ;
: .hex ( a n -- ) 0 ?do dup i + c@ .hex-byte loop drop ;

Create u-ids 4096 cells allot
Create u-piece 64 allot
Create u-full 1024 allot
Create u-buf 1024 allot
Variable u-len 0 u-len !
Variable u-nt 0 u-nt !

: u-capture ( a n -- )
  dup u-len @ + 1024 <= if
    u-buf u-len @ + swap dup u-len +! move
  else
    2drop
  then ;
' u-capture is tok-emit-fn

: u-reset ( -- ) 0 u-len ! tok-stream-reset ;

: run-utf8 ( -- )
  small$ 64 fb-open
  s" Hello 世界! 😀🚀 Family: 👨‍👩‍👧‍👦" u-ids 4096 fb-tokenize u-nt !
  ." INPUT_TOKENS=" u-nt @ . cr

  u-reset
  u-nt @ 0 do
    u-ids i cells + @ u-piece 64 0 tok-decode-piece-bytes { nb }
    ." TOKEN=" i . ." PIECE_HEX=" u-piece nb .hex cr
    u-ids i cells + @ 0 tok-stream-push
  loop
  tok-stream-finish
  ." STREAM_HEX=" u-buf u-len @ .hex cr

  u-ids u-nt @ u-full 1024 fb-decode { full-len }
  ." FULL_HEX=" u-full full-len .hex cr

  \ A truncated but valid prefix is dropped at generation termination.
  u-reset
  $f0 tok-stream-feed-byte $9f tok-stream-feed-byte $98 tok-stream-feed-byte
  tok-stream-finish
  ." FINISH_INCOMPLETE_HEX=" u-buf u-len @ .hex cr

  \ Completing the same prefix still emits the emoji exactly once.
  u-reset
  $f0 tok-stream-feed-byte $9f tok-stream-feed-byte $98 tok-stream-feed-byte
  $80 tok-stream-feed-byte
  tok-stream-finish
  ." FINISH_COMPLETE_HEX=" u-buf u-len @ .hex cr

  \ Invalid bytes keep the established replacement-character resynchronization.
  u-reset
  $80 tok-stream-feed-byte [char] O tok-stream-feed-byte [char] K tok-stream-feed-byte
  tok-stream-finish
  ." FINISH_INVALID_HEX=" u-buf u-len @ .hex cr

  fb-close ;
run-utf8
." 009I4D1_UTF8_STREAM_OK" cr
bye
