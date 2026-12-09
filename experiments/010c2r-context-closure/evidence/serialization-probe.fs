\ 010C.2.R — conversation serialization probe (run with cwd = a checkout root).
\ Writes two serializations:
\   ser-leading.txt  — leading-only ordinary conversation (must be byte-identical
\                      between the pre-010C.1 baseline and HEAD)
\   ser-interspersed.txt — conversation with interspersed system/developer turns
\                      (HEAD only; the baseline rejects these by design)

require forthbrain.fs
require src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else type cr -999 exception throw then ;

0 Value sp-buf

: sp-write ( a n fa fu -- ) { a n fa fu | fh }
  fa fu w/o create-file throw to fh
  a n fh write-file throw
  fh close-file throw ;

: sp-fill ( len -- ) { len | pos }
  0 to pos
  begin pos len < while [char] S sp-buf pos + c! pos 1+ to pos repeat ;

: sp-build-leading ( -- )
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  900 sp-fill
  2 sp-buf 900 chat-add
  0 s" First user question." chat-add
  1 s" First assistant answer." chat-add
  0 s" Second user question." chat-add
  chat-build-alloc { b l }
  l 0> s" leading build produced output" check
  b l s" build/tmp/010c2r/data/ser-leading.txt" sp-write
  ." SER_LEADING_LEN=" l . cr
  b free throw ;

: sp-build-interspersed ( -- )
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  900 sp-fill
  2 sp-buf 900 chat-add
  0 s" U1" chat-add
  1 s" A1" chat-add
  2 s" [Continue your last message without repeating its original content.]" chat-add
  0 s" U2" chat-add
  1 s" A2" chat-add
  2 s" [Author's Note: stay in character.]" chat-add
  0 s" U3" chat-add
  chat-build-alloc { b l }
  l 0> s" interspersed build produced output" check
  b l s" build/tmp/010c2r/data/ser-interspersed.txt" sp-write
  ." SER_INTERSPERSED_LEN=" l . cr
  b free throw ;

: sp-main ( -- )
  4096 allocate throw to sp-buf
  sp-build-leading
  ['] sp-build-interspersed catch ?dup if
    ." SER_INTERSPERSED_REJECTED=" . cr
    ." SER_INTERSPERSED_DIAGNOSTIC=" error$ type cr
  then
  ." SER_PROBE_DONE" cr ;

sp-main
bye
