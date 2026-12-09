\ 010C.2.R — independent dynamic-buffer verification (Qwen3.5-0.8B).
\ Covers >16 KiB multibyte UTF-8, ChatML special tokens, large leading
\ instructions, repeated growth/reuse, rejected-then-valid input, unloading and
\ replacement, byte-length vs token-count handling, and remaining fixed limits.
\ All inputs are synthetic.

require /Users/<user>/dev/FORTHBrain/forthbrain.fs
require /Users/<user>/dev/FORTHBrain/src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else type cr -999 exception throw then ;
: m-qwen08 ( -- a u )
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" ;

0 Value db-text  0 Value db-dec  0 Value db-ids
: db-alloc ( -- )
  1048592          allocate throw to db-text
  1048592          allocate throw to db-dec
  400000 cells     allocate throw to db-ids ;

: db-fill ( len -- ) { len | pos rem }
  0 to pos
  begin pos len < while
    len pos - to rem
    rem 14 >= if
      s" Hello 世界! " db-text pos + swap move
      pos 14 + to pos
    else
      [char] a db-text pos + c!
      pos 1+ to pos
    then
  repeat ;

: db-fill-word ( len -- ) { len | pos }
  0 to pos
  begin pos len < while [char] x db-text pos + c! pos 1+ to pos repeat ;

: db-encode ( len -- nt ) { len }
  len db-fill
  s" <|im_start|>user" db-text swap move
  10 db-text 16 + c!
  s" <|im_end|>" db-text len 12 - + swap move
  db-text len db-ids 400000 1 0 tok-encode ;

: db-roundtrip ( len nt -- ) { len nt }
  db-ids nt db-dec 1048592 1 tok-decode { dlen }
  dlen len = s" D roundtrip byte length matches input" check
  db-text len db-dec len compare 0=
    s" D roundtrip bytes exact (no truncation)" check ;

: db-has? ( a u na nu -- flag ) search if 2drop true else 2drop false then ;

\ ---------------------------------------------------------------------------
: d1-large-multibyte-and-specials ( -- )
  depth { d0 } fdepth { fd0 }
  m-qwen08 brain-open
  tok-init
  tok-pt-cap @ TOK-PT-INIT-CAP = s" D1 initial tok-pt-cap" check
  20000 db-encode { nt }
  nt 0> s" D1 20 KiB encoded" check
  nt 20000 < s" D1 token count below byte length (multibyte)" check
  tok-pt-cap @ 20000 >= s" D1 pre-tokenizer grew past 16 KiB" check
  20000 nt db-roundtrip
  ." D1 bytes=20000 tokens=" nt . ."  cap=" tok-pt-cap @ . cr
  depth d0 = s" D1 data stack balanced" check
  fdepth fd0 = s" D1 fp stack balanced" check
  ." D1_OK=1" cr ;

\ ---------------------------------------------------------------------------
: d2-growth-and-reuse ( -- )
  tok-pt-cap @ { cap1 }
  65536 db-encode { nt64 }
  nt64 5000 > s" D2 64 KiB encoded >5000 tokens" check
  tok-pt-cap @ { cap2 }
  cap2 cap1 > s" D2 capacity grew" check
  65536 nt64 db-roundtrip
  \ reuse with a smaller input: capacity must not shrink, output must be exact
  4000 db-encode { nt4 }
  tok-pt-cap @ cap2 = s" D2 capacity retained across smaller reuse" check
  4000 nt4 db-roundtrip
  \ grow again past the previous high-water mark
  100000 db-encode { nt100 }
  tok-pt-cap @ cap2 >= s" D2 capacity grew again" check
  100000 nt100 db-roundtrip
  ." D2 caps: " cap1 . cap2 . tok-pt-cap @ . cr
  ." D2_OK=1" cr ;

\ ---------------------------------------------------------------------------
: d3-rejected-then-valid ( -- )
  db-text TOK-MAX-INPUT 1+ db-fill
  db-text TOK-MAX-INPUT 1+ db-ids 400000 1 0 ['] tok-encode catch
    >r 2drop 2drop 2drop r> { code }
  code 0<> s" D3 >TOK-MAX-INPUT rejected" check
  tok-pt-cap @ 0> s" D3 rejection preserved tokenizer buffers" check
  30000 db-encode { nt }
  nt 0> s" D3 valid input after rejection" check
  30000 nt db-roundtrip
  ." D3_OK=1" cr ;

\ ---------------------------------------------------------------------------
: d4-remaining-fixed-word-limit ( -- )
  \ A single pre-token word longer than TOK-MAX-WORD (4096 bytes).
  5000 db-fill-word
  db-text 5000 db-ids 400000 1 0 ['] tok-encode catch
    >r 2drop 2drop 2drop r> { code }
  code 0<> s" D4 single >TOK-MAX-WORD word rejected" check
  ." D4 word-limit diagnostic: " code error$ type cr
  \ state must remain usable
  2000 db-fill-word
  db-text 2000 db-ids 400000 1 0 tok-encode { n2 }
  n2 0> s" D4 usable after word-limit rejection" check
  db-ids n2 db-dec 1048592 1 tok-decode 2000 =
    s" D4 post-rejection decode byte length exact" check
  ." D4_OK=1" cr ;

\ ---------------------------------------------------------------------------
: d5-unload-and-replacement ( -- )
  tok-free
  ." D5a" cr
  tok-pt-cap @ 0= s" D5 tok-free clears tok-pt-cap" check
  tok-mem-usage 0= s" D5 tok-free clears tok-mem-usage" check
  tok-init
  ." D5b" cr
  tok-pt-cap @ TOK-PT-INIT-CAP = s" D5 re-init restores initial capacity" check
  20000 db-encode
  ." D5c" cr
  20000 over db-roundtrip
  ." D5d" cr
  tok-free
  brain-close
  ." D5e" cr
  m-qwen08 brain-open
  tok-init
  ." D5f" cr
  20000 db-encode
  ." D5g" cr
  20000 over db-roundtrip
  ." D5h" cr
  tok-free
  brain-close
  ." D5_OK=1" cr ;

\ ---------------------------------------------------------------------------
: d6-chat-large-leading-and-interspersed ( -- )
  depth { d0 } fdepth { fd0 }
  s" qwen38-27b" chat-select-id drop
  chat-init
  chat-system-count 0= s" D6 clean session" check
  \ 12 leading system/developer messages, 2000 bytes each (>8 messages, >1 KiB)
  12 0 ?do
    2000 db-fill-word
    s" LEADMARK" db-text 1990 + swap move
    2 db-text 2000 chat-add
  loop
  chat-system-count 12 = s" D6 twelve leading system messages stored" check
  chat-turns 0= s" D6 no turns yet" check
  300 db-fill-word
  0 db-text 300 chat-add
  300 db-fill-word
  1 db-text 300 chat-add
  \ interspersed system/developer turn after turns
  400 db-fill-word
  s" MIDMARK!" db-text 390 + swap move
  2 db-text 400 chat-add
  300 db-fill-word
  0 db-text 300 chat-add
  chat-turns 4 = s" D6 interspersed system turn stored in turn order" check
  2 chat-turn-role 2 = s" D6 turn 2 is role=2" check
  chat-system-count 12 = s" D6 leading count unchanged by interspersed turn" check
  chat-build-alloc { buf len }
  len chat-build-bound <= s" D6 built length within bound" check
  buf len s" MIDMARK!" db-has? s" D6 interspersed system content present" check
  buf len s" LEADMARK" db-has? s" D6 leading system content present" check
  buf free throw
  \ an undersized destination must be rejected, never silently truncated
  len 10 - { small }
  small allocate throw { sbuf }
  sbuf small ['] chat-build catch >r 2drop r> { code }
  code 0<> s" D6 undersized build buffer rejected" check
  ." D6 undersized diagnostic: " code error$ type cr
  sbuf free throw
  chat-turns 4 = s" D6 rejected build left conversation untouched" check
  \ chat-clear retains the leading system prompt; chat-init releases it
  chat-clear
  chat-turns 0= s" D6 chat-clear clears turns" check
  chat-system-count 12 = s" D6 chat-clear retains leading system prompt" check
  chat-init
  chat-system-count 0= s" D6 chat-init releases leading system prompt" check
  depth d0 = s" D6 data stack balanced" check
  fdepth fd0 = s" D6 fp stack balanced" check
  ." D6_OK=1" cr ;

\ ---------------------------------------------------------------------------
: d7-engine-text-and-chat-paths ( -- )
  m-qwen08 8192 fb-load
  fb-context-capacity 8192 = s" D7 capacity 8192" check
  20000 db-fill
  db-text 20000 4 fb-generate-text { ng }
  ng 0> s" D7 fb-generate-text over 16 KiB" check
  ." D7 fb-generate-text generated=" ng . cr
  20000 db-fill
  s" sys-" db-text swap move
  db-text 20000 { sa su }
  4000 db-fill
  db-text 4000 { ua uu }
  sa su ua uu 4 generate-chat-sys-cached { ng2 }
  ng2 0> s" D7 generate-chat-sys-cached over 16 KiB" check
  ." D7 generate-chat-sys-cached generated=" ng2 . cr
  fb-close
  ." D7_OK=1" cr ;

\ ---------------------------------------------------------------------------
db-alloc
d1-large-multibyte-and-specials
d2-growth-and-reuse
d3-rejected-then-valid
d4-remaining-fixed-word-limit
d5-unload-and-replacement
d6-chat-large-leading-and-interspersed
d7-engine-text-and-chat-paths
." DYNAMIC_BUFFER_PROBE_DONE" cr
bye
