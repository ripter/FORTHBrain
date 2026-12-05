\ FORTHBrain Experiment 009G.1 — model-independent chat sessions.
\
\ This is a reusable capability. It contains no CLI, application, tokenizer, or
\ neural-execution state. Applications own a session; serializers are formatting
\ packages selected from exact GGUF chat-template bytes and loaded on demand.
\
\ Session state
\   chat-init                     clear turns/system/settings and apply the
\                                 selected serializer's defaults
\   chat-clear                    clear turns only
\   chat-system! ( a n -- )       replace the system prompt (raw bytes)
\   chat-system$ ( -- a n )       merged system buffer (compatibility)
\   chat-system-set? ( -- flag )
\   chat-system-count ( -- n )    leading system/developer message count
\   chat-system-turn$ ( i -- a n ) one recorded leading system message
\   chat-add ( role a n -- )      0=user, 1=assistant, 2=system/developer
\   chat-pop
\   chat-turns ( -- n )
\   chat-turn-role ( i -- role )
\   chat-turn$ ( i -- a n )
\   chat-turn-capacity ( -- n )   currently allocated turn slots
\   chat-history-bytes ( -- n )   stored system + turn text bytes
\   chat-build-alloc ( -- a n )   allocate a sufficient build buffer; caller frees
\
\ Conversation turns and their text are dynamically allocated. There is no
\ fixed message-count or per-message byte limit. `chat-clear`/`chat-init`
\ release every turn allocation. `chat-pop` releases only the popped turn.
\ The system/developer buffer remains a bounded 1 KiB merged compatibility
\ buffer with at most 8 leading messages; that limit is independent of ordinary
\ conversation growth. Serializer output buffers are application-owned.
\
\ Settings (generic; unsupported settings are rejected)
\   CHAT-SET-THINKING  CHAT-SET-EFFORT  CHAT-SET-PRESERVE
\   chat-setting! ( n id -- )     throws if the selected serializer does not
\                                 support the setting or the value is invalid
\   chat-setting@ ( id -- n )
\   chat-setting-supported? ( id -- flag )
\   chat-capability? ( cap-id -- flag )
\
\ Serializer selection (exact template identity)
\   chat-select-template ( a n -- changed? )   a n are exact GGUF template bytes
\   chat-select-id ( a n -- changed? )         explicit id (tests/tools/default)
\   chat-active-id ( -- a n )
\   chat-build ( dst max -- len )              rejects when none is selected
\
\ Serializer packages register themselves via chat-register; they never depend
\ on CLI code. The catalog lives in chat/catalog.txt and is data only.

1024 constant CHAT-SYS-CAP

\ ---- generic conversation state -------------------------------------------
\ One growable metadata array holds (role, byte-length, text-address) per turn.
\ Text storage is allocated at the exact message length. The default Gforth heap
\ is used, so allocation failure throws before the conversation is modified.

3 constant CHAT-TURN-REC-CELLS
8 constant CHAT-INITIAL-TURNS
1 cell 8 * 1- lshift 1- constant CHAT-MAX-CELL
: chat-checked+ ( a b -- c )
  { a b }
  a 0< b 0< or if s" chat: serializer size overflow" exception throw then
  a b + dup a < if s" chat: serializer size overflow" exception throw then ;
: chat-checked* ( a b -- c )
  { a b }
  a 0< b 0< or if s" chat: serializer size overflow" exception throw then
  b 0= if 0 exit then
  a CHAT-MAX-CELL b / > if s" chat: serializer size overflow" exception throw then
  a b * ;
: chat-turn-max-cap ( -- n ) CHAT-MAX-CELL CHAT-TURN-REC-CELLS cells / ;

0 Value chat-turn-recs
Variable chat-turn-cap 0 chat-turn-cap !
Create chat-sys CHAT-SYS-CAP allot
Variable chat-sys-len 0 chat-sys-len !
Variable chat-sys-set 0 chat-sys-set !
8 constant CHAT-MAX-SYS-MESSAGES
Create chat-sys-msg-a CHAT-MAX-SYS-MESSAGES cells allot
Create chat-sys-msg-n CHAT-MAX-SYS-MESSAGES cells allot
Variable chat-sys-msg-count 0 chat-sys-msg-count !
Variable chat-turn-count 0 chat-turn-count !

: chat-turns ( -- n ) chat-turn-count @ ;
: chat-system$ ( -- a n ) chat-sys chat-sys-len @ ;
: chat-system-set? ( -- flag ) chat-sys-set @ 0<> ;
: chat-system-count ( -- n ) chat-sys-msg-count @ ;
: chat-system-turn$ ( i -- a n )
  { i }
  i 0< i chat-sys-msg-count @ >= or if s" " exit then
  chat-sys-msg-a i cells + @  chat-sys-msg-n i cells + @ ;
: chat-turn-rec ( i -- addr )
  CHAT-TURN-REC-CELLS * cells chat-turn-recs + ;
: chat-turn-role ( i -- role )
  dup 0< over chat-turn-count @ >= or if drop -1 exit then
  chat-turn-rec @ ;
: chat-turn-len ( i -- n )
  chat-turn-rec cell+ @ ;
: chat-turn-addr ( i -- a )
  chat-turn-rec 2 cells + @ ;
: chat-turn$ ( i -- a n )
  { i }
  i 0< i chat-turn-count @ >= or if s" " exit then
  i chat-turn-addr  i chat-turn-len ;
: chat-turn-capacity ( -- n ) chat-turn-cap @ ;
: chat-history-bytes ( -- n )
  chat-sys-len @  chat-turns 0 ?do i chat-turn-len chat-checked+ loop ;

\ Grow the metadata array before adding a turn. A failed allocation leaves the
\ previous array and all existing turn text untouched.
: chat-turn-grow ( need -- )
  dup 0< if drop s" chat: negative turn capacity request" exception throw then
  dup chat-turn-max-cap > if drop s" chat: turn capacity overflow" exception throw then
  dup chat-turn-cap @ <= if drop exit then
  { need | newcap new }
  chat-turn-cap @ 0= if
    CHAT-INITIAL-TURNS
  else
    chat-turn-cap @ dup chat-turn-max-cap 2/ > if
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
  dup chat-sys-len !  chat-sys swap move
  chat-sys chat-sys-msg-a !
  chat-sys-len @ chat-sys-msg-n !
  1 chat-sys-msg-count !
  1 chat-sys-set ! ;

: chat-system-append ( a n -- )
  { a n | idx }
  chat-sys-msg-count @ CHAT-MAX-SYS-MESSAGES >= if
    s" chat: too many system messages" exception throw
  then
  chat-sys-len @ n + 1+ CHAT-SYS-CAP > if s" chat: system prompt too long" exception throw then
  chat-sys-msg-count @ to idx
  chat-sys-set @ if 10 chat-sys chat-sys-len @ + c! 1 chat-sys-len +! then
  chat-sys chat-sys-len @ + chat-sys-msg-a idx cells + !
  n chat-sys-msg-n idx cells + !
  a chat-sys chat-sys-len @ + n move
  chat-sys-len @ n + chat-sys-len !
  chat-sys-msg-count @ 1+ chat-sys-msg-count !
  1 chat-sys-set ! ;

: chat-add ( role a n -- )
  { role a n | idx text }
  role 2 = if
    chat-turn-count @ 0<> if
      s" chat: system/developer message must be leading" exception throw
    then
    a n chat-system-append
  else
    role 0<> role 1 <> and if s" chat: role must be user or assistant" exception throw then
    n 0< if s" chat: negative turn length" exception throw then
    chat-turn-count @ 1+ chat-turn-grow
    chat-turn-count @ to idx
    n 0= if 1 else n then allocate throw to text
    a text n move
    role idx chat-turn-rec !
    n    idx chat-turn-rec cell+ !
    text idx chat-turn-rec 2 cells + !
    chat-turn-count @ 1+ chat-turn-count !
  then ;

: chat-pop ( -- )
  chat-turn-count @ 0> if
    chat-turn-count @ 1- { idx }
    idx chat-turn-addr ?dup if free drop then
    idx chat-turn-rec 2 cells + 0 swap !
    idx chat-turn-rec cell+ 0 swap !
    idx chat-turn-rec 0 swap !
    idx chat-turn-count !
  then ;

: chat-clear ( -- )
  chat-turn-count @ 0 ?do
    i chat-turn-addr ?dup if free drop then
  loop
  chat-turn-recs ?dup if free drop then
  0 to chat-turn-recs
  0 chat-turn-cap !
  0 chat-turn-count ! ;

\ ---- settings --------------------------------------------------------------

0 constant CHAT-SET-THINKING
1 constant CHAT-SET-EFFORT
2 constant CHAT-SET-PRESERVE
3 constant CHAT-SET-COUNT

0 constant CHAT-CAP-DEFAULT-SYSTEM
1 constant CHAT-CAP-THINKING
2 constant CHAT-CAP-EFFORT
3 constant CHAT-CAP-PRESERVE
4 constant CHAT-CAP-COUNT

Create chat-settings CHAT-SET-COUNT cells allot

\ ---- serializer registry ---------------------------------------------------

8 constant CHAT-MAX-SERIALIZERS

Create chat-ser-id-a CHAT-MAX-SERIALIZERS cells allot
Create chat-ser-id-n CHAT-MAX-SERIALIZERS cells allot
Create chat-ser-build CHAT-MAX-SERIALIZERS cells allot
Create chat-ser-init  CHAT-MAX-SERIALIZERS cells allot
Create chat-ser-set   CHAT-MAX-SERIALIZERS cells allot
Create chat-ser-cap   CHAT-MAX-SERIALIZERS cells allot
Variable chat-ser-count 0 chat-ser-count !
Variable chat-active -1 chat-active !
Create chat-active-buf 64 allot
Variable chat-active-len 0 chat-active-len !

: chat-string-eq? ( a u b v -- flag )
  { a u b v }
  u v = if a u b v compare 0= else false then ;

: chat-find-registered ( a u -- idx | -1 )
  { a u }
  chat-ser-count @ 0 ?do
    a u i cells chat-ser-id-a + @ i cells chat-ser-id-n + @ chat-string-eq?
    if i unloop exit then
  loop -1 ;

: chat-register ( id-a id-n build-xt init-xt settings-mask caps-mask -- )
  { ia iu bx ix sm cm | idx }
  ia iu chat-find-registered dup 0>= if
    to idx
  else
    drop
    chat-ser-count @ CHAT-MAX-SERIALIZERS >= if
      s" chat: serializer registry full" exception throw
    then
    chat-ser-count @ to idx
    ia chat-ser-id-a idx cells + !
    iu chat-ser-id-n idx cells + !
    chat-ser-count @ 1+ chat-ser-count !
  then
  bx chat-ser-build idx cells + !
  ix chat-ser-init  idx cells + !
  sm chat-ser-set   idx cells + !
  cm chat-ser-cap   idx cells + ! ;

: chat-active-id ( -- a u )
  chat-active @ 0< if s" none" exit then
  chat-active-buf chat-active-len @ ;

: chat-capability? ( cap-id -- flag )
  { cap }
  cap 0< cap CHAT-CAP-COUNT >= or if false exit then
  chat-active @ 0< if false exit then
  chat-active @ cells chat-ser-cap + @
  1 cap lshift and 0<> ;

: chat-setting-supported? ( id -- flag )
  { id }
  id 0< id CHAT-SET-COUNT >= or if false exit then
  chat-active @ 0< if false exit then
  chat-active @ cells chat-ser-set + @
  1 id lshift and 0<> ;

: chat-setting@ ( id -- n )
  { id }
  id 0< id CHAT-SET-COUNT >= or if s" chat: unknown setting" exception throw then
  id cells chat-settings + @ ;

: chat-validate-setting ( n id -- )
  { v id }
  id CHAT-SET-EFFORT = if
    v 0< v 2 > or if
      s" chat: reasoning effort must be 0=xhigh, 1=medium, 2=low" exception throw
    then
    exit
  then
  v 0< v 1 > or if s" chat: setting value must be 0 or 1" exception throw then ;

: chat-setting! ( n id -- )
  { v id }
  id 0< id CHAT-SET-COUNT >= or if s" chat: unknown setting" exception throw then
  id chat-setting-supported? 0= if
    s" chat: setting not supported by the selected chat serializer" exception throw
  then
  v id chat-validate-setting
  v id cells chat-settings + ! ;

: chat-init ( -- )
  chat-clear
  0 chat-sys-len !  0 chat-sys-set !  0 chat-sys-msg-count !
  CHAT-SET-COUNT 0 ?do 0 i cells chat-settings + ! loop
  chat-active @ 0>= if
    chat-active @ cells chat-ser-init + @ execute
  then ;

\ ---- output primitives shared by serializers ------------------------------

Variable chat-out-dst
Variable chat-out-max
Variable chat-out-len

: chat-out-begin ( dst max -- ) chat-out-max ! chat-out-dst ! 0 chat-out-len ! ;
: chat-out-len@ ( -- n ) chat-out-len @ ;
: chat-out! ( a n -- )
  dup chat-out-len @ + chat-out-max @ > if
    2drop s" chat: output buffer overflow" exception throw
  then
  chat-out-dst @ chat-out-len @ + swap dup chat-out-len +! move ;
: chat-out-nl ( -- )
  chat-out-len @ 1+ chat-out-max @ > if
    s" chat: output buffer overflow" exception throw
  then
  10 chat-out-dst @ chat-out-len @ + c!
  1 chat-out-len +! ;

: chat-ws? ( c -- flag )
  dup bl = over 9 = or over 10 = or swap 13 = or ;
: chat-trim$ ( a n -- a n )
  begin dup 0> while
    over c@ chat-ws? 0= if exit then
    swap 1+ swap 1-
  repeat ;
: chat-rtrim$ ( a n -- a n )
  begin dup 0> while
    2dup + 1- c@ chat-ws? if 1- else exit then
  repeat ;
: chat-trim ( a n -- a n ) chat-trim$ chat-rtrim$ ;

\ ---- declarative serializer catalog ---------------------------------------

5 constant CHAT-CAT-FIELDS
8 constant CHAT-MAX-CAT

Create chat-cat-fa CHAT-MAX-CAT CHAT-CAT-FIELDS * cells allot
Create chat-cat-fn CHAT-MAX-CAT CHAT-CAT-FIELDS * cells allot
Variable chat-cat-fcount 0 chat-cat-fcount !
Variable chat-cat-count 0 chat-cat-count !
Variable chat-cat-store-len 0 chat-cat-store-len !
Create chat-cat-store 16384 allot
Create chat-cat-line 16384 allot
Variable chat-cat-fd 0 chat-cat-fd !
Variable chat-cat-e
Variable chat-cat-p
Variable chat-cat-s

: chat-cat-field+ ( a n -- )
  { a n | dst fi }
  chat-cat-count @ CHAT-CAT-FIELDS * chat-cat-fcount @ +
  CHAT-MAX-CAT CHAT-CAT-FIELDS * >= if s" chat: too many catalog fields" exception throw then
  chat-cat-store-len @ n + 16384 > if s" chat: catalog store full" exception throw then
  chat-cat-store chat-cat-store-len @ + to dst
  a dst n move
  chat-cat-count @ CHAT-CAT-FIELDS * chat-cat-fcount @ + to fi
  dst chat-cat-fa fi cells + !
  n   chat-cat-fn fi cells + !
  chat-cat-store-len @ n + chat-cat-store-len !
  chat-cat-fcount @ 1+ chat-cat-fcount ! ;

: chat-cat-add ( a n -- )
  { a n }
  n 0= if exit then
  a c@ [char] # = if exit then
  0 chat-cat-fcount !
  a n + chat-cat-e !
  a chat-cat-s !  a chat-cat-p !
  begin chat-cat-p @ chat-cat-e @ < while
    chat-cat-p @ c@ [char] | = if
      chat-cat-s @ chat-cat-p @ chat-cat-s @ - chat-cat-field+
      chat-cat-p @ 1+ chat-cat-s !
    then
    chat-cat-p @ 1+ chat-cat-p !
  repeat
  chat-cat-s @ chat-cat-e @ chat-cat-s @ - chat-cat-field+
  chat-cat-fcount @ CHAT-CAT-FIELDS <> if
    s" chat: catalog line must have 5 fields" exception throw
  then
  1 chat-cat-count +! ;

Variable chat-cat-readlen 0 chat-cat-readlen !
: chat-catalog-load ( -- )
  0 chat-cat-count !  0 chat-cat-fcount !  0 chat-cat-store-len !
  s" chat/catalog.txt" file-status nip if exit then
  s" chat/catalog.txt" r/o open-file throw chat-cat-fd !
  chat-cat-line 16384 chat-cat-fd @ read-file throw chat-cat-readlen !
  chat-cat-fd @ close-file throw
  { | la }
  0 to la
  chat-cat-readlen @ 0 ?do
    chat-cat-line i + c@ 10 = if
      chat-cat-line la + i la - chat-cat-add
      i 1+ to la
    then
  loop
  chat-cat-line la + chat-cat-readlen @ la - chat-cat-add ;

: chat-cat-field ( i f -- a u )
  { i f }
  i CHAT-CAT-FIELDS * f + cells chat-cat-fa + @
  i CHAT-CAT-FIELDS * f + cells chat-cat-fn + @ ;
: chat-cat-id$ ( i -- a u ) 0 chat-cat-field ;
: chat-cat-template$ ( i -- a u ) 1 chat-cat-field ;
: chat-cat-bytes ( i -- n ) 2 chat-cat-field
  base @ >r decimal 0 0 2swap >number 2drop d>s r> base ! ;
: chat-cat-fnv ( i -- n ) 3 chat-cat-field
  base @ >r decimal 0 0 2swap >number 2drop d>s r> base ! ;
: chat-cat-source$ ( i -- a u ) 4 chat-cat-field ;

: chat-find-catalog-id ( a u -- idx | -1 )
  { a u }
  chat-cat-count @ 0 ?do
    i chat-cat-id$ a u chat-string-eq? if i unloop exit then
  loop -1 ;

\ ---- exact template identity ---------------------------------------------

$811c9dc5 constant CHAT-FNV-OFFSET
$01000193 constant CHAT-FNV-PRIME
$ffffffff constant CHAT-FNV-MASK

: chat-fnv1a32 ( a n -- h )
  { a n | h }
  CHAT-FNV-OFFSET to h
  n 0 ?do
    a i + c@ h xor
    CHAT-FNV-PRIME *
    CHAT-FNV-MASK and
    to h
  loop
  h ;

Create chat-tpl-buf 16384 allot
Variable chat-tpl-fd 0 chat-tpl-fd !

: chat-slurp-file ( a u -- a n )
  { a u }
  a u r/o open-file throw chat-tpl-fd !
  chat-tpl-buf 16384 chat-tpl-fd @ read-file throw
  chat-tpl-fd @ close-file throw
  chat-tpl-buf swap ;

: chat-template-file-matches? ( idx a u -- flag )
  { idx a u | fa fl }
  idx chat-cat-bytes u <> if false exit then
  idx chat-cat-template$ chat-slurp-file to fl to fa
  fl u = if a u fa fl compare 0= else false then ;

\ ---- serializer loading ----------------------------------------------------

Create chat-path-buf 1024 allot
: chat-abs-path ( a u -- a u )
  { a u | n }
  chat-path-buf 1024 get-dir nip to n
  n u + 2 + 1024 > if s" chat: source path too long" exception throw then
  [char] / chat-path-buf n + c!
  a chat-path-buf n 1+ + u move
  chat-path-buf n 1+ u + ;

Variable chat-load-depth 0 chat-load-depth !

: chat-load-index ( idx -- )
  { idx }
  idx chat-cat-id$ chat-find-registered 0>= if exit then
  depth chat-load-depth !
  idx chat-cat-source$ chat-abs-path included
  begin depth chat-load-depth @ > while drop repeat
  idx chat-cat-id$ chat-find-registered 0< if
    s" chat: serializer source did not register its id" exception throw
  then ;

: chat-set-active-name ( idx -- )
  { idx }
  idx chat-cat-id$ dup 64 > if 2drop s" chat: serializer id too long" exception throw then
  dup chat-active-len !
  chat-active-buf swap move ;

: chat-activate-index ( idx -- changed? )
  { idx }
  idx chat-load-index
  idx chat-cat-id$ chat-find-registered dup 0< if
    drop s" chat: serializer registration missing" exception throw
  then
  dup chat-active @ = if drop false exit then
  dup chat-active !
  drop
  idx chat-set-active-name
  true ;

Variable chat-pick -1 chat-pick !

: chat-select-template ( a u -- changed? )
  { a u | fh }
  chat-catalog-load
  a u chat-fnv1a32 to fh
  -1 chat-pick !
  chat-cat-count @ 0 ?do
    i chat-cat-bytes u = i chat-cat-fnv fh = and if
      i a u chat-template-file-matches? if
        i chat-pick !  leave
      then
    then
  loop
  chat-pick @ 0< if s" chat: unsupported chat template" exception throw then
  chat-pick @ chat-activate-index ;

: chat-select-id ( a u -- changed? )
  chat-catalog-load
  chat-find-catalog-id dup 0< if
    drop s" chat: unknown chat serializer id" exception throw
  then
  chat-activate-index ;

: chat-build ( dst max -- len )
  chat-active @ 0< if
    2drop s" chat: no chat serializer selected" exception throw
  then
  chat-active @ cells chat-ser-build + @ execute ;

\ Upper bound for serializer wrappers and reasoning instructions. Turn text is
\ counted exactly; 256 bytes per turn covers all registered text serializers.
: chat-build-bound ( -- n )
  chat-history-bytes
  chat-turns 4 chat-checked+
  256 chat-checked*
  chat-checked+
  4096 chat-checked+ ;

\ Allocate a build buffer sized for the complete current conversation. The
\ caller owns and frees the returned buffer. A serializer rejection frees it
\ before re-throwing, so a failed build leaves conversation state untouched.
: chat-build-alloc ( -- a n )
  chat-build-bound { maxlen }
  maxlen allocate throw { buf }
  buf maxlen ['] chat-build catch ?dup if
    >r buf free drop r> throw
  then
  { len }
  buf len ;

: chat-info ( -- )
  ." chat_serializer=" chat-active-id type
  ."  settings_mask=" chat-active @ 0< if 0 else chat-active @ cells chat-ser-set + @ then .
  ."  capabilities_mask=" chat-active @ 0< if 0 else chat-active @ cells chat-ser-cap + @ then . cr ;
