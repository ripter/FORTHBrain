\ FORTHBrain 010B — minimal application-level JSON parser and emitter.
\
\ This is a small, self-contained word set written for the standalone API
\ server. It is an application dependency (tools/server/), not engine code:
\ the portable neural engine must not acquire HTTP, JSON or networking
\ dependencies, and nothing in src/ or forthbrain.fs requires this file.
\
\ Scope: the JSON surface needed by an OpenAI-compatible HTTP API —
\ structured parsing of request bodies (bounded to ~1 MiB by the HTTP
\ layer) and compliant RFC 8259 emitting of response objects. It is
\ deliberately not a general JSON library: no streaming parse, no numbers
\ beyond int64 / binary64, no pretty printing.
\
\ Implementation notes (Gforth 1.0.2, same discipline as the engine code):
\   - no `exit` inside begin/while/repeat loops (Gforth 1.0.2 corrupts
\     state there); loops terminate on flags or loop bounds only;
\   - no `>r`/`r>` spanning local bindings or pictured-numeric output;
\   - no case/endcase default branch containing a compiled string.
\
\ Public surface:
\   json-parse   ( body-a body-u -- root | throws "json: <detail>" )
\   json-free    ( root -- )
\   jn-type@     ( node -- type )            1 null 2 bool 3 num 4 str 5 arr 6 obj
\   jn-null?     ( node -- flag )
\   jn-bool      ( node -- flag | throws )
\   jn-str$      ( node -- a u | throws )
\   jn-int64     ( node -- d | throws unless an integral number )
\   jn-double    ( node -- )  ( F: -- r | throws )
\   jn-find      ( objnode key-a key-u -- child | 0 )
\   jn-count     ( node -- n )            number of children (arr/obj)
\   jn-child     ( node i -- child | 0 )
\   jn-next      ( child -- child | 0 )
\   json-begin   ( -- )                    start emitting into a fresh buffer
\   json-begin-obj / json-begin-arr / json-end
\   json-key     ( a u -- )                object member key
\   json-put-null / json-put-bool ( flag -- )
\   json-put-int  ( d -- )
\   json-put-double  ( F: r -- )           non-finite emits null
\   json-put-str  ( a u -- )
\   json-finish   ( -- a u )               completed document in buffer
\
\ Emitted numbers: a binary64 value that is integral and within the int64
\ range is printed as a JSON integer; everything else is printed with
\ Gforth's shortest round-trip f. representation with the trailing '.'
\ Gforth prints for integral values removed. NaN/Inf emit JSON null (the
\ request layer rejects non-finite sampling parameters before they reach
\ the engine).

require unix/libc.fs

\ ---------------------------------------------------------------------------
\ Growable byte buffer ("sbuf")
\ ---------------------------------------------------------------------------

begin-structure sbuf
  field: sbuf-a
  field: sbuf-cap
  field: sbuf-len
end-structure

: sbuf-init ( sbuf -- )
  0 over sbuf-a !  0 over sbuf-cap !  0 swap sbuf-len ! ;
: sbuf-reset ( sbuf -- )
  0 swap sbuf-len ! ;
: sbuf-free ( sbuf -- )
  dup sbuf-a @ ?dup if free throw then  sbuf-init ;
: sbuf-ensure ( n sbuf -- )
  { n s }
  n s sbuf-cap @ u<= if exit then
  s sbuf-a @ { old }
  s sbuf-cap @ 0= if 256 else s sbuf-cap @ 2 * then { newcap }
  newcap n < if n to newcap then
  newcap allocate throw s sbuf-a !
  old 0<> if
    old s sbuf-a @ s sbuf-len @ move
    old free drop
  then
  newcap s sbuf-cap ! ;
: sbuf-append ( a u sbuf -- )
  { a u s }
  s sbuf-len @ u + s sbuf-ensure
  a s sbuf-a @ s sbuf-len @ + u move
  u s sbuf-len +! ;
: sbuf-c ( c sbuf -- )
  { c s }
  s sbuf-len @ 1+ s sbuf-ensure
  c s sbuf-a @ s sbuf-len @ + c!
  1 s sbuf-len +! ;
: sbuf-len@ ( sbuf -- n ) sbuf-len @ ;
: sbuf-a@ ( sbuf -- a ) sbuf-a @ ;

\ ---------------------------------------------------------------------------
\ Parsed-value representation
\ ---------------------------------------------------------------------------

1 constant JN-T-NULL
2 constant JN-T-BOOL
3 constant JN-T-NUM
4 constant JN-T-STR
5 constant JN-T-ARR
6 constant JN-T-OBJ

begin-structure jnode
  field: jn-type
  field: jn-flag        \ bool; for numbers: 1 signed integer, -1 overflow, 0 float
  field: jn-a           \ string ptr / array count
  field: jn-n           \ string len / object count
  field: jn-first       \ first child (arr/obj)
  field: jn-sib         \ sibling link
  field: jn-keya
  field: jn-keyn
  2 cells +field jn-int     \ int64 double (16 bytes)
  field: jn-float           \ binary64 (8 bytes = 1 cell)
end-structure

: jn-new ( type -- node )
  { typ }
  jnode allocate throw { n }
  n jnode 0 fill
  typ n jn-type !
  n ;
: jn-str-node ( a u -- node )
  { a u | n buf }
  4 jn-new to n
  u 1 max allocate throw to buf
  buf n jn-a !
  u 0> if a buf u move then
  u n jn-n !
  n ;
: json-free ( node -- )
  dup 0= if drop exit then
  { n }
  n jn-first @ ?dup if recurse then
  n jn-sib   @ ?dup if recurse then
  n jn-type @ JN-T-STR = if
    n jn-a @ ?dup if free drop then
  then
  n jn-keya @ ?dup if free drop then
  n free throw ;

: jn-type@ ( node -- c ) jn-type @ ;
: jn-null? ( node -- flag ) jn-type @ JN-T-NULL = ;
: jn-absent? ( node -- flag ) dup 0= if drop true exit then jn-null? ;
: jn-bool ( node -- flag )
  { n }
  n jn-type @ JN-T-BOOL <> if s" json: expected a boolean" exception throw then
  n jn-flag @ ;
: jn-str$ ( node -- a u )
  { n }
  n jn-type @ JN-T-STR <> if s" json: expected a string" exception throw then
  n jn-a @ n jn-n @ ;
: jn-int64 ( node -- d )
  { n }
  n jn-type @ JN-T-NUM <> if s" json: expected a number" exception throw then
  n jn-flag @ -1 = if s" json: integer outside signed 64-bit range" exception throw then
  n jn-flag @ 0= if s" json: expected an integer" exception throw then
  n jn-int 2@ ;
: jn-double ( node -- ) ( F: -- r )
  { n }
  n jn-type @ JN-T-NUM <> if s" json: expected a number" exception throw then
  n jn-float df@ ;
: jn-count ( node -- n )
  { n }
  n jn-type @ JN-T-OBJ = n jn-type @ JN-T-ARR = or if
    n jn-n @
  else 0 then ;
: jn-child ( node idx -- child | 0 )
  { n idx | c nxt }
  n jn-first @ to c
  idx 0 ?do
    c jn-sib @ to nxt
    nxt 0= if leave then
    nxt to c
  loop
  c ;
: jn-next ( child -- child | 0 ) jn-sib @ ;
: jn-find ( node key-a key-u -- child | 0 )
  { n ka ku | c }
  n jn-first @ to c
  begin c 0<> while
    c jn-keyn @ ku = if
      c jn-keya @ ku ka ku compare 0= if c exit then
    then
    c jn-sib @ to c
  repeat
  0 ;

\ ---------------------------------------------------------------------------
\ Parser
\ ---------------------------------------------------------------------------

Variable json-base
Variable json-pos
Variable json-end-p
Variable json-last-root

Create jstr-sbuf sbuf allot
Create jp-float-buf 64 allot

: jp-peek ( -- c | -1 )
  json-pos @ json-end-p @ >= if -1 exit then
  json-base @ json-pos @ + c@ ;
: jp-take ( -- c )
  jp-peek dup 0< if drop s" json: unexpected end of input" exception throw then
  json-pos @ 1+ json-pos ! ;
: jp-ws-char? ( c -- flag )
  dup bl = over 9 = or over 10 = or swap 13 = or ;
: jp-skip-ws ( -- )
  begin
    jp-peek { c }
    c 0>= c jp-ws-char? and
  while
    json-pos @ 1+ json-pos !
  repeat ;
: jp-at-end? ( -- flag ) json-pos @ json-end-p @ >= ;

: jp-hex-digit ( c -- n | -1 )
  dup [char] 0 >= over [char] 9 <= and if [char] 0 - exit then
  dup [char] a >= over [char] f <= and if [char] a - 10 + exit then
  dup [char] A >= over [char] F <= and if [char] A - 10 + exit then
  drop -1 ;
: jp-hex4 ( -- n )
  { | acc d }
  0 to acc
  4 0 ?do
    jp-take jp-hex-digit to d
    d 0< if s" json: invalid \u escape" exception throw then
    acc 4 lshift d + to acc
  loop
  acc ;

\ Note: Gforth locals bind from the top of the data stack, so a word with
\ signature ( c s -- ) must be called with exactly ( c s ); every branch
\ below pushes the computed byte and then the buffer (s) and nothing else.
: utf8-enc ( cp sbuf -- )
  { cp s }
  cp $80 < if cp s sbuf-c exit then
  cp $800 < if
    cp 6 rshift $c0 or s sbuf-c
    cp $3f and $80 or s sbuf-c
    exit
  then
  cp $10000 < if
    cp 12 rshift $e0 or s sbuf-c
    cp 6 rshift $3f and $80 or s sbuf-c
    cp $3f and $80 or s sbuf-c
    exit
  then
  cp 18 rshift $f0 or s sbuf-c
  cp 12 rshift $3f and $80 or s sbuf-c
  cp 6 rshift $3f and $80 or s sbuf-c
  cp $3f and $80 or s sbuf-c ;

: json-parse-u-escape ( s -- )
  { s | h lo }
  jp-hex4 to h
  h $d800 >= h $dbff <= and if
    jp-peek [char] \ = if
      json-pos @ 1+ json-pos !
      jp-take [char] u = if
        jp-hex4 to lo
        lo $dc00 >= lo $dfff <= and if
          h $d800 - 10 lshift lo $dc00 - + $10000 + s utf8-enc
          exit
        then
      then
    then
  then
  h s utf8-enc ;

: jp-parse-string ( -- node )
  { | e }
  json-pos @ 1+ json-pos !            \ consume opening quote
  jstr-sbuf sbuf-reset
  begin
    jp-take { c }
    c [char] " <>
  while
    c $20 < if s" json: unescaped control character" exception throw then
    c [char] \ = if
      jp-take to e
      e [char] " = if jstr-sbuf [char] " swap sbuf-c then
      e [char] \ = if jstr-sbuf [char] \ swap sbuf-c then
      e [char] / = if jstr-sbuf [char] / swap sbuf-c then
      e [char] b = if jstr-sbuf 8 swap sbuf-c then
      e [char] f = if jstr-sbuf 12 swap sbuf-c then
      e [char] n = if jstr-sbuf 10 swap sbuf-c then
      e [char] r = if jstr-sbuf 13 swap sbuf-c then
      e [char] t = if jstr-sbuf 9 swap sbuf-c then
      e [char] u = if jstr-sbuf json-parse-u-escape then
      e [char] "  = e [char] \ = or e [char] / = or
      e [char] b  = or e [char] f = or e [char] n = or
      e [char] r  = or e [char] t = or e [char] u = or
      0= if s" json: invalid string escape" exception throw then
    else
      jstr-sbuf c swap sbuf-c
    then
  repeat
  jstr-sbuf sbuf-a@ jstr-sbuf sbuf-len@ jn-str-node ;

: jp-num-char? ( c -- flag )
  { b }
  b [char] 0 >= b [char] 9 <= and if true exit then
  b [char] . = if true exit then
  b [char] e = b [char] E = or if true exit then
  b [char] + = b [char] - = or if true exit then
  false ;

\ Gforth >float accepts Forth float syntax ("1.5", "-0.25", "1e-7"); JSON
\ additionally permits uppercase exponent letters, so fold 'E' -> 'e' in a
\ scratch copy before parsing.
: jp->float ( tok-a tok-u -- ) ( F: -- r flag )
  { ta tu }
  ta tu >float dup if exit then
  drop
  tu 64 >= if false exit then
  ta jp-float-buf tu move
  tu 0 ?do
    jp-float-buf i + c@ [char] E = if
      [char] e jp-float-buf i + c!
    then
  loop
  jp-float-buf tu >float ;

\ Exact signed decimal cell on the supported 64-bit runtime. Bound the
\ significant digit count before conversion so >number cannot wrap.
: decimal-cell? { a u -- value valid } ( F: -- )
  u 0= if 0 false exit then
  a c@ [char] - = { negative }
  negative if a 1+ to a u 1- to u then
  u 0= if 0 false exit then
  begin u 1 > a c@ [char] 0 = and while a 1+ to a u 1- to u repeat
  u 19 > if 0 false exit then
  base @ { radix } decimal
  0 0 a u >number { lo hi rest left } radix base !
  left if 0 false exit then
  lo hi negative if dnegate then { value high }
  value high value 0< = ;

: jp-parse-number ( -- node )
  { | node start n tok integral }
  3 jn-new to node
  json-pos @ to start
  begin
    jp-peek { c }
    c 0>= c jp-num-char? and
  while
    json-pos @ 1+ json-pos !
  repeat
  json-pos @ start - to n
  json-base @ start + to tok
  n 0= if node free drop s" json: invalid number" exception throw then
  \ integral? (no '.' or exponent marker)
  true to integral
  n 0 ?do
    tok i + c@ { b }
    b [char] . = b [char] e = or b [char] E = or if
      false to integral leave
    then
  loop
  tok n jp->float 0= if
    node free drop
    s" json: invalid number" exception throw
  then
  node jn-float df!
  integral if
    tok n decimal-cell? if
      s>d node jn-int 2! 1 node jn-flag !
    else
      drop
      \ >float accepts Forth spellings such as 1+2. Only a decimal
      \ integer may be retained as a real-valued, out-of-range number.
      n tok c@ [char] - = abs ?do
        tok i + c@ [char] 0 [char] 9 1+ within 0= if
          node free drop s" json: invalid number" exception throw
        then
      loop
      -1 node jn-flag !
    then
  else
    0 node jn-flag !
  then
  node ;

: jn-attach ( parent child -- )
  { p c | cur nxt }
  p jn-first @ to cur
  cur 0= if
    c p jn-first !
  else
    begin
      cur jn-sib @ to nxt
      nxt 0<>
    while
      nxt to cur
    repeat
    c cur jn-sib !
  then
  1 p jn-n +! ;

: json-literal ( typ a u -- node )
  { typ a u | n }
  u 0 ?do
    jp-take a i + c@ <> if s" json: invalid literal" exception throw then
  loop
  typ jn-new to n
  typ JN-T-BOOL = if
    u 4 = if 1 n jn-flag ! else 0 n jn-flag ! then
  then
  n ;

Defer (jp-value) ( depth -- node )

: (json-parse-obj-body) ( depth node -- )
  { depth node | key val sep done }
  jp-skip-ws
  jp-peek [char] } = if jp-take drop exit then
  false to done
  begin done 0= while
    jp-skip-ws
    jp-peek [char] " <> if s" json: expected object key" exception throw then
    jp-parse-string to key
    jp-skip-ws
    ['] jp-take catch ?dup if
      >r key json-free r> throw
    then
    to sep
    sep [char] : <> if
      key json-free
      s" json: expected ':' after object key" exception throw
    then
    depth ['] (jp-value) catch ?dup if
      >r key json-free r> throw
    then
    to val
    key jn-a @ val jn-keya !
    key jn-n @ val jn-keyn !
    0 key jn-a !  key json-free
    node val jn-attach
    jp-skip-ws
    jp-peek dup [char] , = if
      drop jp-take drop
    else
      dup [char] } = if
        drop jp-take drop
        true to done
      else
        drop
        s" json: expected ',' or '}' in object" exception throw
      then
    then
  repeat ;

: json-parse-obj ( depth -- node )
  { depth | node }
  6 jn-new to node
  jp-take drop                        \ consume '{'
  depth node ['] (json-parse-obj-body) catch ?dup if
    >r node json-free r> throw
  then
  node ;

: (json-parse-arr-body) ( depth node -- )
  { depth node | done ch }
  jp-skip-ws
  jp-peek [char] ] = if jp-take drop exit then
  false to done
  begin done 0= while
    jp-skip-ws
    depth (jp-value) to ch
    node ch jn-attach
    jp-skip-ws
    jp-peek dup [char] , = if
      drop jp-take drop
    else
      dup [char] ] = if
        drop jp-take drop
        true to done
      else
        drop
        s" json: expected ',' or ']' in array" exception throw
      then
    then
  repeat ;

: json-parse-arr ( depth -- node )
  { depth | node }
  5 jn-new to node
  jp-take drop                        \ consume '['
  depth node ['] (json-parse-arr-body) catch ?dup if
    >r node json-free r> throw
  then
  node ;

: (jp-value-body) ( depth -- node )
  { depth | c }
  depth 128 >= if s" json: nesting too deep" exception throw then
  jp-skip-ws
  jp-peek to c
  c [char] { = if depth 1+ json-parse-obj exit then
  c [char] [ = if depth 1+ json-parse-arr exit then
  c [char] " = if jp-parse-string exit then
  c [char] t = if 2 s" true" json-literal exit then
  c [char] f = if 2 s" false" json-literal exit then
  c [char] n = if 1 s" null" json-literal exit then
  c [char] - = if jp-parse-number exit then
  c [char] 0 >= c [char] 9 <= and if jp-parse-number exit then
  s" json: unexpected character" exception throw ;
' (jp-value-body) is (jp-value)

: (json-parse) ( body-a body-u -- root )
  { b u | root }
  b json-base !  0 json-pos !  u json-end-p !
  0 (jp-value) to root
  root json-last-root !
  jp-skip-ws
  jp-at-end? 0= if
    root json-free
    s" json: trailing characters after value" exception throw
  then
  root ;

: json-parse ( body-a body-u -- root )
  { b u }
  0 json-last-root !
  b u (json-parse) ;

\ ---------------------------------------------------------------------------
\ Emitter
\ ---------------------------------------------------------------------------

Create json-out-sbuf sbuf allot
Variable json-frame-depth
Create json-frame-kind 64 allot
Create json-frame-count 64 cells allot
FVariable json-tmp-f

: json-begin ( -- )
  json-out-sbuf sbuf-reset
  0 json-frame-depth ! ;
: json-finish ( -- a u )
  json-frame-depth @ 0<> if s" json: unbalanced document" exception throw then
  json-out-sbuf sbuf-a@ json-out-sbuf sbuf-len@ ;
: json-wc ( c -- ) json-out-sbuf sbuf-c ;
: json-w! ( a u -- ) json-out-sbuf sbuf-append ;
: json-arr-sep ( -- )
  json-frame-depth @ 0> if
    json-frame-depth @ 1- { i }
    i json-frame-kind + c@ 1 = if
      json-frame-count i cells + @ 0> if [char] , json-wc then
      json-frame-count i cells + @ 1+ json-frame-count i cells + !
    then
  then ;
: json-hex-d ( n -- c )
  dup 10 < if [char] 0 + else 10 - [char] a + then ;
: json-put-str ( a u -- )
  { a u | c }
  json-arr-sep
  [char] " json-wc
  u 0 ?do
    a i + c@ to c
    c [char] " = if [char] \ json-wc [char] " json-wc else
    c [char] \ = if [char] \ json-wc [char] \ json-wc else
    c 8 = if [char] \ json-wc [char] b json-wc else
    c 12 = if [char] \ json-wc [char] f json-wc else
    c 10 = if [char] \ json-wc [char] n json-wc else
    c 13 = if [char] \ json-wc [char] r json-wc else
    c 9 = if [char] \ json-wc [char] t json-wc else
    c $20 < if
      [char] \ json-wc
      [char] u json-wc
      [char] 0 json-wc
      [char] 0 json-wc
      c 4 rshift json-hex-d json-wc
      c $f and json-hex-d json-wc
    else
      c json-wc
    then
    then then then then then then then
  loop
  [char] " json-wc ;
: json-begin-obj ( -- )
  json-arr-sep
  json-frame-depth @ 64 >= if s" json: nesting too deep" exception throw then
  json-frame-depth @ { i }
  0 i json-frame-kind + c!
  0 json-frame-count i cells + !
  json-frame-depth @ 1+ json-frame-depth !
  [char] { json-wc ;
: json-begin-arr ( -- )
  json-arr-sep
  json-frame-depth @ 64 >= if s" json: nesting too deep" exception throw then
  json-frame-depth @ { i }
  1 i json-frame-kind + c!
  0 json-frame-count i cells + !
  json-frame-depth @ 1+ json-frame-depth !
  [char] [ json-wc ;
: json-end ( -- )
  json-frame-depth @ 0= if s" json: unbalanced end" exception throw then
  json-frame-depth @ 1- { i }
  i json-frame-kind + c@ 0= if [char] } json-wc else [char] ] json-wc then
  i json-frame-depth ! ;
: json-key ( a u -- )
  { ka ku | i }
  json-frame-depth @ 0= if s" json: key outside object" exception throw then
  json-frame-depth @ 1- to i
  i json-frame-kind + c@ 0<> if s" json: key outside object" exception throw then
  json-frame-count i cells + @ 0> if [char] , json-wc then
  ka ku json-put-str
  [char] : json-wc
  json-frame-count i cells + @ 1+ json-frame-count i cells + ! ;
: json-put-null ( -- )
  json-arr-sep
  s" null" json-w! ;
: json-put-bool ( flag -- )
  json-arr-sep
  if s" true" json-w! else s" false" json-w! then ;
Create jint-buf 24 allot
Variable jpi-nd
Variable jpi-r
Variable jpi-q

\ Gforth 1.0.2 pictured-numeric output (<# #s #>) faults inside words with
\ live locals (verified empirically), and Gforth 1.0.2's um/mod returns a
\ single-cell quotient (ud u -- rem q); integers are therefore emitted with
\ plain division by 10 into a scratch buffer using globals only. The values
\ this emitter produces fit a signed 64-bit cell, so the single-cell
\ quotient is exact at every step.
: json-put-int ( d -- )
  json-arr-sep
  dup 0< if [char] - json-wc dnegate then
  drop jpi-q !                   \ drop hi (0 for every emitted value <= 2^63-1)
  0 jpi-nd !
  begin
    jpi-q @ 0 10 um/mod jpi-q ! jpi-r !
    jpi-r @ [char] 0 + jint-buf jpi-nd @ + c!
    jpi-nd @ 1+ jpi-nd !
    jpi-q @ 0=
  until
  begin jpi-nd @ 0> while
    jpi-nd @ 1- jpi-nd !
    jint-buf jpi-nd @ + c@ json-wc
  repeat ;
[undefined] f-finite? [IF]
: f-finite? ( F: r -- ) ( -- flag )
  fdup fdup f= if
    fabs 1e300 f<
  else
    fdrop false
  then ;
[THEN]
\ Float-stack discipline (Gforth 1.0.2): every comparison word (f=, f<)
\ consumes its float operands, and data-locals words must not run while a
\ float is live, so the binary64 is captured into a global FVariable before
\ any helpers run.
: json-put-double ( F: r -- )
  fdup f-finite? 0= if fdrop json-put-null exit then
  fdup fdup fround f= if
    fdup fdup fabs 9.223372036854775807e18 f< if
      f>s s>d json-put-int exit
    then
    json-tmp-f f!
  else
    json-tmp-f f!
  then
  json-arr-sep
  [: json-tmp-f f@ f. ;] $tmp { a u }
  \ f. prints a trailing space and a trailing '.' for integral values
  u 0> if
    a u + 1- c@ bl = if u 1- to u then
  then
  u 0> if
    a u + 1- c@ [char] . = if u 1- to u then
  then
  a u json-w! ;
