\ FORTHBrain Experiment 009D — text-only Qwen3.5/3.8 chat serializer.
\
\ Reusable model-specific formatter; no CLI or application state. Supports:
\   - one/multiple leading system messages (merged with newlines, dynamic capacity);
\   - user, assistant, and interspersed system/developer turns;
\   - generation-prompt construction;
\   - thinking on/off, reasoning effort xhigh/medium/low, preserve-thinking on/off.
\
\ Tool calls, image/video content, Jinja, and reasoning-content history are not
\ implemented. Unsupported requests throw rather than silently changing bytes.

256 constant QCHAT-INITIAL-SYS-BYTES

\ Conversation turns are dynamically allocated: no fixed turn count or
\ per-message byte limit. qchat-clear releases all turn storage.
3 constant QCHAT-TURN-REC-CELLS
8 constant QCHAT-INITIAL-TURNS
1 cell 8 * 1- lshift 1- constant QCHAT-MAX-CELL
: qchat-turn-max-cap ( -- n ) QCHAT-MAX-CELL QCHAT-TURN-REC-CELLS cells / ;
0 Value qchat-turn-recs
Variable qchat-turn-cap 0 qchat-turn-cap !
0 Value qchat-sys-buf
Variable qchat-sys-cap 0 qchat-sys-cap !
Variable qchat-sys-len 0 qchat-sys-len !
Variable qchat-turn-count 0 qchat-turn-count !
Variable qchat-thinking 1 qchat-thinking !
Variable qchat-preserve 1 qchat-preserve !
Variable qchat-effort 0 qchat-effort !   \ 0=xhigh, 1=medium, 2=low
Create qchat-empty 1 allot

Variable qchat-dst
Variable qchat-max
Variable qchat-len
Variable qchat-tmp-ch
Variable qchat-ra
Variable qchat-rn
Variable qchat-sa
Variable qchat-sn

: qchat-turn-rec ( i -- addr )
  QCHAT-TURN-REC-CELLS * cells qchat-turn-recs + ;
: qchat-turn-role ( i -- role ) qchat-turn-rec @ ;
: qchat-turn-len ( i -- n ) qchat-turn-rec cell+ @ ;
: qchat-turn-addr ( i -- a ) qchat-turn-rec 2 cells + @ ;
: qchat-turn$ ( i -- a n )
  { i }
  i 0< i qchat-turn-count @ >= or if s" " exit then
  i qchat-turn-addr i qchat-turn-len ;

: qchat-turn-grow ( need -- )
  dup 0< if drop s" qchat: negative turn capacity request" exception throw then
  dup qchat-turn-max-cap > if drop s" qchat: turn capacity overflow" exception throw then
  dup qchat-turn-cap @ <= if drop exit then
  { need | newcap new }
  qchat-turn-cap @ 0= if
    QCHAT-INITIAL-TURNS
  else
    qchat-turn-cap @ dup qchat-turn-max-cap 2/ > if
      drop s" qchat: turn capacity overflow" exception throw
    then
    2*
  then to newcap
  need newcap > if need to newcap then
  newcap QCHAT-TURN-REC-CELLS * cells allocate throw to new
  qchat-turn-recs 0<> if
    qchat-turn-recs new qchat-turn-cap @ QCHAT-TURN-REC-CELLS * cells move
    qchat-turn-recs free throw
  then
  new to qchat-turn-recs
  newcap qchat-turn-cap ! ;

: qchat-clear ( -- )
  qchat-turn-count @ 0 ?do
    i qchat-turn-addr ?dup if free drop then
  loop
  qchat-turn-recs ?dup if free drop then
  0 to qchat-turn-recs
  0 qchat-turn-cap !
  0 qchat-turn-count ! ;

: qchat-sys-free ( -- )
  qchat-sys-buf ?dup if free drop then
  0 to qchat-sys-buf
  0 qchat-sys-cap !
  0 qchat-sys-len ! ;

: qchat-sys-grow ( need -- )
  dup 0< if drop s" qchat: negative system byte capacity request" exception throw then
  dup qchat-sys-cap @ <= if drop exit then
  { need | newcap new }
  qchat-sys-cap @ 0= if
    QCHAT-INITIAL-SYS-BYTES
  else
    qchat-sys-cap @ dup QCHAT-MAX-CELL 2/ > if
      drop s" qchat: system size overflow" exception throw
    then
    2*
  then to newcap
  need newcap > if need to newcap then
  newcap allocate throw to new
  qchat-sys-buf 0<> if
    qchat-sys-len @ 0> if
      qchat-sys-buf new qchat-sys-len @ move
    then
    qchat-sys-buf free throw
  then
  new to qchat-sys-buf
  newcap qchat-sys-cap ! ;

: qchat-init ( -- )
  qchat-clear  qchat-sys-free
  1 qchat-thinking !  1 qchat-preserve !  0 qchat-effort ! ;

: qchat-ws? ( c -- flag )
  dup bl = over 9 = or over 10 = or swap 13 = or ;
: qchat-trim ( a n -- a n )
  begin dup 0> while
    over c@ qchat-ws? 0= if exit then
    swap 1+ swap 1-
  repeat ;
: qchat-rtrim ( a n -- a n )
  begin dup 0> while
    2dup + 1- c@ qchat-ws? if 1- else exit then
  repeat ;

: qchat-put ( a n -- )
  dup qchat-len @ + qchat-max @ > if 2drop s" qchat: output buffer overflow" exception throw then
  qchat-dst @ qchat-len @ + swap dup qchat-len +! move ;
: qchat-put-nl ( -- )
  qchat-len @ 1+ qchat-max @ > if s" qchat: output buffer overflow" exception throw then
  10 qchat-dst @ qchat-len @ + c!  1 qchat-len +! ;
: qchat-put-str ( a n -- ) qchat-trim qchat-rtrim qchat-put ;
: qchat-put-im-start ( -- ) s" <" qchat-put s" |im_start|>" qchat-put ;
: qchat-put-im-end ( -- ) s" <" qchat-put s" |im_end|>" qchat-put ;
: qchat-put-think-open ( -- ) s" <think" qchat-put s" >" qchat-put ;
: qchat-put-think-close ( -- ) s" </think" qchat-put s" >" qchat-put ;
: qchat-none$ ( -- a u ) qchat-empty 0 ;

: qchat-system$ ( -- a u )
  qchat-sys-len @ dup 0<= if drop 0 0 exit then
  qchat-sys-buf swap ;

: qchat-system! ( a n -- )
  qchat-trim qchat-rtrim { a n }
  n 0< if s" qchat: negative system length" exception throw then
  n qchat-sys-grow
  n 0> if a qchat-sys-buf n move then
  n qchat-sys-len ! ;

: qchat-system-append ( a n -- )
  { a n | sep need }
  n 0< if s" qchat: negative system length" exception throw then
  qchat-sys-len @ 0> if 1 else 0 then to sep
  qchat-sys-len @ QCHAT-MAX-CELL sep - n - > if
    s" qchat: system size overflow" exception throw
  then
  qchat-sys-len @ sep + n + to need
  need qchat-sys-grow
  sep if 10 qchat-sys-buf qchat-sys-len @ + c! then
  n 0> if a qchat-sys-buf qchat-sys-len @ + sep + n move then
  need qchat-sys-len ! ;

: qchat-role$ ( role -- a u )
  dup 0= if drop s" user" exit then
  dup 1 = if drop s" assistant" exit then
  2 = if s" system" exit then
  s" qchat: invalid turn role" exception throw ;

: qchat-add ( role a n -- )
  { role a n | idx text }
  role 2 = qchat-turn-count @ 0= and if
    a n qchat-trim qchat-rtrim qchat-system-append
    exit
  then
  role 0< role 2 > or if
    s" qchat: role must be user, assistant, or system/developer" exception throw
  then
  n 0< if s" qchat: negative turn length" exception throw then
  qchat-turn-count @ 1+ qchat-turn-grow
  qchat-turn-count @ to idx
  n 0= if 1 else n then allocate throw to text
  n 0> if a text n move then
  role idx qchat-turn-rec !
  n    idx qchat-turn-rec cell+ !
  text idx qchat-turn-rec 2 cells + !
  qchat-turn-count @ 1+ qchat-turn-count ! ;

: qchat-turns ( -- n ) qchat-turn-count @ ;
: qchat-enable-thinking! ( flag -- ) qchat-thinking ! ;
: qchat-preserve-thinking! ( flag -- ) qchat-preserve ! ;
: qchat-reasoning-effort! ( n -- )
  dup 0< over 2 > or if drop s" qchat: effort must be 0=xhigh,1=medium,2=low" exception throw then
  qchat-effort ! ;
: qchat-reasoning-instructions$ ( -- a u )
  qchat-thinking @ 0= if qchat-none$ exit then
  qchat-effort @ case
    0 of s" Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer." endof
    2 of s" Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration." endof
    1 of qchat-none$ endof
    qchat-none$
  endcase ;

: qchat-build ( dst max -- len )
  qchat-max ! qchat-dst ! 0 qchat-len !
  qchat-reasoning-instructions$ qchat-rn ! qchat-ra !
  qchat-system$ qchat-sn ! qchat-sa !
  qchat-sn @ 0> qchat-rn @ 0> or if
    qchat-put-im-start s" system" qchat-put qchat-put-nl
    qchat-rn @ 0> if
      qchat-ra @ qchat-rn @ qchat-put
      qchat-sn @ 0> if qchat-put-nl qchat-put-nl then
    then
    qchat-sn @ 0> if qchat-sa @ qchat-sn @ qchat-put then
    qchat-put-im-end qchat-put-nl
  then
  qchat-turns 0 ?do
    qchat-put-im-start
    i qchat-turn-role qchat-role$ qchat-put qchat-put-nl
    i qchat-turn-role 1 = qchat-preserve @ and if
      qchat-put-think-open qchat-put-nl qchat-put-nl
      qchat-put-think-close qchat-put-nl qchat-put-nl
    then
    i qchat-turn$ qchat-put-str
    qchat-put-im-end qchat-put-nl
  loop
  qchat-put-im-start s" assistant" qchat-put qchat-put-nl
  qchat-put-think-open qchat-put-nl
  qchat-thinking @ 0= if qchat-put-nl qchat-put-think-close qchat-put-nl qchat-put-nl then
  qchat-len @ ;
