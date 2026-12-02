\ FORTHBrain Experiment 009D — text-only Qwen3.5/3.8 chat serializer.
\
\ Reusable model-specific formatter; no CLI or application state. Supports:
\   - one/multiple leading system messages (merged with newlines);
\   - user and assistant turns;
\   - generation-prompt construction;
\   - thinking on/off, reasoning effort xhigh/medium/low, preserve-thinking on/off.
\
\ Tool calls, image/video content, Jinja, and reasoning-content history are not
\ implemented. Unsupported requests throw rather than silently changing bytes.

16 constant QCHAT-MAX-TURNS
4096 constant QCHAT-TURN-CAP
1024 constant QCHAT-SYS-CAP

Create qchat-roles QCHAT-MAX-TURNS cells allot
Create qchat-lens  QCHAT-MAX-TURNS cells allot
Create qchat-texts QCHAT-MAX-TURNS QCHAT-TURN-CAP * allot
Create qchat-sys QCHAT-SYS-CAP allot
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

: qchat-init ( -- )
  0 qchat-turn-count !  0 qchat-sys-len !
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

: qchat-system$ ( -- a u ) qchat-sys qchat-sys-len @ ;
: qchat-system! ( a n -- )
  qchat-trim qchat-rtrim dup QCHAT-SYS-CAP > if 2drop s" qchat: system too long" exception throw then
  dup qchat-sys-len !  qchat-sys swap move ;
: qchat-system-append ( a n -- )
  { a n }
  qchat-sys-len @ n + 1+ QCHAT-SYS-CAP > if s" qchat: system too long" exception throw then
  qchat-system$ nip 0> if 10 qchat-sys qchat-sys-len @ + c! 1 qchat-sys-len +! then
  a qchat-sys qchat-sys-len @ + n move
  qchat-sys-len @ n + qchat-sys-len ! ;

: qchat-add ( role a n -- )
  { role a n | idx }
  role 2 = if
    qchat-turn-count @ 0<> if s" qchat: system/developer message must be leading" exception throw then
    a n qchat-trim qchat-rtrim qchat-system-append
  else
    role 0<> role 1 <> and if s" qchat: role must be user or assistant" exception throw then
    n QCHAT-TURN-CAP >= if s" qchat: turn too long" exception throw then
    qchat-turn-count @ QCHAT-MAX-TURNS >= if s" qchat: history full" exception throw then
    qchat-turn-count @ to idx
    role qchat-roles idx cells + !
    n qchat-lens idx cells + !
    a qchat-texts idx QCHAT-TURN-CAP * + n move
    qchat-turn-count @ 1+ qchat-turn-count !
  then ;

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
  qchat-turns 0 do
    qchat-put-im-start
    qchat-roles i cells + @ 0= if s" user" else s" assistant" then qchat-put qchat-put-nl
    qchat-roles i cells + @ 1 = qchat-preserve @ and if
      qchat-put-think-open qchat-put-nl qchat-put-nl
      qchat-put-think-close qchat-put-nl qchat-put-nl
    then
    qchat-texts i QCHAT-TURN-CAP * +
    qchat-lens i cells + @ qchat-put-str
    qchat-put-im-end qchat-put-nl
  loop
  qchat-put-im-start s" assistant" qchat-put qchat-put-nl
  qchat-put-think-open qchat-put-nl
  qchat-thinking @ 0= if qchat-put-nl qchat-put-think-close qchat-put-nl qchat-put-nl then
  qchat-len @ ;
