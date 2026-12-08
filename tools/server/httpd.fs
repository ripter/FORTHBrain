\ FORTHBrain 010B.1 — minimal HTTP/1.1 transport for the standalone API server.
\
\ Application dependency (tools/server/), not engine code. Built on the
\ platform bindings shipped with the Gforth 1.0.2 installation
\ (unix/socket.fs, unix/libc.fs). Scope: loopback HTTP for the
\ OpenAI-compatible endpoints with Content-Length request bodies, fixed
\ response headers, Server-Sent Events output, and poll-based client
\ disconnect detection. No keep-alive, no chunked transfer, no TLS, no
\ CGI, no unbounded buffering (header cap HTTP-MAX-HDR-BYTES, configurable
\ body cap http-max-body, configurable timeout http-read-timeout-ms).
\
\ Implementation notes (Gforth 1.0.2):
\   - Never name a local `fd` in any word that accesses `pollfd` fields
\     (`fd`, `events`, `revents`), or the local will shadow the struct field.
\   - Never call `exit` inside `begin/while/repeat` or `?do/loop` without
\     `unloop`; prefer `leave` with a result local.
\   - Every network write is a full-write loop; Gforth 1.0.2 ignores SIGPIPE,
\     so a dead peer surfaces as a failed write.
\
\ Public surface:
\   inet-aton         ( a u -- addr | -1 )      dotted quad -> network order
\   fb-server-bind    ( addr-a addr-u port -- listen-fd | throws )
\   fb-server-listen  ( listen-fd backlog -- | throws )
\   fb-accept         ( listen-fd -- client-fd | throws )
\   fd-close          ( sockfd -- )
\   fd-poll-in?       ( sockfd timeout-ms -- flag )
\   fd-read-some      ( sockfd buf max timeout-ms -- n )
\   fd-write-all      ( sockfd a u -- ok? )
\   fd-disconnected?  ( sockfd -- flag )
\   http-read-request ( sockfd -- hq | throws "http: <detail>" )
\   http-req-free     ( hq -- )
\   hq-method$  hq-target$  hq-body$  hq-content-length
\   http-respond      ( sockfd status status$ ctype-a ctype-u body-a body-u -- ok? )
\   http-404          ( sockfd -- ok? )
\   http-405          ( sockfd -- ok? )
\   sse-data          ( sockfd data-a data-u -- ok? )
\   sse-done          ( sockfd -- ok? )

require unix/libc.fs
require unix/socket.fs
require signal.fs

\ ---------------------------------------------------------------------------
\ Configuration
\ ---------------------------------------------------------------------------

32768 constant HTTP-MAX-HDR-BYTES
4096  constant HTTP-READ-CHUNK

Variable http-read-timeout-ms  30000 http-read-timeout-ms !
Variable http-max-body         1048576 http-max-body !

\ macOS / BSD platform constants (verified against sys/poll.h, sys/socket.h,
\ sys/errno.h on this host)
$008 constant POLLERR
[undefined] MSG_PEEK [IF] $2 constant MSG_PEEK [THEN]
[undefined] MSG_DONTWAIT [IF] $80 constant MSG_DONTWAIT [THEN]
4  constant HTTP-EINTR
35 constant HTTP-EAGAIN

\ ---------------------------------------------------------------------------
\ Low-level POSIX fd I/O (raw socket descriptors via unix/libc.fs & socket.fs)
\ ---------------------------------------------------------------------------

Create pfd-buf pollfd allot
Create one-byte 1 allot
Create http-chunk-buf HTTP-READ-CHUNK allot

: fd-close ( sockfd -- )
  close drop ;

: fd-poll-in? ( sockfd timeout-ms -- flag )
  { sfd ms | r }
  sfd POLLIN pfd-buf fds!+ drop
  pfd-buf 1 ms poll to r
  r 0> if
    pfd-buf revents w@ POLLIN POLLHUP or POLLERR or and 0<>
  else
    false
  then ;

\ Wait up to timeout-ms for readability, then read up to max bytes.
\ Returns: >0 bytes read, 0 on EOF, -1 on timeout, -2 on read error.
: fd-read-some ( sockfd buf max timeout-ms -- n )
  { sfd buf max ms | r done res }
  sfd ms fd-poll-in? 0= if -1 exit then
  0 to done
  -2 to res
  begin done 0= while
    sfd buf max read to r
    r 0>= if
      r to res
      1 to done
    else
      errno HTTP-EINTR <> if
        -2 to res
        1 to done
      then
    then
  repeat
  res ;

\ Write entire buffer; returns true on success, false on peer/write failure.
: fd-write-all ( sockfd a u -- ok? )
  { sfd a u | sent w failed }
  u 0<= if true exit then
  0 to sent
  0 to failed
  begin sent u < failed 0= and while
    sfd a sent + u sent - write to w
    w 0> if
      sent w + to sent
    else
      w 0= if
        1 to failed
      else
        errno HTTP-EINTR <> if
          1 to failed
        then
      then
    then
  repeat
  failed 0= ;

\ Non-consuming client disconnect check (used by generation token hook).
: fd-disconnected? ( sockfd -- flag )
  { sfd | r rev n e }
  sfd POLLIN POLLHUP or POLLERR or pfd-buf fds!+ drop
  pfd-buf 1 0 poll to r
  r 0<= if false exit then
  pfd-buf revents w@ to rev
  rev POLLHUP POLLERR or and 0<> if true exit then
  rev POLLIN and 0<> if
    sfd one-byte 1 MSG_PEEK MSG_DONTWAIT or recv to n
    n 0= if true exit then
    n 0< if
      errno to e
      e HTTP-EAGAIN <> e HTTP-EINTR <> and if true exit then
    then
  then
  false ;

\ Briefly drain any unread client bytes after an early error response (e.g.
\ 413/400/501) so closing the socket emits a clean TCP FIN rather than RST
\ on macOS while the client is still transmitting its request body.
: fd-drain-brief ( sockfd -- )
  { sfd | n }
  16 0 ?do
    sfd 20 fd-poll-in? 0= if leave then
    sfd http-chunk-buf HTTP-READ-CHUNK MSG_DONTWAIT recv to n
    n 0<= if leave then
  loop ;

\ ---------------------------------------------------------------------------
\ Server socket setup and accept
\ ---------------------------------------------------------------------------

\ dotted-quad -> 32-bit network-order address, or -1
: inet-aton ( a u -- addr | -1 )
  { a u | acc val octs digits c bad }
  u 0= if -1 exit then
  0 to acc
  0 to val
  0 to octs
  0 to digits
  0 to bad
  u 0 ?do
    a i + c@ to c
    c [char] 0 >= c [char] 9 <= and if
      val 10 * c [char] 0 - + to val
      digits 1+ to digits
      val 255 > if 1 to bad leave then
    else
      c [char] . = if
        digits 0= octs 3 >= or if 1 to bad leave then
        acc 8 lshift val or to acc
        0 to val
        0 to digits
        octs 1+ to octs
      else
        1 to bad leave
      then
    then
  loop
  bad 0<> octs 3 <> or digits 0= or if -1 exit then
  acc 8 lshift val or htonl ;

: fb-server-bind ( addr-a addr-u port -- listen-fd | throws )
  { pa pu port | lfd }
  port AF_INET port+family
  pu 0= pa pu s" 127.0.0.1" str= or pa pu s" localhost" str= or if
    $7f000001 htonl
  else
    pa pu inet-aton dup 0< if
      drop s" http: invalid bind address (use dotted quad)" exception throw
    then
  then
  sockaddr-tmp sin_addr l!
  new-socket dup ?ior to lfd
  lfd reuse-addr
  lfd sockaddr-tmp sockaddr_in4 bind ?ior
  lfd ;

: fb-server-listen ( listen-fd backlog -- | throws )
  listen() ?ior ;

\ Poll listen-fd in bounded 250ms slices so SIGINT (-28) and SIGTERM
\ (fb-term-requested?) unwind cleanly at the Forth boundary, then accept() a
\ raw client POSIX socket descriptor.
\   Data stack:  ( listen-fd -- client-fd )
\   FP stack:    ( -- )
\   Ownership:   Caller owns the returned client-fd and must close it via fd-close.
\   Exceptions:  Throws -28 on SIGINT/SIGTERM/EINTR; throws "http: ..." on error.
: fb-accept ( listen-fd -- client-fd | throws )
  { lfd | pr cfd }
  begin
    fb-term-requested? if -28 throw then
    lfd POLLIN pfd-buf fds!+ drop
    pfd-buf 1 250 poll to pr
    fb-term-requested? if -28 throw then
    pr 0< if
      errno HTTP-EINTR = if -28 throw then
      s" http: accept poll failed" exception throw
    then
    pr 0> if
      lfd 0 0 accept() to cfd
      cfd 0>= if cfd exit then
      errno HTTP-EINTR = if -28 throw then
      errno HTTP-EAGAIN <> if
        s" http: accept failed" exception throw
      then
    then
  again ;

\ ---------------------------------------------------------------------------
\ Request reading
\ ---------------------------------------------------------------------------

begin-structure http-req
  field: hq-method-a
  field: hq-method-n
  field: hq-target-a
  field: hq-target-n
  field: hq-body-a      \ owned allocation or 0
  field: hq-body-n
  field: hq-cl          \ content-length (-1 when absent)
  field: hq-hdr-a       \ owned header buffer
  field: hq-hdr-n
end-structure

: hq-method$ ( hq -- a u ) dup hq-method-a @ swap hq-method-n @ ;
: hq-target$ ( hq -- a u ) dup hq-target-a @ swap hq-target-n @ ;
: hq-body$ ( hq -- a u ) dup hq-body-a @ swap hq-body-n @ ;
: hq-content-length ( hq -- n ) hq-cl @ ;
: http-req-free ( hq -- )
  dup 0= if drop exit then
  { hq }
  hq hq-body-a @ ?dup if free drop then
  hq hq-hdr-a @ ?dup if free drop then
  hq free throw ;

Variable http-hdr-a
Variable http-hdr-cap
Variable http-hdr-len
Variable http-body-tmp

: http-hdr-init ( -- )
  4096 allocate throw http-hdr-a !
  4096 http-hdr-cap !
  0 http-hdr-len ! ;

: http-hdr-cleanup ( -- )
  http-hdr-a @ ?dup if free drop 0 http-hdr-a ! then
  0 http-hdr-cap !
  0 http-hdr-len !
  http-body-tmp @ ?dup if free drop 0 http-body-tmp ! then ;

: http-hdr-grow ( need -- )
  { need }
  need http-hdr-cap @ u<= if exit then
  need HTTP-MAX-HDR-BYTES > if s" http: request headers too large" exception throw then
  http-hdr-cap @ 2 * HTTP-MAX-HDR-BYTES min { newcap }
  newcap need < if need to newcap then
  newcap allocate throw { newbuf }
  http-hdr-a @ newbuf http-hdr-len @ move
  http-hdr-a @ free drop
  newbuf http-hdr-a !
  newcap http-hdr-cap ! ;

: http-hdr-append ( a u -- )
  { a u }
  http-hdr-len @ u + http-hdr-grow
  a http-hdr-a @ http-hdr-len @ + u move
  u http-hdr-len +! ;

\ Header block terminator offset (\r\n\r\n or \n\n); 0 when incomplete.
: http-hdr-terminated? ( -- n | 0 )
  http-hdr-len @ { n | b res }
  n 2 < if 0 exit then
  0 to res
  n 1- 0 ?do
    http-hdr-a @ i + c@ to b
    b 10 = if
      http-hdr-a @ i 1+ + c@ 10 = if
        i 2 + to res
        leave
      then
    then
    b 13 = if
      i 3 + n < if
        http-hdr-a @ i 1+ + c@ 10 =
        http-hdr-a @ i 2 + + c@ 13 = and
        http-hdr-a @ i 3 + + c@ 10 = and if
          i 4 + to res
          leave
        then
      then
    then
  loop
  res ;

\ ---------------------------------------------------------------------------
\ Header & request line helpers
\ ---------------------------------------------------------------------------

: http-downcase-c? ( c -- c )
  dup [char] A >= over [char] Z <= and if
    [char] a + [char] A -
  then ;

: http-ci-eq? ( a1 u1 a2 u2 -- flag )
  { a1 u1 a2 u2 | eq }
  u1 u2 <> if false exit then
  true to eq
  u1 0 ?do
    a1 i + c@ http-downcase-c? a2 i + c@ http-downcase-c?
    <> if false to eq leave then
  loop
  eq ;

\ Parse a non-negative decimal integer from ( a u ); -1 when invalid.
: http-parse-int ( a u -- n | -1 )
  { a u | v c }
  u 0<= u 15 > or if -1 exit then
  0 to v
  u 0 ?do
    a i + c@ to c
    c [char] 0 >= c [char] 9 <= and if
      v 10 * c [char] 0 - + to v
    else
      -1 to v
      leave
    then
  loop
  v ;

\ Split ( a u ) at first LF: ( line-a line-n rest-a rest-n ).
\ Strips trailing CR from line-n while advancing rest past LF.
: http-next-line ( a u -- line-a line-n rest-a rest-n )
  { a u | found nl ln }
  false to found
  0 to nl
  u 0 ?do
    a i + c@ 10 = if
      true to found
      i to nl
      leave
    then
  loop
  found if
    nl to ln
    ln 0> if
      a ln 1- + c@ 13 = if ln 1- to ln then
    then
    a ln  a nl 1+ +  u nl 1+ -
  else
    u to ln
    ln 0> if
      a ln 1- + c@ 13 = if ln 1- to ln then
    then
    a ln  a u +  0
  then ;

: http-hws? ( c -- flag )
  dup bl = swap 9 = or ;

\ Scan header block ( a u ) for header name (case-insensitive); returns trimmed
\ value ( val-a val-n ) or ( 0 0 ).
: http-find-header ( a u key-a key-u -- val-a val-n | 0 0 )
  { a u ka ku | la ln ra rn va vn found ko hasc vstart vlen }
  0 to va  0 to vn
  false to found
  begin found 0= u 0> and while
    a u http-next-line to rn to ra to ln to la
    false to hasc
    0 to ko
    ln 0 ?do
      la i + c@ [char] : = if
        true to hasc
        i to ko
        leave
      then
    loop
    hasc if
      la ko ka ku http-ci-eq? if
        la ko 1+ + to vstart
        ln ko 1+ - to vlen
        begin
          vlen 0> if vstart c@ http-hws? else false then
        while
          vstart 1+ to vstart
          vlen 1- to vlen
        repeat
        begin
          vlen 0> if vstart vlen + 1- c@ http-hws? else false then
        while
          vlen 1- to vlen
        repeat
        vstart to va
        vlen to vn
        true to found
      then
    then
    ra to a
    rn to u
  repeat
  va vn ;

: http-remaining-ms ( deadline-us -- ms )
  utime drop - 1000 / 1 max ;

: (http-read-request) ( sockfd -- hq )
  { sfd | deadline rem-ms r hlen hb ma mn ta tn va vn cl te tev2 body got hq }
  0 http-body-tmp !
  utime drop http-read-timeout-ms @ 1000 * + to deadline
  http-hdr-init
  \ phase 1: read headers until \r\n\r\n or \n\n
  begin
    http-hdr-terminated? 0=
  while
    http-hdr-len @ HTTP-MAX-HDR-BYTES >= if
      s" http: request headers too large" exception throw
    then
    utime drop deadline u>= if
      s" http: client read timeout" exception throw
    then
    deadline http-remaining-ms to rem-ms
    sfd http-chunk-buf HTTP-READ-CHUNK rem-ms fd-read-some to r
    r -1 = if s" http: client read timeout" exception throw then
    r 0< if s" http: client read failed" exception throw then
    r 0= if s" http: connection closed before headers complete" exception throw then
    http-chunk-buf r http-hdr-append
  repeat
  http-hdr-terminated? to hlen
  hlen 0= if s" http: malformed request headers" exception throw then
  \ phase 2: request line (METHOD SP TARGET SP HTTP/1.x)
  http-hdr-a @ to hb
  hb hlen http-next-line { la2 ln2 ra2 rn2 }
  0 to ma  0 to mn
  false { sp1 }  0 { p1 }
  false { sp2 }  0 { p2 }
  ln2 0 ?do
    la2 i + c@ bl = if
      sp1 0= if
        true to sp1  i to p1
      else
        true to sp2  i to p2
        leave
      then
    then
  loop
  sp1 sp2 and 0= if s" http: malformed request line" exception throw then
  la2 to ma  p1 to mn
  la2 p1 1+ + to ta  p2 p1 1+ - to tn
  la2 p2 1+ + { va2 }  ln2 p2 1+ - { vn2 }
  mn 0= tn 0= or if s" http: malformed request line" exception throw then
  ta c@ [char] / <> if s" http: malformed request target" exception throw then
  vn2 7 < if s" http: unsupported HTTP version" exception throw then
  va2 7 s" HTTP/1." compare 0<> if s" http: unsupported HTTP version" exception throw then
  \ phase 3: headers
  ra2 rn2 s" content-length" http-find-header to vn to va
  va 0<> if
    va vn http-parse-int to cl
    cl 0< if s" http: invalid content-length" exception throw then
  else
    -1 to cl
  then
  ra2 rn2 s" transfer-encoding" http-find-header to tev2 to te
  te 0<> if
    s" http: chunked transfer encoding is not supported" exception throw
  then
  \ phase 4: body
  cl 0> if
    cl http-max-body @ > if s" http: request body too large" exception throw then
    cl allocate throw to body
    body http-body-tmp !
    http-hdr-len @ hlen - { extra }
    extra 0> if
      extra cl min { take }
      http-hdr-a @ hlen + body take move
      take to got
    else
      0 to got
    then
    begin got cl < while
      utime drop deadline u>= if
        s" http: client read timeout" exception throw
      then
      deadline http-remaining-ms to rem-ms
      sfd body got + cl got - rem-ms fd-read-some to r
      r -1 = if s" http: client read timeout" exception throw then
      r 0< if s" http: client read failed" exception throw then
      r 0= if s" http: connection closed mid-body" exception throw then
      got r + to got
    repeat
  else
    0 to body
  then
  \ assemble record and transfer ownership
  http-req allocate throw to hq
  ma hq hq-method-a !   mn hq hq-method-n !
  ta hq hq-target-a !   tn hq hq-target-n !
  body hq hq-body-a !   cl 0 max hq hq-body-n !
  cl hq hq-cl !
  http-hdr-a @ hq hq-hdr-a !   hlen hq hq-hdr-n !
  0 http-hdr-a !  0 http-hdr-cap !  0 http-hdr-len !
  0 http-body-tmp !
  hq ;

: http-read-request ( sockfd -- hq | throws "http: <detail>" )
  ['] (http-read-request) catch ?dup if
    http-hdr-cleanup
    throw
  then ;

\ ---------------------------------------------------------------------------
\ Responses (raw POSIX fd write-all)
\ ---------------------------------------------------------------------------

Create resp-buf 24 allot
Variable resp-nd
Variable resp-q
Variable resp-r

: fd-uint ( sockfd u -- ok? )
  { sfd u | ok }
  true to ok
  0 resp-nd !
  u resp-q !
  begin
    resp-q @ 0 10 um/mod resp-q ! resp-r !
    resp-r @ [char] 0 + resp-buf resp-nd @ + c!
    resp-nd @ 1+ resp-nd !
    resp-q @ 0=
  until
  begin resp-nd @ 0> ok and while
    resp-nd @ 1- resp-nd !
    sfd resp-buf resp-nd @ + 1 fd-write-all to ok
  repeat
  ok ;

\ Status line + headers + body; Connection: close (one request per socket).
: http-respond ( sockfd status status$ ctype-a ctype-u body-a body-u -- ok? )
  { sfd st sta stu ca cu ba bu | ok }
  true to ok
  ok if sfd s" HTTP/1.1 " fd-write-all to ok then
  ok if sfd st fd-uint to ok then
  ok if sfd s"  " fd-write-all to ok then
  ok if sfd sta stu fd-write-all to ok then
  ok if sfd s\" \r\nServer: FORTHBrain/0.1\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: " fd-write-all to ok then
  ok if sfd ca cu fd-write-all to ok then
  ok if sfd s\" \r\nContent-Length: " fd-write-all to ok then
  ok if sfd bu fd-uint to ok then
  ok if sfd s\" \r\nConnection: close\r\n\r\n" fd-write-all to ok then
  ok bu 0> and if sfd ba bu fd-write-all to ok then
  ok ;

: http-404 ( sockfd -- ok? )
  { sfd }
  sfd 404 s" Not Found" s" text/plain; charset=utf-8" s" Not Found" http-respond ;

: http-405 ( sockfd -- ok? )
  { sfd }
  sfd 405 s" Method Not Allowed" s" text/plain; charset=utf-8" s" Method Not Allowed" http-respond ;

\ ---------------------------------------------------------------------------
\ Server-Sent Events
\ ---------------------------------------------------------------------------

: sse-data ( sockfd data-a data-u -- ok? )
  { sfd da du | ok }
  true to ok
  ok if sfd s" data: " fd-write-all to ok then
  ok if sfd da du fd-write-all to ok then
  ok if sfd s\" \r\n\r\n" fd-write-all to ok then
  ok ;

: sse-done ( sockfd -- ok? )
  s\" data: [DONE]\r\n\r\n" fd-write-all ;
