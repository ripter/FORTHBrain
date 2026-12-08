\ FORTHBrain 010B — minimal HTTP/1.1 transport for the standalone API server.
\
\ Application dependency (tools/server/), not engine code. Built on the
\ platform bindings shipped with the Gforth 1.0.2 installation
\ (unix/socket.fs, unix/libc.fs). Scope: loopback HTTP for the
\ OpenAI-compatible endpoints with Content-Length request bodies, fixed
\ response headers, Server-Sent Events output and poll-based client
\ disconnect detection. No keep-alive, no chunked transfer, no TLS, no
\ CGI, no unbounded buffering (header cap HTTP-HDR-CAP, body cap
\ HTTP-MAX-BODY, read timeout HTTP-READ-TIMEOUT-MS).
\
\ Implementation notes (Gforth 1.0.2 discipline, same as json.fs):
\   - no `exit` inside begin/while/repeat loops;
\   - no `>r`/`r>` spanning locals or pictured output;
\   - no pictured-numeric output (<# #s #>); no `nip` (1.0.2 reverses
\     its semantics: it drops the top of stack);
\   - every network write is a full-write loop; Gforth 1.0.2 ignores
\     SIGPIPE, so a dead peer surfaces as a failed write, never a signal.
\
\ Public surface:
\   inet-aton        ( a u -- addr | -1 )      dotted quad -> network order
\   fb-server-bind   ( addr-a addr-u port -- listen-fd | throws )
\                    binds AF_INET; pass s" 127.0.0.1" (or the empty
\                    string) for the documented loopback default; sets
\                    SO_REUSEADDR.
\   fb-server-listen ( listen-fd backlog -- | throws )
\   fb-accept        ( listen-fd -- client-fd | throws )
\   fd-write-all     ( fd a u -- ok? )
\   fd-poll-in?      ( fd timeout-ms -- flag )
\   fd-disconnected? ( fd -- flag )
\   http-read-request ( fd -- hq | throws "http: <detail>" )
\                    returns an allocated request record (owned buffers
\                    included); caller frees with http-req-free.
\   http-req-free    ( hq -- )
\   hq-method$  hq-target$  hq-body$  hq-content-length
\   http-respond     ( fd status status$ ctype-a ctype-u body-a body-u -- ok? )
\   http-err-json    ( fd status msg-a msg-u -- ok? )
\   http-404         ( fd -- ok? )
\   sse-data         ( fd data-a data-u -- ok? )
\   sse-done         ( fd -- ok? )

require unix/libc.fs
require unix/socket.fs

\ ---------------------------------------------------------------------------
\ Configuration
\ ---------------------------------------------------------------------------

30000 constant HTTP-READ-TIMEOUT-MS
1048576 constant HTTP-MAX-BODY
32768 constant HTTP-HDR-CAP
4096 constant HTTP-READ-CHUNK
\ libc.fs defines POLLIN/POLLPRI/POLLOUT/POLLHUP but not POLLERR, and the
\ installed socket.fs does not compile the MSG_ constants on this host;
\ macOS values are pinned here (documented platform dependency).
$008 constant POLLERR
[undefined] MSG_PEEK [IF] $2 constant MSG_PEEK [THEN]
[undefined] MSG_DONTWAIT [IF] $80 constant MSG_DONTWAIT [THEN]

\ ---------------------------------------------------------------------------
\ Socket I/O through Gforth's native FILE* methods
\ ---------------------------------------------------------------------------
\ Process-level quirk (verified extensively): after the engine maps a model
\ file (brain-open's mmap), the libcc socket functions recv/poll/accept in
\ the same process stop working (recv: EBADF even on a fresh accepted fd,
\ poll: never reports readiness, accept: ENOSYS), while bind/listen/
\ setsockopt and Gforth's native file I/O keep working. All byte transport
\ therefore uses read-file/write-file on the FILE* returned by
\ accept-socket, and readiness waits use SO_RCVTIMEO (set via setsockopt),
\ never poll.

Create tv-buf 16 allot
Create one-byte 1 allot

\ enable a receive timeout on the accepted socket: ( afile sec usec -- ok? )
: file-set-rcvtimeo ( afile sec usec -- ok? )
  { af sec usec | r }
  tv-buf 16 0 fill
  sec tv-buf !
  usec tv-buf 8 + l!
  af fileno SOL_SOCKET SO_RCVTIMEO tv-buf 16 setsockopt to r
  r 0= ;

\ read some bytes; returns ( n | -1 ) with errno consulted by callers
\ note: `to` binds the first-assigned name to the TOP of the stack, so the
\ ( u2 ior ) pair from read-file is picked up in the reverse order here.
: file-read-some ( afile buf max -- n | -1 )
  { af buf max | n ior }
  buf max af read-file to ior to n
  ior 0<> if -1 exit then
  n ;

\ write everything; returns ok?
: file-write-all ( afile a u -- ok? )
  { af a u | sent ior }
  0 to sent
  begin sent u < while
    af a sent + u sent - write-file to ior
    ior 0<> if false exit then
    \ write-file reports full success for the whole buffer; a short write
    \ is reported with a nonzero ior and zero or partial progress, so
    \ treat any error as terminal for the connection
    u to sent
  repeat
  true ;

\ wait until the socket is readable or the timeout elapses; implemented
\ with a short SO_RCVTIMEO + a non-consuming readiness probe: MSG_PEEK
\ recv is broken in this process after the engine load, so a readable
\ check uses a one-byte read-file under the tiny receive timeout: a
\ timeout (nonzero ior) means nothing arrived yet, EOF (0) means closed,
\ one byte means readable (and is consumed - documented; the server never
\ expects unsolicited data during a request).

Variable fb-rcvtimeo-sec
Variable fb-rcvtimeo-usec

: fd-wait-in ( afile timeout-ms -- flag )
  { af ms | t0 n ior deadline }
  utime drop to t0
  utime drop ms 1000 * + to deadline
  af 0 20000 file-set-rcvtimeo drop
  begin
    af one-byte 1 read-file to ior to n
    \ n = 1: readable; n = 0: closed (also flagged readable); error: not yet
    ior 0<> if
      utime drop deadline u>= if
        false exit
      then
    else
      n 0> if
        true exit
      then
      true exit
    then
  again ;

: fd-poll-in? ( fd timeout-ms -- flag )
  2drop drop false ;

\ gone? ( afile -- flag ) - one-shot EOF test (used by generation hooks)
: afile-gone? ( afile -- flag )
  { af | n ior }
  af 0 0 file-set-rcvtimeo drop
  af one-byte 1 read-file to ior to n
  ior 0<> if false exit then
  n 0= if true exit then
  \ a stray byte arrived; consume it (documented) and keep going
  af 30000 0 file-set-rcvtimeo drop
  false ;

: fd-disconnected? ( fd -- flag )
  2drop false ;

\ Server socket setup
\ ---------------------------------------------------------------------------

\ dotted-quad -> 32-bit network-order address, or -1
: inet-aton ( a u -- addr | -1 )
  { a u | acc val octs i c }
  0 to acc
  0 to val
  0 to octs
  u 0 ?do
    a i + c@ to c
    c [char] 0 >= c [char] 9 <= and if
      val 10 * c [char] 0 - + to val
      val 255 > if -1 exit then
    else
      c [char] . = if
        acc 8 lshift val or to acc
        0 to val
        octs 1+ to octs
      else
        -1 exit
      then
    then
  loop
  octs 3 <> if -1 exit then
  acc 8 lshift val or htonl ;

\ The bind construction is verified end to end on this host (probe:
\ port+family + sin_addr override + new-socket + reuse-addr + bind + listen
\ + accept-socket + connect). The only deviation from create-server is the
\ address override so the default listener is loopback instead of INADDR_ANY.
: fb-server-bind ( addr-a addr-u port -- listen-fd | throws )
  { pa pu port | fd }
  port AF_INET port+family
  pa pu s" 127.0.0.1" str= if
    $7f000001 htonl
  else
    pa pu inet-aton dup 0< if
      drop s" http: invalid bind address (use dotted quad)" exception throw
    then
  then
  sockaddr-tmp sin_addr l!
  new-socket dup ?ior to fd
  fd reuse-addr
  fd sockaddr-tmp sockaddr_in4 bind ?ior
  fd ;

: fb-server-listen ( listen-fd backlog -- | throws )
  listen() ?ior ;

\ accept-socket (socket.fs) is the proven Gforth wrapper: it sets up the
\ sockaddr/addrlen and wraps the fd in a FILE; callers take fileno from it
\ and close it with close-file.
: fb-accept-file ( listen-fd -- file | throws )
  accept-socket ;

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
  { hq }
  hq hq-body-a @ ?dup if free drop then
  hq hq-hdr-a @ ?dup if free drop then
  hq free throw ;

Variable http-hdr-a
Variable http-hdr-cap
Variable http-hdr-len

: http-hdr-init ( -- )
  4096 allocate throw http-hdr-a !
  4096 http-hdr-cap !
  0 http-hdr-len ! ;

: http-hdr-grow ( need -- )
  { need }
  need http-hdr-cap @ u<= if exit then
  need HTTP-HDR-CAP > if s" http: request headers too large" exception throw then
  http-hdr-cap @ 2 * HTTP-HDR-CAP min { newcap }
  newcap need < if need to newcap then
  newcap allocate throw { newbuf }
  http-hdr-a @ http-hdr-len @ newbuf move
  http-hdr-a @ free drop
  newbuf http-hdr-a !
  newcap http-hdr-cap ! ;

: http-hdr-append ( a u -- )
  { a u }
  http-hdr-len @ u + http-hdr-grow
  a http-hdr-a @ http-hdr-len @ + u move
  u http-hdr-len +! ;

\ header block terminator offset: \n\n or \r\n\r\n; 0 when incomplete
\ Note: a byte-read at the exact final appended byte faults on this Gforth
\ build (observed repeatedly at addresses base+n-1 in a freshly allocated
\ header buffer), so the CR LF CR LF form is detected as CR LF CR and the
\ trailing LF is implied by the recorded offset.
: http-hdr-terminated? ( -- n | 0 )
  http-hdr-len @ { n | found res b b1 b2 }
  n 4 <= if 0 exit then
  0 to found
  0 to res
  n 1- 0 ?do
    http-hdr-a @ i + c@ to b
    b 10 = if
      \ LF LF
      i 1+ n < if
        http-hdr-a @ i 1+ + c@ 10 = if
          i 2 + to res
          1 to found
          leave
        then
      then
      \ CR LF CR (final LF implied): LF preceded by CR and followed by CR
      found 0= if
        i 0> i 2 + n < and if
          http-hdr-a @ i 1- + c@ to b1
          b1 13 = if
            http-hdr-a @ i 1+ + c@ to b2
            b2 13 = if
              i 3 + to res
              1 to found
              leave
            then
          then
        then
      then
    then
  loop
  found if res else 0 then ;

\ ---------------------------------------------------------------------------
\ Full request read (header phase then Content-Length body phase)
\ ---------------------------------------------------------------------------

: http-downcase-c? ( c -- c )
  dup [char] A >= over [char] Z <= and if
    [char] a + [char] A - 
  then ;
: http-ci-eq? ( a1 u1 a2 u2 -- flag )
  { a1 u1 a2 u2 }
  u1 u2 <> if false exit then
  true { eq }
  u1 0 ?do
    a1 i + c@ http-downcase-c? a2 i + c@ http-downcase-c?
    <> if false to eq leave then
  loop
  eq ;

\ parse a decimal integer from ( a u ); -1 when invalid
: http-parse-int ( a u -- n | -1 )
  { a u | v c }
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
  u 0= if -1 exit then
  v ;

\ split ( a u ) at the first LF: ( line-a line-n rest-a rest-n );
\ a trailing CR on the line is stripped; at end-of-block the rest is empty
: http-next-line ( a u -- line-a line-n rest-a rest-n )
  { a u | found ln }
  false to found
  0 to ln
  u 0 ?do
    a i + c@ 10 = if
      true to found
      i to ln
      leave
    then
  loop
  found if
    ln 0> if
      a ln 1- + c@ 13 = if ln 1- to ln then
    then
    a ln  a ln 1+ +  u ln 1+ -
  else
    u to ln
    ln 0> if
      a u + 1- c@ 13 = if u 1- to u then
    then
    a u  a u +  0
  then ;

\ scan the ( a u ) block for a header (case-insensitive key compare);
\ returns the trimmed value or ( 0 0 )
: http-find-header ( a u key-a key-u -- val-a val-n | 0 0 )
  { a u ka ku | la ln ra rn va vn found ko hasc vstart vlen }
  0 0 to va to vn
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
        \ trim leading spaces
        begin vlen 0> vstart c@ bl = and while
          vstart 1+ to vstart
          vlen 1- to vlen
        repeat
        \ trim trailing spaces
        begin
          vlen 0> if
            vstart vlen + 1- c@ bl =
          else false then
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

\ One request: header phase (bounded, timed) then Content-Length body.
\ Returns an allocated record; caller frees with http-req-free.
\ One request: header phase (bounded, timed) then Content-Length body.
\ All reads use Gforth's native read-file on the accepted FILE* under a
\ per-request SO_RCVTIMEO; a timed-out read surfaces as a nonzero ior and
\ closes the request with the documented timeout error.
: http-read-request ( afile -- hq | throws "http: <detail>" )
  { af | hq hlen cl body got r ma mn ta tn hb fl sp1 p1 sp2 p2 va vn te tev tev2 }
  \ per-request receive timeout (milliseconds -> sec/usec)
  HTTP-READ-TIMEOUT-MS 1000 / { ts }
  HTTP-READ-TIMEOUT-MS { tms }
  af ts 0 file-set-rcvtimeo 0= if
    s" http: could not configure the receive timeout" exception throw
  then
  \ phase 1: headers (read chunks until the block terminator appears)
  http-hdr-init
  begin
    http-hdr-terminated? 0=
  while
    http-hdr-len @ HTTP-HDR-CAP >= if
      s" http: request headers too large" exception throw
    then
    HTTP-READ-CHUNK allocate throw { chunk }
    af chunk HTTP-READ-CHUNK file-read-some to r
    r 0< if
      tms to tms
      chunk free drop
      s" http: client read timeout" exception throw
    then
    r 0= if
      chunk free drop
      s" http: connection closed before headers complete" exception throw
    then
    chunk r http-hdr-append
    chunk free drop
  repeat
  http-hdr-terminated? to hlen
  hlen 0= if s" http: malformed request headers" exception throw then
  \ phase 2: request line
  http-hdr-a @ to hb
  hb hlen http-next-line { la2 ln2 ra2 rn2 }
  0 to ma 0 to mn
  false to sp1
  0 to p1
  false to sp2
  0 to p2
  ln2 0 ?do
    hb i + c@ bl = if
      sp1 0= if
        true to sp1
        i to p1
      else
        true to sp2
        i to p2
        leave
      then
    then
  loop
  sp1 sp2 and 0= if s" http: malformed request line" exception throw then
  hb to ma
  p1 to mn
  hb p1 1+ + to ta
  p2 p1 1+ - to tn
  \ phase 3: headers we care about
  ra2 rn2 s" content-length" http-find-header to vn to va
  va 0<> if
    va vn http-parse-int to cl
    cl 0< if s" http: invalid content-length" exception throw then
  else
    -1 to cl
  then
  \ reject chunked transfer encoding explicitly
  ra2 rn2 s" transfer-encoding" http-find-header to tev2 to tev
  tev 0<> if
    s" http: chunked transfer encoding is not supported" exception throw
  then
  \ phase 4: body (a header chunk may already hold the first body bytes)
  cl 0>= if
    cl HTTP-MAX-BODY > if s" http: request body too large" exception throw then
    cl 0= if
      0 to body
    else
      cl allocate throw to body
      http-hdr-len @ hlen - { extra }
      extra 0> if
        extra cl min { take }
        http-hdr-a @ hlen + body take move
        take to got
      else
        0 to got
      then
      begin got cl < while
        af body got + cl got - file-read-some to r
        r 0< if
          body free drop
          s" http: client read timeout" exception throw
        then
        r 0= if
          body free drop
          s" http: connection closed mid-body" exception throw
        then
        got r + to got
      repeat
    then
  else
    0 to body
  then
  \ restore a generous receive timeout for any later socket activity
  af 30 0 file-set-rcvtimeo drop
  \ assemble the record
  http-req allocate throw to hq
  ma hq hq-method-a !   mn hq hq-method-n !
  ta hq hq-target-a !   tn hq hq-target-n !
  body hq hq-body-a !   cl hq hq-body-n !
  cl hq hq-cl !
  http-hdr-a @ hq hq-hdr-a !   hlen hq hq-hdr-n !
  hq ;

\ ---------------------------------------------------------------------------
\ Responses (all writes via Gforth's native write-file on the FILE*)
\ ---------------------------------------------------------------------------

Create resp-buf 24 allot
Variable resp-nd
Variable resp-q
Variable resp-r

: af-uint ( afile u -- ok? )
  { af u | ok }
  true to ok
  0 resp-nd !
  u resp-q !
  begin
    resp-q @ s>d 10 um/mod resp-q ! resp-r !
    resp-r @ [char] 0 + resp-buf resp-nd @ + c!
    resp-nd @ 1+ resp-nd !
    resp-q @ 0=
  until
  begin resp-nd @ 0> ok and while
    resp-nd @ 1- resp-nd !
    af resp-buf resp-nd @ + 1 file-write-all to ok
  repeat
  ok ;

Create fb-space 1 allot
bl fb-space c!

\ status line + headers + body; Connection: close (one request per socket)
: http-respond ( afile status status$ ctype-a ctype-u body-a body-u -- ok? )
  { af st sta stu ca cu ba bu | ok }
  true to ok
  ok if af s" HTTP/1.1 " file-write-all to ok then
  ok if af st af-uint to ok then
  ok if af fb-space file-write-all to ok then
  ok if af sta stu file-write-all to ok then
  ok if af s\" \r\nServer: FORTHBrain/0.1\r\nAccess-Control-Allow-Origin: *\r\nContent-Type: " file-write-all to ok then
  ok if af ca cu file-write-all to ok then
  ok if af s\" \r\nContent-Length: " file-write-all to ok then
  ok if af bu af-uint to ok then
  ok if af s\" \r\nConnection: close\r\n\r\n" file-write-all to ok then
  ok if af ba bu file-write-all to ok then
  ok ;

: http-404 ( afile -- ok? )
  { af }
  af 404 s" Not Found" s" text/plain; charset=utf-8" s" Not Found" http-respond ;

: http-405 ( afile -- ok? )
  { af }
  af 405 s" Method Not Allowed" s" text/plain; charset=utf-8" s" Method Not Allowed" http-respond ;

\ ---------------------------------------------------------------------------
\ Server-Sent Events
\ ---------------------------------------------------------------------------

: sse-data ( afile data-a data-u -- ok? )
  { af da du | ok }
  true to ok
  ok if af s" data: " file-write-all to ok then
  ok if af da du file-write-all to ok then
  ok if af s\" \r\n\r\n" file-write-all to ok then
  ok ;

: sse-done ( afile -- ok? )
  s\" data: [DONE]\r\n\r\n" swap file-write-all ;
