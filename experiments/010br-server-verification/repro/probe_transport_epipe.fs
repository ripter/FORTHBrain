\ 010B.R decisive probe: does the real httpd.fs transport throw -2049 when writing
\ to a peer-closed socket, or does fd-write-all return false as designed?
require unix/libc.fs
require unix/socket.fs
s" /Users/<user>/dev/FORTHBrain/tools/server/httpd.fs" required

Variable p-cfd
Variable p-sfd

: probe-main ( -- )
  18799 fb-server-bind { lfd }
  lfd 4 fb-server-listen
  \ client socket, connect to our own listener
  AF_INET 18799 port+family
  $7f000001 htonl sockaddr-tmp sin_addr l!
  new-socket dup ?ior p-sfd !
  p-sfd @ sockaddr-tmp sockaddr_in4 connect ?ior
  lfd 0 0 accept() p-cfd !
  ." accepted cfd=" p-cfd @ . cr
  \ close the peer so writes hit EPIPE
  p-sfd @ close drop
  s" HELLO-WORLD" { a u }
  ['] p-cfd @ a u fd-write-all catch { code ok }
  code 0<> if
    ." RESULT: fd-write-all THREW code=" code . ." msg=[" code error$ type ." ]" cr
  else
    ." RESULT: fd-write-all returned ok=" ok . cr
  then
  \ same again via sse-data
  ['] p-cfd @ a u sse-data catch { c2 ok2 }
  c2 0<> if
    ." RESULT: sse-data THREW code=" c2 . ." msg=[" c2 error$ type ." ]" cr
  else
    ." RESULT: sse-data returned ok=" ok2 . cr
  then
  \ and via http-respond
  ['] p-cfd @ 200 s" OK" s" text/plain" a u http-respond catch { c3 ok3 }
  c3 0<> if
    ." RESULT: http-respond THREW code=" c3 . ." msg=[" c3 error$ type ." ]" cr
  else
    ." RESULT: http-respond returned ok=" ok3 . cr
  then
  p-cfd @ fd-close
  lfd close drop ;

probe-main
bye
