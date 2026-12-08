\ FORTHBrain standalone OpenAI-compatible inference server entry point (010B).
\
\ The server is a separate application that consumes forthbrain.fs exactly
\ like the interactive CLI; it adds the HTTP transport (tools/server/) and
\ the OpenAI-compatible mapping. Start from the repository root:
\
\   gforth server.fs --model qwen35-0.8b --port 18632
\
\ The engine (src/, forthbrain.fs) has no HTTP or JSON dependency; the
\ server application is self-contained under tools/server/.

s" sh tools/cli/ensure-gforth-libcc.sh >/dev/null 2>&1" system
require unix/libc.fs
: server-default-libdir ( -- )
  s" FORTHBRAIN_LIBDIR" getenv nip if exit then
  s" build/libforth_q4q8.dylib" file-status nip 0= if
    s" FORTHBRAIN_LIBDIR" s" build" 1 setenv drop
  then ;
server-default-libdir
require tools/server/api.fs

Variable server-lfd

\ startup guard: diagnostics are printed verbatim, then we exit cleanly
: server-start ( -- )
  api-start server-lfd !
  api-banner ;

: server-main ( -- )
  ['] server-start catch { c2 }
  c2 ?dup if
    c2 error$ type cr
    stdout flush-file drop
    1 (bye)
  then
  \ SIGINT (-28, User interrupt) unwinds cleanly from fb-accept; any other
  \ uncaught throw is a fatal error and must be reported explicitly.
  server-lfd @ ['] api-run catch { c3 }
  c3 ?dup if
    c3 -28 <> if
      ." server fatal error (" c3 . ." ): " c3 error$ type cr
      stdout flush-file drop
      api-shutdown
      1 (bye)
    then
  then
  api-shutdown
  bye ;
server-main
