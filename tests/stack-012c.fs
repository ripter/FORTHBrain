\ Exercise handled exceptions in the same interpreter. fd=-1 is a closed
\ integer descriptor: response writes may fail without another exception.
require ../tools/server/api.fs
require ../tools/cli/cli.fs

: check-handlers ( -- ) ( F: -- )
  depth fdepth { ds fs }
  3 0 do
    -1 s\" {\"model\":\"unknown\"}" api-chat-json
    ." HTTP " depth ds - . fdepth fs - . cr
    s" missing-012c.gguf" ['] fb-load-swap cli-load-with
    ." CLI " depth ds - . fdepth fs - . cr
  loop
  depth ds <> fdepth fs <> or abort" handled exception changed stack depth" ;

check-handlers bye
