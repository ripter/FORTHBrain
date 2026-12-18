\ Measure exactly the haystack lengths submitted to SEARCH by gq-emit.
Variable meter
Variable search-bytes
: search { a u needle n -- addr left found } ( F: -- )
  meter @ if u search-bytes +! then a u needle n search ;
require ../tools/server/api.fs
require load-catch.fs
Create stop-data 65 allot
: stop-work ( -- ) ( F: -- )
  depth fdepth { ds fs }
  s" ZZZZ" gq-stop-n ! gq-stop-a !
  1 gq-nstops ! 4 gq-max-stop-len !
  0 search-bytes ! true meter !
  128 0 do s" a" gq-emit loop false meter !
  ." bytes submitted: " search-bytes @ . cr
  stop-data 65 ['] cfg-set-stop catch-load2 { code }
  ." overlong startup rejected: " code 0<> . cr
  search-bytes @ 506 <> abort" expected 1+2+3+125*4 bytes"
  code 0= abort" accepted overlong stop"
  stop-data 0 ['] cfg-set-stop catch-load2 0= abort" accepted empty stop"
  stop-data 64 cfg-set-stop
  cfg-stop-count @ 1 <> abort" expected one default"
  depth ds <> fdepth fs <> or abort" stop processing stack imbalance" ;
: check-alias ( -- ) ( F: -- )
  cfg-init s" qwen35-27b" dup cfg-model-len ! cfg-model swap move
  api-fill-alias
  cfg-alias cfg-alias-len @ s" qwen38-27b" str= 0= abort" wrong discovery ID"
  -1 s\" {\"model\":\"qwen35-27b\"}" api-chat-json
  api-err-status @ 404 <> abort" accepted legacy spelling"
  -1 s\" {\"model\":\"QWEN38-27B\"}" api-chat-json
  api-err-status @ 404 <> abort" case-insensitive model ID"
  -1 s\" {\"model\":\"\"}" api-chat-json
  api-err-status @ 404 <> abort" accepted empty ID"
  -1 s\" {\"model\":\"qwen38-27b\"}" api-chat-json
  api-err-status @ 400 <> abort" canonical ID did not reach messages check" ;
stop-work check-alias bye
