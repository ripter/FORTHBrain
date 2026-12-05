\ FORTHBrain 009I.4R.1 — model-free remediation regression.
\ Covers R1 (streamed assistant growth), R6 (formatter cleanup), R9 (size
\ arithmetic) and R11 (empty Qwen3.8 serialization).

Variable fault-countdown 0 fault-countdown !
: allocate ( bytes -- addr ior )
  fault-countdown @ if
    -1 fault-countdown +!
    fault-countdown @ 0= if drop 0 -59 exit then
  then
  allocate ;

require ../tools/cli/cli.fs
s" qwen38-27b" chat-select-id drop

: check ( flag a u -- ) rot if 2drop else exception throw then ;
Create chunk 65536 allot
chunk 65536 65 fill
Variable saved-outfile

\ Emit through the real streaming accumulator while suppressing terminal
\ output for large fixtures.
: quiet-emit ( a n -- )
  outfile-id saved-outfile !
  s" /dev/null" w/o open-file throw >r
  r@ to outfile-id
  ['] cli-emit catch
  r> close-file throw
  saved-outfile @ to outfile-id
  ?dup if throw then ;

: emit-chunk ( n -- )
  chunk swap quiet-emit ;

: prefix-all? ( n ch -- flag )
  { n ch }
  n 0 ?do
    cli-asst i + c@ ch <> if false unloop exit then
  loop
  true ;

: tail-is? ( a u -- flag )
  { a u }
  cli-asst-len @ u < if false exit then
  cli-asst cli-asst-len @ u - + u a u compare 0= ;

: growth-tests ( -- )
  cli-assistant-reset
  100 emit-chunk
  cli-asst-len @ 100 = s" short response length" check
  100 65 prefix-all? s" short response bytes" check
  ." GROWTH_SHORT_BYTES=100/100" cr

  cli-assistant-reset
  4096 emit-chunk
  cli-asst-len @ 4096 = s" boundary response length" check
  cli-asst-cap @ 4096 = s" boundary response capacity" check
  4096 65 prefix-all? s" boundary response bytes" check
  s" Z" cli-emit
  cli-asst-len @ 4097 = s" first growth length" check
  cli-asst-cap @ 8192 = s" first growth capacity" check
  4096 65 prefix-all? s" first growth prefix preserved" check
  s" Z" tail-is? s" first growth appended byte" check
  ." GROWTH_FIRST_BOUNDARY_PREFIX_BYTES=4096/4096" cr

  cli-assistant-reset
  4096 emit-chunk 1024 emit-chunk
  cli-asst-len @ 5120 = s" exceeding response length" check
  5120 65 prefix-all? s" exceeding response bytes" check
  ." GROWTH_EXCEEDING_BYTES=5120/5120" cr

  cli-assistant-reset
  4096 emit-chunk 4096 emit-chunk 4096 emit-chunk 4096 emit-chunk 4096 emit-chunk
  cli-asst-len @ 20480 = s" multi-expansion response length" check
  cli-asst-cap @ 32768 = s" multi-expansion response capacity" check
  20480 65 prefix-all? s" multi-expansion response bytes" check
  ." GROWTH_MULTI_EXPANSION_BYTES=20480/20480 CAP=32768" cr

  cli-assistant-reset
  4094 emit-chunk
  s" 😀" cli-emit
  cli-asst-len @ 4098 = s" multibyte response length" check
  4094 65 prefix-all? s" multibyte prefix bytes" check
  cli-asst 4094 + 4 s" 😀" compare 0= s" multibyte boundary bytes" check
  ." GROWTH_UTF8_BOUNDARY_BYTES=4/4_AT_4094" cr

  \ Commit the complete text to conversation history and reuse it after a
  \ subsequent turn is inserted.
  cli-assistant-reset
  8192 emit-chunk
  s" TAIL" cli-emit
  cli-asst-len @ { alen }
  1 cli-asst alen chat-add
  0 chat-turn$ cli-asst alen compare 0= s" stored assistant text is byte-exact" check
  0 s" follow-up" chat-add
  0 chat-turn$ cli-asst alen compare 0= s" prior assistant text survives next turn" check
  chat-build-alloc { buf blen }
  buf 0<> blen alen > and s" serialization includes stored reply" check
  buf free throw
  chat-clear
  cli-assistant-reset
  ." GROWTH_SERIALIZATION_AND_REUSE=1" cr ;

: append-Z ( -- ) s" Z" cli-emit ;

: growth-allocation-failure ( -- )
  cli-assistant-reset
  4096 emit-chunk
  4096 65 prefix-all? s" pre-failure bytes" check
  1 fault-countdown !
  ['] append-Z catch { probe-ior }
  probe-ior -59 = s" injected growth allocation failure reached caller" check
  fault-countdown @ 0= s" injected growth allocation failed" check
  cli-asst-len @ 4096 = s" failed growth preserves length" check
  cli-asst-cap @ 4096 = s" failed growth preserves capacity" check
  4096 65 prefix-all? s" failed growth preserves bytes" check
  s" Z" cli-emit
  cli-asst-len @ 4097 = s" recovery growth length" check
  4096 65 prefix-all? s" recovery growth prefix" check
  s" Z" tail-is? s" recovery growth append" check
  cli-assistant-reset
  cli-asst 0= cli-asst-cap @ 0= and cli-asst-len @ 0= and
    s" reset releases failed-growth storage" check
  ." GROWTH_OOM_SAFE=1" cr ;

: build-alloc-ior ( -- ior )
  ['] chat-build-alloc catch ?dup if exit then
  { a n } a free drop 0 ;

: build-alloc-len ( -- n )
  ['] chat-build-alloc catch ?dup if throw then
  { a n } a free drop n ;

: formatter-oom ( -- )
  s" qwen38-27b" chat-select-id drop chat-init
  0 s" first message" chat-add
  1 s" second message" chat-add
  \ Build buffer, then fail the formatter metadata allocation.
  2 fault-countdown !
  build-alloc-ior { probe-ior }
  probe-ior -59 = s" injected metadata allocation failure reached caller" check
  chat-turns 2 = s" source history survived metadata failure" check
  qchat-turns 0= s" failed metadata allocation left no turns" check
  qchat-turn-cap @ 0= s" failed metadata allocation left no capacity" check
  chat-clear
  0 s" first message" chat-add
  1 s" second message" chat-add

  \ Build buffer, formatter metadata, first copy, then fail the second copy.
  4 fault-countdown !
  build-alloc-ior { copy-ior }
  copy-ior -59 = s" injected formatter copy failure reached caller" check
  chat-turns 2 = s" source history survived formatter copy failure" check
  qchat-turns 0= s" failed formatter view released turns" check
  qchat-turn-cap @ 0= s" failed formatter view released metadata" check
  chat-clear
  qchat-turns 0= s" generic clear does not revive formatter view" check
  0 s" retry after failure" chat-add
  build-alloc-len 0> s" serializer recovered after failure" check
  qchat-turns 0= s" successful retry cleaned formatter view" check
  qchat-turn-cap @ 0= s" successful retry cleaned formatter metadata" check
  chat-clear
  ." FORMATTER_OOM_TRANSIENT_RELEASED=1" cr ;

: metadata-overflow ( -- )
  chat-turn-capacity { c0 }
  qchat-turn-cap @ { q0 }
  1 61 lshift 1+ ['] chat-turn-grow catch 0<> s" generic grow overflow rejected" check
  chat-turn-capacity c0 = s" generic capacity unchanged after overflow" check
  1 61 lshift 1+ ['] qchat-turn-grow catch 0<> s" qwen grow overflow rejected" check
  qchat-turn-cap @ q0 = s" qwen capacity unchanged after overflow" check
  chat-clear qchat-clear
  ." SIZE_OVERFLOW_REJECTED=1" cr ;

: empty-serialization ( -- )
  s" qwen38-27b" chat-select-id drop chat-init
  build-alloc-len 0> s" empty generic conversation serializes" check
  qchat-init
  chunk 65536 qchat-build 0> s" empty formatter view serializes" check
  qchat-clear
  chat-clear
  ." EMPTY_SERIALIZER_OK=1" cr ;

growth-tests
growth-allocation-failure
formatter-oom
metadata-overflow
empty-serialization
." 009I4R1_MODEL_FREE_OK" cr
bye
