\ Experiment 009I.4D.1 — dynamic conversation storage and serialization contracts.
\ No neural model is loaded: this exercises the reusable chat-session layer only.

require ../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;

Create dh-big 5000 allot
Create dh-snap 220000 allot
Create dh-full 220000 allot
Variable dh-snap-len 0 dh-snap-len !
Variable dh-full-len 0 dh-full-len !
Variable dh-before-turns 0 dh-before-turns !
Variable dh-before-len 0 dh-before-len !

: dh-fill ( -- ) 5000 0 do [char] z dh-big i + c! loop ;
: dh-add-long ( role -- ) { role } role dh-big 5000 chat-add ;
: dh-add-exchange ( -- ) 0 dh-add-long 1 dh-add-long ;
: dh-build-full ( -- n )
  dh-full 220000 chat-build ;

: run-dynamic-history ( -- )
  dh-fill
  s" smollm2" chat-select-id drop
  chat-init

  \ Four exchanges use eight slots. The ninth turn must grow metadata without
  \ changing any already-serialized prefix.
  dh-add-exchange dh-add-exchange dh-add-exchange dh-add-exchange
  0 dh-add-long
  chat-turns 9 = s" ninth turn recorded" check
  chat-turn-capacity 9 >= s" metadata grew for ninth turn" check
  dh-snap 220000 chat-build dh-snap-len !
  dh-snap-len @ 0> s" snapshot nonempty" check

  1 dh-add-long
  dh-add-exchange dh-add-exchange dh-add-exchange dh-add-exchange
  dh-add-exchange dh-add-exchange dh-add-exchange
  chat-turns 24 = s" 24 turns recorded (12 exchanges)" check
  chat-turn-capacity chat-turns >= s" capacity covers all turns" check
  chat-history-bytes 120000 >= s" all long turn bytes retained" check
  dh-build-full dh-full-len !
  dh-full-len @ dh-snap-len @ > s" expanded build is longer" check
  dh-snap dh-full dh-snap-len @ bytes-eq? s" serialized prefix unchanged" check
  0 chat-turn$ nip 5000 = s" first message length preserved" check
  23 chat-turn$ nip 5000 = s" last assistant length preserved" check
  ." DYNAMIC_HISTORY_TURNS=" chat-turns . ." CAPACITY=" chat-turn-capacity .
  ." HISTORY_BYTES=" chat-history-bytes . ." BUILD_BYTES=" dh-full-len @ . cr

  \ A failed per-message allocation must leave the existing conversation intact.
  chat-turns dh-before-turns !
  dh-build-full dh-before-len !
  0 dh-big 1 50 lshift ['] chat-add catch 0<> s" huge allocation rejected" check
  chat-turns dh-before-turns @ = s" failed add leaves turn count" check
  chat-history-bytes 120000 >= s" failed add leaves history bytes" check
  dh-build-full dh-before-len @ = s" failed add leaves serialization length" check
  dh-snap dh-full dh-snap-len @ bytes-eq? s" failed add leaves prefix bytes" check
  ." ALLOC_FAILURE_SAFE=1" cr

  \ /new, /unload, and exit all use chat-clear: every allocation is released.
  chat-clear
  chat-turns 0= s" clear turns" check
  chat-turn-capacity 0= s" clear releases metadata" check
  chat-history-bytes chat-system$ nip = s" clear releases turn text accounting" check
  0 s" after clear" chat-add
  chat-turns 1 = s" add after clear" check
  dh-build-full 0> s" build after clear" check
  ." CLEAR_RELEASES=1" cr

  \ The Qwen3.8 adapter now formats directly from the same dynamic session; its
  \ transient qchat view must also exceed the previous 16-turn limit.
  chat-clear
  s" qwen38-27b" chat-select-id drop
  chat-init
  12 0 do dh-add-exchange loop
  chat-turns 24 = s" qwen38 dynamic turns" check
  dh-build-full dh-full-len !
  dh-full-len @ 120000 > s" qwen38 complete build" check
  s" qchat-turn-cap @" evaluate 0= s" qwen38 transient view released" check
  ." QWEN38_TRANSIENT_RELEASED=1" cr

  chat-init
  chat-turns 0= s" chat-init releases turns" check
  chat-turn-capacity 0= s" chat-init releases metadata" check ;

run-dynamic-history
." 009I4D1_DYNAMIC_HISTORY_OK" cr
bye
