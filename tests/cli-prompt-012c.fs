\ Count the exact serialized prompt across a CLI turn, including early exits.
\ All instrumentation is local to this fixture; no allocator overrides in
\ production. The pointer is only an observation, not a second owner.
require ../src/chat-session.fs
Variable observed-prompt
Variable observed-ids
Variable observe-next
Variable fail-size
: chat-build-alloc ( -- a u ) ( F: -- )
  chat-build-alloc over observed-prompt ! true observe-next ! ;
: allocate ( n -- addr ior ) ( F: -- )
  dup fail-size @ = fail-size @ 0<> and if 0 fail-size ! drop 0 -7112 exit then
  allocate observe-next @ if over observed-ids ! false observe-next ! then ;
: free ( a -- ior ) ( F: -- )
  dup observed-prompt @ = if 0 observed-prompt ! then
  dup observed-ids @ = if 0 observed-ids ! then free ;
require ../tools/cli/cli.fs
require ../tools/server/api.fs
require test-paths.fs
: cli-recovery ( -- ) ( F: -- )
  cli-init 64 cli-load-context ! 2 cli-max-tokens !
  depth fdepth { ds fs }
  s" missing-012c.gguf" cli-load
  fb-test-smollm2$ cli-load
  ." cli load delta: " depth ds - . fdepth fs - . cr
  fb-loaded? 0= abort" CLI did not recover"
  1 cfg-strict ! api-apply-strict
  depth ds <> fdepth fs <> or abort" strict selection consumed caller stack"
  0 cfg-strict !
  s" Hi" cli-ask
  ." CLI samples/prompt still owned: " fb-last-token-count . observed-prompt @ 0<> . cr
  fb-last-token-count 2 <> abort" CLI generation did not recover"
  observed-prompt @ abort" serialized prompt retained"
  2 0 do
    cli-free-id-bufs
    2049 i - cells fail-size !
    chat-turns { turns }
    s" Hi" cli-ask
    chat-turns turns <> fail-size @ or abort" CLI allocation failure not handled"
    observed-prompt @ observed-ids @ or abort" CLI retained temporary storage"
    cli-id-cap @ cli-ids or cli-last-prompt or abort" partial CLI ID buffers"
  loop
  s" Hi" cli-ask fb-last-token-count 2 <> abort" CLI allocation retry failed"
  depth ds <> fdepth fs <> or abort" CLI recovery stack imbalance"
  cli-unload ;
cli-recovery bye
