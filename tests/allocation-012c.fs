\ Test-only instrumentation compiled into this interpreter. Count only a
\ bounded acquisition window; track the exact addresses returned therein.
Variable fail-index
Variable remaining
Variable acquired
Variable released
Create observed 3 cells allot
: arm { count fail-at -- } ( F: -- )
  count remaining ! fail-at fail-index !
  0 acquired ! 0 released ! observed 3 cells erase ;
: allocate ( bytes -- addr ior ) ( F: -- )
  remaining @ if
    -1 remaining +!
    acquired @ 1+ fail-index @ = if 0 remaining ! drop 0 -7112 exit then
    allocate dup 0= if over observed acquired @ cells + ! 1 acquired +! then
  else allocate then ;
: free { addr -- ior } ( F: -- )
  acquired @ 0 ?do observed i cells + @ addr = if
    0 observed i cells + ! 1 released +! leave then loop
  addr free ;
require ../forthbrain.fs
require ../src/chat-session.fs
Variable prompt-fail
: chat-build-alloc ( -- addr len ) ( F: -- )
  prompt-fail @ if 2 prompt-fail @ arm then chat-build-alloc ;
require ../tools/server/api.fs
require test-paths.fs

: allocate-scratch ( -- ) 16 sampler-ensure-cap ;
: scratch-case { boundary -- } ( F: -- )
  depth fdepth { ds fs }
  3 boundary arm ['] allocate-scratch catch { errc }
  ." scratch boundary/code/acquired/released/cap " boundary . errc .
  acquired @ . released @ . samp-cap @ . cr
  errc -7112 <> acquired @ released @ <> or samp-cap @ or
  samp-ids or samp-vals or samp-probs or abort" incomplete sampler storage"
  allocate-scratch sampler-free
  depth ds <> fdepth fs <> or abort" scratch stack imbalance" ;
: request ( -- ) ( F: -- )
  -1 s\" {\"model\":\"smollm2\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":3}" api-chat-json ;
: prompt-case { boundary -- } ( F: -- )
  depth fdepth { ds fs }
  boundary prompt-fail ! request
  ." prompt boundary/acquired/released " boundary . acquired @ . released @ . cr
  acquired @ boundary 1- <> acquired @ released @ <> or abort" retained prompt"
  0 prompt-fail ! request
  fb-last-token-count 1 < abort" generation failed after allocation retry"
  depth ds <> fdepth fs <> or abort" request stack imbalance" ;
: allocations ( -- ) ( F: -- )
  s" FB_SCRATCH_ONLY" getenv nip if 4 1 do i scratch-case loop exit then
  cfg-init s" smollm2" dup cfg-alias-len ! cfg-alias swap move
  fb-test-smollm2$ 128 fb-load api-apply-chat-template
  3 1 do i prompt-case loop
  sampler-free 4 1 do i scratch-case loop fb-close ;
allocations bye
