\ Experiment 009I.3A — command registry, discovery and completion contracts.
require ../tools/cli/cli.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: must-find ( a n -- ) 2dup cli-reg-find 0>= s" missing command" check ;
: setline ( a n -- ) { a n } n cli-edit-span ! a cli-edit-addr ! 0 cli-edit-pos ! ;
: cand= ( i a n -- flag )
  { i a n } i cli-cand@ { ta tu da du flag } ta tu a n str= ;
: cand? ( a n -- flag )
  { a n } false cli-cand-count @ 0 do i a n cand= or loop ;
: group? ( group -- flag )
  { group } false cli-reg-count @ 0 do i cli-reg-group group = or loop ;

s" /help" must-find
s" /load" must-find
s" /load-experimental-27b" must-find
s" /unload" must-find
s" /info" must-find
s" /new" must-find
s" /system" must-find
s" /thinking" must-find
s" /say" must-find
s" /temperature" must-find
s" /top-k" must-find
s" /top-p" must-find
s" /seed" must-find
s" /max-tokens" must-find
s" /context" must-find
s" /ops" must-find
s" /portable" must-find
s" /native" must-find
s" /forth" must-find
s" /quit" must-find
s" /brains" must-find
s" /profile" must-find
s" /stats" must-find
s" /bye" must-find

cli-reg-count @ 23 >= s" registry count" check
1 group? 2 group? 3 group? 4 group? and and s" help groups" check

s" /bye" cli-reg-find cli-reg-hidden? s" /bye must be hidden" check
s" /profile" cli-reg-find cli-reg-available? 0= s" /profile availability" check
s" /load" cli-reg-find cli-reg-available? s" /load availability" check

s" /lo" cli-menu-build-commands
cli-cand-count @ 2 = s" /lo count" check
s" /load" cand? s" /load candidate" check
s" /load-experimental-27b" cand? s" /load-experimental-27b candidate" check
s" /help" cand? 0= s" /help filtered" check

s" /profile " setline cli-menu-build-args
cli-cand-count @ 2 = s" /profile argument count" check
s" precision" cand? s" precision candidate" check
s" reference" cand? s" reference candidate" check

s" /thinking " setline cli-menu-build-args
cli-cand-count @ 2 = s" /thinking argument count" check
s" on" cand? s" on candidate" check
s" off" cand? s" off candidate" check

s" /load build/models/Smol" setline cli-menu-build-args
cli-cand-count @ 1 = s" path completion count" check
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" cand? s" path completion" check

s" /load " setline cli-menu-build-args
s" smollm2" cand? s" named Brain candidate" check

." 009I3A_REGISTRY_OK" cr
bye
