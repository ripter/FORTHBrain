\ FORTHBrain public engine interface (Experiment 009B).
\
\ This is the application-independent entry point. It contains no terminal,
\ keyboard, chat, HTTP, or CLI state. Applications may load this file alone.
\
\ Lifecycle and ownership:
\   fb-open ( path-a path-u max-seq -- )   opens GGUF Brain + generation state
\   fb-close ( -- )                        releases generation state and Brain
\   fb-loaded? ( -- flag )
\   fb-reset ( -- )                        clears KV/cache state
\
\ Execution configuration:
\   fb-use-portable ( -- )
\   fb-use-native ( -- )                   requires a compatible native backend
\   fb-use-auto ( -- )
\
\ Tokenization/decoding:
\   fb-tokenize ( text-a text-u ids max-ids -- n-ids )
\   fb-decode   ( ids n dst max-len -- n-bytes )
\   fb-token-piece ( tok-id -- c-addr u )
\
\ Generation:
\   fb-generate-tokens ( ids n max-new -- n-gen )
\   fb-continue ( max-new -- n-gen )
\   fb-generate-text ( text-a text-u max-new -- n-gen )
\   fb-set-emit ( xt -- )                  xt: ( addr len -- )
\   fb-set-token-hook ( xt -- )            xt: ( tok-id step -- stop? )
\   fb-set-stream ( flag -- )
\   fb-last-token-count ( -- n )
\   fb-last-token-id ( i -- tok-id )
\   fb-stop-reason ( -- n )
\
\ Sampling:
\   fb-sampler-greedy ( -- )
\   fb-sampler-prob ( top-k -- ) ( F: temp top-p -- )
\   fb-seed ( u64 -- )
\
\ Context/cache:
\   fb-context-used ( -- n )
\   fb-context-capacity ( -- n )
\   fb-cache-valid? ( -- flag )
\   fb-rebuild ( -- )
\
\ Chat metadata (consumed by src/chat-session.fs; not a chat implementation):
\   fb-chat-template ( -- a u )            exact tokenizer.chat_template bytes
\
\ Identity:
\   fb-info ( -- )
\   fb-model-vocab ( -- n )
\   fb-model-context ( -- n )
\   fb-model-layers ( -- n )
\   fb-model-width ( -- n )
\
\ Activation instrumentation is provided by src/act-probe.fs, which this public
\ interface loads as an optional capability. It is not a terminal/application.
\
\ Single-controller limitation: one Brain, one generation state, one thread of
\ control. Reentrant generation is rejected by the underlying implementation.

require src/architectures.fs
require src/act-contract.fs
require src/generate-cached.fs
require src/backends.fs

Variable fb-config 0 fb-config !   \ 0=auto 1=portable 2=native
Variable fb-ready 0 fb-ready !

: fb-loaded? ( -- flag ) fb-ready @ 0<> ;
: fb-context-used ( -- n ) fb-loaded? if arch-context-used else 0 then ;
: fb-context-capacity ( -- n ) fb-loaded? if arch-context-capacity else 0 then ;
: fb-cache-valid? ( -- flag ) fb-loaded? if arch-cache-valid? else false then ;
: fb-execution-kind ( -- n ) fb-loaded? if arch-execution-kind else 0 then ;
: fb-context-history ( -- addr len ) fb-loaded? if arch-context-history else 0 0 then ;
: fb-model-vocab ( -- n ) fb-loaded? if arch-model-vocab else 0 then ;
: fb-model-context ( -- n ) fb-loaded? if arch-model-context else 0 then ;
: fb-model-layers ( -- n ) fb-loaded? if arch-model-layers else 0 then ;
: fb-model-width ( -- n ) fb-loaded? if arch-model-width else 0 then ;
: fb-last-token-count ( -- n ) fb-loaded? if cgen-n-gen @ else 0 then ;
: fb-last-token-id ( i -- tok-id )
  dup 0< over cgen-n-gen @ >= or if
    drop s" fb: last-token index out of range" exception throw
  then
  cgen-out-ids swap cells + @ ;
: fb-stop-reason ( -- n ) cgen-stop-reason @ ;

: fb-run-word? ( a u -- flag )
  find-name ?dup if name>interpret execute true else false then ;
: fb-use-portable ( -- )
  1 fb-config !
  fb-loaded? if s" forthbrain-use-portable" fb-run-word? drop then ;
: fb-use-native ( -- )
  2 fb-config !
  fb-loaded? if
    backend-ensure-default
    s" forthbrain-use-native" fb-run-word? 0= if
      s" native backend unavailable; use fb-use-portable" exception throw
    then
  then ;
: fb-use-auto ( -- )
  0 fb-config !
  fb-loaded? if
    s" forthbrain-use-native" fb-run-word? 0= if
      s" forthbrain-use-portable" fb-run-word? drop
    then
  then ;

: fb-apply-config ( -- )
  fb-config @ case
    1 of s" forthbrain-use-portable" fb-run-word? drop endof
    2 of fb-use-native endof
    s" forthbrain-use-native" fb-run-word? 0= if
      s" forthbrain-use-portable" fb-run-word? drop
    then
  endcase ;

: fb-close ( -- )
  fb-ready @ 0= if exit then
  cgen-free
  brain-open? if brain-close then
  0 fb-ready ! ;

: fb-open ( path-a path-u max-seq -- )
  { pa pu maxseq }
  fb-loaded? if fb-close then
  pa pu brain-open
  ['] arch-select catch ?dup if
    brain-open? if brain-close then
    throw
  then
  maxseq ['] cgen-alloc catch ?dup if
    arch-free
    brain-open? if brain-close then
    throw
  then
  1 fb-ready !
  fb-apply-config ;

: fb-reset ( -- ) fb-loaded? if cgen-reset then ;
: fb-rebuild ( -- ) fb-loaded? if 0 arch-rebuild then ;

: fb-chat-template ( -- a u )
  fb-loaded? 0= if 0 0 exit then
  s" tokenizer.chat_template" brain-kv-find dup 0< if
    drop 0 0
  else
    brain-kv-str
  then ;

: fb-tokenize ( text-a text-u ids max-ids -- n )
  fb-loaded? 0= if s" engine: load a Brain first" exception throw then
  true false tok-encode ;

: fb-decode ( ids n dst max-len -- n-bytes )
  fb-loaded? 0= if 2drop 2drop 0 exit then
  false tok-decode ;

: fb-token-piece ( tok-id -- c-addr u )
  fb-loaded? 0= if s" engine: load a Brain first" exception throw then
  tok-piece ;

: fb-generate-tokens ( ids n max-new -- n-gen )
  fb-loaded? 0= if 2drop drop s" engine: load a Brain first" exception throw then
  cgen-from-tokens ;

: fb-continue ( max-new -- n-gen )
  fb-loaded? 0= if drop s" engine: load a Brain first" exception throw then
  cgen-continue ;

: fb-generate-text ( text-a text-u max-new -- n-gen )
  fb-loaded? 0= if 2drop drop s" engine: load a Brain first" exception throw then
  { ta tu maxn }
  fb-model-context cells allocate throw { pbuf }
  ta tu pbuf fb-model-context false false tok-encode { np }
  pbuf np maxn ['] fb-generate-tokens catch ?dup if pbuf free throw throw then
  pbuf free throw ;

: fb-set-emit ( xt -- ) is tok-emit-fn ;
: fb-set-token-hook ( xt -- ) is on-gen-token ;
: fb-set-stream ( flag -- ) cgen-stream-on ! ;
: fb-sampler-greedy ( -- ) sampler-use-greedy ;
: fb-sampler-prob ( top-k -- ) ( F: temp top-p -- ) sampler-use-prob ;
: fb-seed ( u64 -- ) sampler-seed ;

: fb-ops-summary ( -- ) fb-loaded? if arch-ops-summary then ;
: fb-info ( -- )
  ." fb_loaded=" fb-loaded? if 1 else 0 then .
  fb-loaded? if
    ."  layers=" fb-model-layers .
    ."  width=" fb-model-width .
    ."  vocab=" fb-model-vocab .
    ."  context=" fb-model-context .
    ."  cache=" fb-context-used . ." /" fb-context-capacity .
    ."  config=" fb-config @ .
    arch-ops-summary
  then cr ;
