\ FORTHBrain public engine interface (Experiment 009B).
\
\ This is the application-independent entry point. It contains no terminal,
\ keyboard, chat, HTTP, or CLI state. Applications may load this file alone.
\
\ Lifecycle and ownership:
\   fb-open ( path-a path-u max-seq -- )   opens GGUF Brain + generation state
\   fb-open-experimental-27b ( path-a path-u max-seq -- ) deprecated legacy alias
\   fb-load-check ( path-a path-u -- )     010A pre-flight; preserves loaded model
\   fb-load ( path-a path-u max-seq -- )   010A unified load (check + swap)
\   fb-load-swap ( path-a path-u max-seq -- ) swap half; requires a passed check
\   fb-experimental-27b? ( -- flag )       true when the loaded config is qwen35-27b
\   fb-close ( -- )                        releases generation state and Brain
\   fb-loaded? ( -- flag )
\   fb-reset ( -- )                        clears KV/cache state
\
\ 010A model information and support classification (engine-level; the future
\ API server exposes the same words without re-inspecting the model):
\   fb-support-class ( -- n )  fb-support-class$ ( -- a u )
\       1 supported / 2 experimental / 3 unsupported / 0 none
\   fb-model-config$ ( -- a u )      validated configuration id (e.g. qwen35-27b)
\   fb-model-name$ / fb-model-architecture$ ( -- a u )
\   fb-model-params ( -- n )         0 when the GGUF omits general.parameter_count
\   fb-model-quant$ ( -- a u )       tensor-type histogram (name=count ...)
\   fb-model-bytes ( -- n )          engine working-set estimate (state+scratch+batch)
\   fb-model-limitations$ ( -- a u ) documented limitations of the configuration
\   fb-model-info-reset ( -- )       publish the documented unloaded state
\   fb-load-check-count ( -- n )     completed scratch inspections this process
\
\ Unloaded-state semantics (010A.1): after fb-close or a failed swap the
\ information words above report: fb-loaded? 0, brain-open? 0, class 0 /
\ "none", every $-word an empty string, params 0, bytes 0. They never
\ describe a previously unloaded model and none of them terminates the
\ application. Queries are consistent across loaded, unloaded and
\ failed-loading states.
\
\ Execution configuration:
\   fb-use-portable ( -- )
\   fb-use-native ( -- )                   requires a compatible native backend
\   fb-use-metal ( -- )                    R003.E experimental Qwen 0.8B/27B hybrid
\   fb-use-auto ( -- )
\   fb-use-precision ( -- )                Qwen; restores configured backend
\   fb-use-reference ( -- )                Qwen; requires portable execution
\   fb-profile$ ( -- a u )
\   fb-set-workers ( n -- )                parallel worker count for native mode
\   fb-configured-workers ( -- n )
\   fb-worker-count ( -- n )
\   fb-set-batch-size ( n -- )             prefill batch size in [1, 32] (1 = sequential)
\   fb-batch-size ( -- n )
\   fb-last-effective-batch ( -- n )
\   fb-last-batch-fallback ( -- n )
\   fb-last-batch-fallback$ ( -- a u )
\   fb-batch-scratch-bytes ( -- n )
\
\ Tokenization/decoding:
\   fb-tokenize ( text-a text-u ids max-ids -- n-ids )
\   fb-decode   ( ids n dst max-len -- n-bytes )
\   fb-token-piece ( tok-id -- c-addr u )
\
\ Generation:
\   fb-generate-tokens             ( ids n max-new -- n-gen )  forced full replay
\   fb-generate-tokens-incremental ( ids n max-new -- n-gen )  exact-prefix reuse
\   fb-continue                    ( max-new -- n-gen )
\   fb-generate-text               ( text-a text-u max-new -- n-gen )
\   fb-set-state-reuse             ( flag -- )
\   fb-state-reuse?                ( -- flag )
\   fb-set-emit ( xt -- )                  xt: ( addr len -- )
\   fb-set-token-hook ( xt -- )            xt: ( tok-id step -- stop? )
\   fb-set-stream ( flag -- )
\   fb-last-token-count ( -- n )
\   fb-last-token-id ( i -- tok-id )
\   fb-stop-reason ( -- n )
\   fb-last-prompt-tokens ( -- n )
\   fb-last-reused-tokens ( -- n )
\   fb-last-new-prompt-tokens ( -- n )
\   fb-last-full-replay? ( -- flag )
\   fb-last-replay-reason ( -- n )
\   fb-last-replay-reason$ ( -- a u )
\   fb-last-encode-us / fb-last-prefill-us / fb-last-decode-us
\   fb-last-ttft-us / fb-last-total-us ( -- us )
\   fb-last-step-us ( i -- us )
\   fb-set-progress ( xt -- )              xt: ( phase done total -- )
\   fb-progress-off ( -- )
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
require src/model-load.fs
require src/act-contract.fs
require src/generate-cached.fs
require src/backends.fs
require src/progress.fs

Variable fb-config 0 fb-config !   \ 0=auto 1=portable 2=native 3=Metal (R003.B/C)
: fb-backend-release-none ( -- ) ;
Defer fb-backend-release ( -- ) \ model-specific GPU/resource cleanup hook
' fb-backend-release-none is fb-backend-release
: fb-init-config-env ( -- )
  s" FORTHBRAIN_PORTABLE_CORE" getenv dup 0> if
    s" 1" str= if 1 fb-config ! exit then
  else
    2drop
  then
  s" FORTHBRAIN_CONFIG" getenv dup 0= if 2drop exit then
  2dup s" portable" str= if 2drop 1 fb-config ! exit then
  2dup s" native"   str= if 2drop 2 fb-config ! exit then
  2dup s" metal"    str= if 2drop 3 fb-config ! exit then
  2drop ;
fb-init-config-env
Variable fb-workers 1 fb-workers !
Variable fb-ready 0 fb-ready !
Variable fb-experimental-27b 0 fb-experimental-27b !
Variable fb-reference-profile 0 fb-reference-profile !

\ 010A: the engine-level loader records the legacy 27B identity flag from the
\ loaded configuration (true for qwen35-27b through any load path).
: fb-27b-flag! ( flag -- ) fb-experimental-27b ! ;
' fb-27b-flag! is ml-27b-flag!

: fb-valid-workers? ( n -- flag ) dup 1 >= swap 32 <= and ;
: fb-init-workers-env ( -- )
  s" FORTHBRAIN_WORKERS" getenv dup 0= if 2drop exit then
  0 0 2swap >number nip 0= if
    d>s dup fb-valid-workers? if fb-workers ! else drop then
  else
    2drop
  then ;
fb-init-workers-env
: fb-init-reuse-env ( -- )
  s" FORTHBRAIN_STATE_REUSE" getenv dup 0= if 2drop exit then
  2dup s" 0" str= over 0= or if 2drop 0 cgen-reuse-on ! exit then
  2dup s" off" str= if 2drop 0 cgen-reuse-on ! exit then
  2dup s" 1" str= if 2drop 1 cgen-reuse-on ! exit then
  2dup s" on" str= if 2drop 1 cgen-reuse-on ! exit then
  2drop ;
fb-init-reuse-env
: fb-valid-batch-size? ( n -- flag ) dup 1 >= swap ARCH-MAX-PREFILL-BATCH <= and ;
: fb-init-batch-env ( -- )
  s" FORTHBRAIN_BATCH_SIZE" getenv { a n }
  n 0= if exit then
  a n s" seq" str= a n s" sequential" str= or if
    1 arch-prefill-batch-cfg ! exit
  then
  0 0 a n >number nip 0= if
    d>s dup fb-valid-batch-size? if arch-prefill-batch-cfg ! else drop then
  else
    2drop
  then ;
fb-init-batch-env

: fb-loaded? ( -- flag ) fb-ready @ 0<> ;
: fb-experimental-27b? ( -- flag ) fb-experimental-27b @ 0<> ;
: fb-context-used ( -- n ) fb-loaded? if arch-context-used else 0 then ;
: fb-context-capacity ( -- n ) fb-loaded? if arch-context-capacity else 0 then ;
: fb-max-context ( -- n ) fb-loaded? if arch-max-context else 0 then ;
: fb-cache-valid? ( -- flag ) fb-loaded? if arch-cache-valid? else false then ;
: fb-execution-kind ( -- n ) fb-loaded? if arch-execution-kind else 0 then ;
: fb-configured-workers ( -- n ) fb-workers @ ;
: fb-worker-count ( -- n )
  s" pool-active" find-name ?dup if
    name>interpret execute @ if
      s" pool-nw" find-name name>interpret execute @ exit
    then
  then 1 ;
: fb-profile$ ( -- a u )
  fb-loaded? 0= if s" none" exit then
  action-of arch-use-reference ['] arch-no-profiles = if s" default" exit then
  fb-reference-profile @ if s" reference" else s" precision" then ;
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
: fb-last-prompt-tokens ( -- n ) fb-loaded? if cgen-prompt-len @ else 0 then ;
: fb-last-reused-tokens ( -- n ) fb-loaded? if cgen-reused-tokens @ else 0 then ;
: fb-last-new-prompt-tokens ( -- n ) fb-loaded? if cgen-new-prompt-tokens @ else 0 then ;
: fb-last-full-replay? ( -- flag ) fb-loaded? if cgen-full-replay @ 0<> else true then ;
: fb-last-replay-reason ( -- n ) fb-loaded? if cgen-replay-reason @ else CGEN-REPLAY-EMPTY then ;
: fb-last-replay-reason$ ( -- a u ) fb-last-replay-reason cgen-replay-reason$ ;
: fb-batch-size ( -- n ) arch-prefill-batch-cfg @ ;
: fb-last-effective-batch ( -- n ) fb-loaded? if arch-last-eff-batch @ else 1 then ;
: fb-last-batch-fallback ( -- n ) fb-loaded? if arch-last-batch-fb @ else ARCH-BATCH-FB-SEQUENTIAL then ;
: fb-last-batch-fallback$ ( -- a u ) fb-last-batch-fallback arch-batch-fallback$ ;
: fb-batch-scratch-bytes ( -- n ) fb-loaded? if arch-batch-scratch-bytes else 0 then ;
: fb-last-encode-us ( -- n ) fb-loaded? if cgen-encode-us @ else 0 then ;
: fb-last-prefill-us ( -- n ) fb-loaded? if cgen-prefill-us @ else 0 then ;
: fb-last-decode-us ( -- n ) fb-loaded? if cgen-decode-us @ else 0 then ;
: fb-last-ttft-us ( -- n ) fb-loaded? if cgen-ttft-us @ else 0 then ;
: fb-last-total-us ( -- n ) fb-loaded? if cgen-total-us @ else 0 then ;
: fb-last-step-us ( i -- us )
  dup 0< over cgen-n-gen @ >= or if
    drop s" fb: last-step index out of range" exception throw
  then
  cgen-step-us swap cells + @ ;
: fb-set-progress ( xt -- ) progress! ;
: fb-progress-off ( -- ) progress-off ;

: fb-run-word? ( a u -- flag )
  find-name ?dup if name>interpret execute true else false then ;
: ?fb-configurable ( -- )
  cgen-busy @ if s" engine: cannot change execution during generation" exception throw then ;
: (fb-apply-native-workers) ( -- flag )
  fb-workers @ 1 > if
    s" forthbrain-parallel-on" find-name ?dup if
      fb-workers @ swap name>interpret execute true exit
    then
  then
  s" forthbrain-use-native" fb-run-word? ;

: fb-apply-backend ( config -- )
  dup 3 <> if
    s" mt-group-abort" fb-run-word? drop
    s" mt-uninstall-group-hooks" fb-run-word? drop
    s" mt-restore-bf16-binding" fb-run-word? drop
    op-backend-hooks-reset
    s" metal-backend-active" find-name ?dup if 0 swap name>interpret execute ! then
    s" contract-clear-metal-profile" fb-run-word? drop
  then
  case
    1 of s" forthbrain-use-portable" fb-run-word? drop endof
    2 of
      backend-ensure-default
      (fb-apply-native-workers) 0= if
        bk-last-missing-lib$ dup 0> if
          ." native backend unavailable (missing " type
          ."  under FORTHBRAIN_LIBDIR; run: sh bench/build-engine.sh)" cr
        else
          2drop
        then
        s" native backend unavailable; use fb-use-portable" exception throw
      then
    endof
    3 of
      s" gemv.q4_0.q8_0" backend-has-op? 0= if
        s" apple-arm64" backend-load 0= if
          s" metal: Apple ARM64 CPU support libraries unavailable; run: make metal-build" exception throw
        then
      then
      \ R003.G.2D generated pair replaces the archived metal-backend-bf16opt.fs and metal-full-attention-bf16opt.fs modules
      s" experiments/r003g2d-metal-recurrent-gating-optimization/forth/metal-backend-recgating.fs" arch-source-abs included
      s" experiments/r003g2d-metal-recurrent-gating-optimization/forth/metal-full-attention-recgating.fs" arch-source-abs included
      s" forthbrain-use-metal" fb-run-word? 0= if
        s" metal: backend selection word missing" exception throw
      then
    endof
    (fb-apply-native-workers) 0= if
      s" apple-arm64" backend-load drop
      (fb-apply-native-workers) 0= if
        s" forthbrain-use-portable" fb-run-word? drop
      then
    then
  endcase ;
: fb-select-backend ( config -- )
  { config }
  ?fb-configurable
  fb-reference-profile @ if
    config 1 <> if
      s" reference profile uses portable execution; select precision first" exception throw
    then
  else
    fb-loaded? if config fb-apply-backend then
  then
  config fb-config ! ;
: fb-use-portable ( -- ) 1 fb-select-backend ;
: fb-use-native ( -- ) 2 fb-select-backend ;
: fb-use-metal ( -- ) 3 fb-select-backend ;
: fb-use-auto ( -- ) 0 fb-select-backend ;
: fb-set-workers ( nw -- )
  { nw }
  ?fb-configurable
  nw fb-valid-workers? 0= if
    s" workers must be in [1, 32]" exception throw
  then
  fb-reference-profile @ if
    nw 1 <> if
      s" reference profile uses portable execution; select precision first" exception throw
    then
  then
  nw fb-workers !
  fb-loaded? fb-reference-profile @ 0= and fb-config @ 1 <> and if
    fb-config @ fb-apply-backend
  then ;
: fb-set-batch-size ( nb -- )
  { nb }
  ?fb-configurable
  nb fb-valid-batch-size? 0= if
    s" batch size must be in [1, 32]" exception throw
  then
  nb arch-prefill-batch-cfg ! ;

: fb-reset ( -- ) fb-loaded? if cgen-reset then ;
\ Mark reusable neural state invalid without discarding conversation metadata.
\ The next incremental request performs an explicit full replay.
: fb-invalidate ( -- ) fb-loaded? if cgen-invalidate then ;
: fb-rebuild ( -- )
  fb-loaded? if
    cgen-clear-logits-valid
    0 ['] arch-rebuild catch ?dup if >r cgen-clear-logits-valid r> throw then
    \ A successful rebuild re-establishes the committed sequence under the
    \ currently active hook policy; continuation may now be valid again.
    cgen-snapshot-hooks
  then ;

: ?fb-profile-change ( -- )
  fb-loaded? 0= if s" engine: load a Qwen Brain first" exception throw then
  ?fb-configurable ;
: fb-use-reference ( -- )
  ?fb-profile-change
  arch-use-reference
  true fb-reference-profile !
  fb-reset ;
: fb-use-precision ( -- )
  ?fb-profile-change
  arch-use-precision
  fb-config @ fb-apply-backend
  false fb-reference-profile !
  fb-reset ;

: fb-close ( -- )
  fb-ready @ 0= if exit then
  cgen-free
  s" pool-destroy" fb-run-word? drop
  fb-backend-release
  fb-reference-profile @ if
    arch-use-precision
    false fb-reference-profile !
  then
  brain-open? if brain-close then
  false fb-experimental-27b !
  0 fb-ready !
  \ 010A.1: the whole model-information surface returns to its documented
  \ unloaded state (class none, empty identity strings, zero counters);
  \ the identity strings must never describe a Brain that is no longer
  \ loaded. See src/model-load.fs for the unloaded-state semantics.
  fb-model-info-reset ;

\ F: -- throughout. The caller owns the live mapping. Once cgen-alloc
\ starts, its partial resources belong to cgen-free, even before ready.
: fb-init-generation ( maxseq -- )
  cgen-alloc
  PROGRESS-LOAD 3 4 progress
  ml-record-loaded
  1 fb-ready !
  PROGRESS-LOAD 4 4 progress ;
: fb-init-mapped { maxseq experimental -- } ( F: -- )
  PROGRESS-LOAD 1 4 progress
  experimental if arch-select-experimental-27b else arch-select then
  PROGRESS-LOAD 2 4 progress
  fb-config @ fb-apply-backend
  maxseq ['] fb-init-generation catch ?dup if
    { errc } drop ['] cgen-free catch drop errc throw
  then ;
: (fb-open) { pa pu maxseq experimental -- } ( F: -- )
  fb-loaded? if fb-close then
  PROGRESS-LOAD 0 4 progress
  pa pu brain-open
  maxseq experimental ['] fb-init-mapped catch ?dup if
    { errc } 2drop
    0 fb-ready ! false fb-experimental-27b ! fb-model-info-reset
    s" pool-destroy" ['] fb-run-word? catch if 2drop else drop then
    ['] fb-backend-release catch drop
    ['] brain-close catch drop
    errc throw
  then ;
: fb-open ( path-a path-u max-seq -- ) false (fb-open) ;
: fb-open-experimental-27b ( path-a path-u max-seq -- ) true (fb-open) ;

\ 010A — unified model loading. fb-load-check validates the candidate file
\ (path, GGUF structure, architecture package, tokenizer, configuration,
\ classification and — 010A.1 — the complete required tensor layout) with an
\ already-loaded model fully preserved; only after it passes is the previous
\ Brain released and the new model opened, validated, configured and
\ initialized. Any failure after the pre-flight leaves the engine cleanly
\ unloaded with a diagnostic. The CLI and the future API server both call
\ this interface; architecture selection logic is engine-level only.
\
\ 010A.1 — fb-load-swap is the second half: it performs the load/swap against
\ a candidate that has already passed fb-load-check, without re-running the
\ pre-flight (the CLI uses fb-load-check + fb-load-swap so ordinary /load
\ performs the requested validation exactly once; a server that calls
\ fb-load directly gets the same guarantees through fb-load's own check).
\ fb-load-swap retains every validation guarantee: callers must pass a
\ candidate that passed fb-load-check (fb-load itself never skips the
\ check), and failures during the swap leave the clean unloaded state.
: fb-load-swap ( path-a path-u max-seq -- )
  { pa pu maxseq }
  pa pu maxseq false (fb-open) ;
: fb-load ( path-a path-u max-seq -- )
  { pa pu maxseq }
  pa pu fb-load-check
  pa pu maxseq fb-load-swap ;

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

: fb-set-state-reuse ( flag -- )
  ?fb-configurable
  0<> if 1 else 0 then cgen-reuse-on ! ;
: fb-state-reuse? ( -- flag ) cgen-reuse-on @ 0<> ;

: fb-generate-tokens ( ids n max-new -- n-gen )
  fb-loaded? 0= if 2drop drop s" engine: load a Brain first" exception throw then
  cgen-from-tokens ;

: fb-generate-tokens-incremental ( ids n max-new -- n-gen )
  fb-loaded? 0= if 2drop drop s" engine: load a Brain first" exception throw then
  cgen-from-tokens-incremental ;

: fb-continue ( max-new -- n-gen )
  fb-loaded? 0= if drop s" engine: load a Brain first" exception throw then
  cgen-continue ;

: fb-generate-text ( text-a text-u max-new -- n-gen )
  fb-loaded? 0= if 2drop drop s" engine: load a Brain first" exception throw then
  { ta tu maxn | pbuf np }
  tu 16 + cells allocate throw to pbuf
  ta tu pbuf tu 16 + false false ['] tok-encode catch ?dup if
    >r pbuf free drop r> throw
  then to np
  pbuf np maxn ['] fb-generate-tokens catch ?dup if
    >r pbuf free drop r> throw
  then
  pbuf free drop ;

: fb-set-emit ( xt -- ) is tok-emit-fn ;
: fb-set-token-hook ( xt -- ) is on-gen-token ;
: fb-set-stream ( flag -- ) cgen-stream-on ! ;
: fb-sampler-greedy ( -- ) sampler-use-greedy ;
: fb-sampler-prob ( top-k -- ) ( F: temp top-p -- ) sampler-use-prob ;
: fb-seed ( u64 -- ) sampler-seed ;

\ Optional backend counters; zero/no-device when Metal was never selected.
\ The dynamic lookup keeps portable startup independent of the Metal bridge.
: fb-backend-variable-or-zero ( name-a name-u -- n )
  find-name ?dup if name>interpret execute @ else 0 then ;
: fb-gpu-projection-calls ( -- n ) s" mt-gpu-calls" fb-backend-variable-or-zero ;
: fb-gpu-gemv-calls ( -- n ) s" mt-gemv-calls" fb-backend-variable-or-zero ;
: fb-gpu-gemm-calls ( -- n ) s" mt-gemm-calls" fb-backend-variable-or-zero ;
: fb-gpu-token-projections ( -- n ) s" mt-gpu-token-projections" fb-backend-variable-or-zero ;
: fb-gpu-dispatches ( -- n ) s" mt-gpu-dispatches" fb-backend-variable-or-zero ;
: fb-gpu-cmd-buffers ( -- n ) s" mt-cmd-buffers" fb-backend-variable-or-zero ;
: fb-gpu-cmd-commits ( -- n ) s" mt-cmd-commits" fb-backend-variable-or-zero ;
: fb-gpu-sync-waits ( -- n ) s" mt-sync-waits" fb-backend-variable-or-zero ;
: fb-gpu-grouped-cmds ( -- n ) s" mt-grouped-cmds" fb-backend-variable-or-zero ;
: fb-gpu-overlapped-cmds ( -- n ) s" mt-overlapped-cmds" fb-backend-variable-or-zero ;
: fb-gpu-input-uploads ( -- n ) s" mt-input-uploads" fb-backend-variable-or-zero ;
: fb-cpu-q8-projection-calls ( -- n ) s" mt-cpu-q8-calls" fb-backend-variable-or-zero ;
: fb-gpu-execution-us ( -- n ) s" mt-gpu-exec-us" fb-backend-variable-or-zero ;
: fb-gpu-command-us ( -- n ) s" mt-gpu-command-us" fb-backend-variable-or-zero ;
: fb-gpu-wait-us ( -- n ) s" mt-gpu-wait-us" fb-backend-variable-or-zero ;
: fb-gpu-submission-us ( -- n )
  s" mt-gpu-encode-us" fb-backend-variable-or-zero
  s" mt-gpu-commit-us" fb-backend-variable-or-zero + ;
: fb-last-gpu-projection-calls ( -- n ) s" mt-req-gpu-calls" fb-backend-variable-or-zero ;
: fb-last-gpu-gemv-calls ( -- n ) s" mt-req-gemv-calls" fb-backend-variable-or-zero ;
: fb-last-gpu-gemm-calls ( -- n ) s" mt-req-gemm-calls" fb-backend-variable-or-zero ;
: fb-last-gpu-token-projections ( -- n ) s" mt-req-tok-proj" fb-backend-variable-or-zero ;
: fb-last-gpu-dispatches ( -- n ) s" mt-req-dispatches" fb-backend-variable-or-zero ;
: fb-last-gpu-cmd-buffers ( -- n ) s" mt-req-cmd-buffers" fb-backend-variable-or-zero ;
: fb-last-gpu-cmd-commits ( -- n ) s" mt-req-cmd-commits" fb-backend-variable-or-zero ;
: fb-last-gpu-sync-waits ( -- n ) s" mt-req-sync-waits" fb-backend-variable-or-zero ;
: fb-last-gpu-grouped-cmds ( -- n ) s" mt-req-grouped-cmds" fb-backend-variable-or-zero ;
: fb-last-gpu-overlapped-cmds ( -- n ) s" mt-req-overlapped-cmds" fb-backend-variable-or-zero ;
: fb-last-gpu-execution-us ( -- n ) s" mt-req-exec-us" fb-backend-variable-or-zero ;
: fb-last-gpu-command-us ( -- n ) s" mt-req-command-us" fb-backend-variable-or-zero ;
: fb-last-gpu-wait-us ( -- n ) s" mt-req-wait-us" fb-backend-variable-or-zero ;
: fb-last-gpu-submission-us ( -- n )
  s" mt-req-encode-us" fb-backend-variable-or-zero
  s" mt-req-commit-us" fb-backend-variable-or-zero + ;
: fb-gpu-weight-buffers ( -- n ) s" mt-weight-count" fb-backend-variable-or-zero ;
: fb-gpu-weight-bytes ( -- n ) s" mt-weight-bytes" fb-backend-variable-or-zero ;
: fb-gpu-mapped-bytes ( -- n ) s" mt-mapped-bytes" fb-backend-variable-or-zero ;
: fb-gpu-weight-mode$ ( -- a u )
  s" metal-weight-mode$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-live-buffers ( -- n )
  s" fbm-live-buffer-count" find-name ?dup if name>interpret execute else 0 then ;
: fb-gpu-live-groups ( -- n )
  s" fbm-live-group-count" find-name ?dup if name>interpret execute else 0 then ;
: fb-gpu-device$ ( -- a u )
  s" metal-device$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-mode$ ( -- a u )
  s" metal-mode$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-kernel$ ( -- a u )
  s" metal-kernel$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-q8-decode$ ( -- a u )
  s" metal-q8-decode$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-q8-gemm$ ( -- a u )
  s" metal-q8-gemm$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-q8-decode-calls ( -- n ) s" mt-q8opt-decode-calls" fb-backend-variable-or-zero ;
: fb-gpu-q8-r2b8-calls ( -- n ) s" mt-q8opt-r2b8-calls" fb-backend-variable-or-zero ;
: fb-gpu-q8-r4b4-calls ( -- n ) s" mt-q8opt-r4b4-calls" fb-backend-variable-or-zero ;
: fb-gpu-q8-r4b8-calls ( -- n ) s" mt-q8opt-r4b8-calls" fb-backend-variable-or-zero ;
: fb-gpu-q8-fallbacks ( -- n ) s" mt-q8opt-fallbacks" fb-backend-variable-or-zero ;
: fb-gpu-bf16-mode$ ( -- a u )
  s" metal-bf16-mode$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-bf16-kernel$ ( -- a u )
  s" metal-bf16-kernel$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-bf16-a7-calls ( -- n ) s" mt-bf16-a7-calls" fb-backend-variable-or-zero ;
: fb-gpu-bf16-a7-fallbacks ( -- n ) s" mt-bf16-a7-fallbacks" fb-backend-variable-or-zero ;
: fb-gpu-bf16-l2-rows ( -- n ) s" mt-bf16-l2-total" fb-backend-variable-or-zero ;
: fb-gpu-bf16-l3-rows ( -- n ) s" mt-bf16-l3-total" fb-backend-variable-or-zero ;
: fb-last-gpu-bf16-l2-rows ( -- n ) s" mt-req-bf16-l2-rows" fb-backend-variable-or-zero ;
: fb-last-gpu-bf16-l3-rows ( -- n ) s" mt-req-bf16-l3-rows" fb-backend-variable-or-zero ;
: fb-gpu-rec-kernel$ ( -- a u )
  s" metal-rec-kernel$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-rec-gate-opt-calls ( -- n ) s" mt-rec-gate-opt-calls" fb-backend-variable-or-zero ;
: fb-gpu-rec-gate-host-fallbacks ( -- n ) s" mt-rec-gate-host-fallbacks" fb-backend-variable-or-zero ;
: fb-gpu-rec-sig-opt-calls ( -- n ) s" mt-rec-sig-opt-calls" fb-backend-variable-or-zero ;
: fb-gpu-rec-sig-host-fallbacks ( -- n ) s" mt-rec-sig-host-fallbacks" fb-backend-variable-or-zero ;
: fb-gpu-rec-gate-total ( -- n ) s" mt-rec-gate-total" fb-backend-variable-or-zero ;
: fb-gpu-rec-gate-fallback ( -- n ) s" mt-rec-gate-fallback" fb-backend-variable-or-zero ;
: fb-gpu-rec-sig-total ( -- n ) s" mt-rec-sig-total" fb-backend-variable-or-zero ;
: fb-gpu-rec-sig-fallback ( -- n ) s" mt-rec-sig-fallback" fb-backend-variable-or-zero ;
: fb-last-gpu-rec-gate-total ( -- n ) s" mt-req-rec-gate-total" fb-backend-variable-or-zero ;
: fb-last-gpu-rec-gate-fallback ( -- n ) s" mt-req-rec-gate-fallback" fb-backend-variable-or-zero ;
: fb-last-gpu-rec-gate-guard ( -- n ) s" mt-req-rec-gate-guard" fb-backend-variable-or-zero ;
: fb-last-gpu-rec-gate-cert ( -- n ) s" mt-req-rec-gate-cert" fb-backend-variable-or-zero ;
: fb-last-gpu-rec-sig-total ( -- n ) s" mt-req-rec-sig-total" fb-backend-variable-or-zero ;
: fb-last-gpu-rec-sig-fallback ( -- n ) s" mt-req-rec-sig-fallback" fb-backend-variable-or-zero ;
: fb-gpu-graph-mode$ ( -- a u )
  s" metal-graph-mode$" find-name ?dup if name>interpret execute else s" none" then ;
\ R003.F.4D graph=4 full-attention / persistent-KV diagnostics.
: fb-g4-stat ( a u -- n )
  find-name ?dup if name>interpret execute else 0 then ;
: fb-g4-graph-enabled? ( -- flag ) s" mt4-stat-enabled" fb-g4-stat 0<> ;
: fb-g4-selected? ( -- flag ) s" mt4-stat-selected" fb-g4-stat 0<> ;
: fb-g4-attn-blocks ( -- n ) s" mt4-stat-attn-blocks" fb-g4-stat ;
: fb-g4-attn-batch-blocks ( -- n ) s" mt4-stat-attn-batch-blocks" fb-g4-stat ;
: fb-g4-attn-fallbacks ( -- n ) s" mt4-stat-attn-fallbacks" fb-g4-stat ;
: fb-g4-kv-uploads ( -- n ) s" mt4-stat-kv-uploads" fb-g4-stat ;
: fb-g4-kv-downloads ( -- n ) s" mt4-stat-kv-downloads" fb-g4-stat ;
: fb-g4-kv-upload-bytes ( -- n ) s" mt4-stat-kv-upload-bytes" fb-g4-stat ;
: fb-g4-kv-download-bytes ( -- n ) s" mt4-stat-kv-download-bytes" fb-g4-stat ;
: fb-g4-kv-writes ( -- n ) s" mt4-stat-kv-writes" fb-g4-stat ;
: fb-g4-kv-reset-bytes ( -- n ) s" mt4-stat-kv-reset-bytes" fb-g4-stat ;
: fb-g4-rope-build-us ( -- n ) s" mt4-stat-rope-build-us" fb-g4-stat ;
: fb-g4-tap-splits ( -- n ) s" mt4-stat-tap-splits" fb-g4-stat ;
: fb-gpu-vsum$ ( -- a u )
  s" metal-vsum-mode$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-gpu-vsum-selector$ ( -- a u )
  s" metal-vsum-selector$" find-name ?dup if name>interpret execute else s" none" then ;
: fb-g4-vsum-opt-calls ( -- n ) s" mt4-stat-vsum-opt-calls" fb-g4-stat ;
: fb-g4-vsum-inc-calls ( -- n ) s" mt4-stat-vsum-inc-calls" fb-g4-stat ;
: fb-g4-vsum-fallbacks ( -- n ) s" mt4-stat-vsum-fallbacks" fb-g4-stat ;
: fb-g4-vsum-selector ( -- n ) s" mt4-stat-vsum-selector" fb-g4-stat ;
: fb-g4-vsum-effective ( -- n ) s" mt4-stat-vsum-effective" fb-g4-stat ;
: fb-g4-kv-allocated-bytes ( -- n ) s" mt4-stat-kv-allocated-bytes" fb-g4-stat ;
: fb-g4-kv-populated-bytes ( -- n ) s" mt4-stat-kv-populated-bytes" fb-g4-stat ;
: fb-g4-scratch-allocated-bytes ( -- n ) s" mt4-stat-scratch-allocated-bytes" fb-g4-stat ;
: fb-g4-recurrent-bytes ( -- n )
  s" gx-default-ctx" find-name ?dup if
    name>interpret execute ?dup if s" gx-rec-bytes" find-name ?dup if name>interpret execute else 0 then else 0 then
  else 0 then ;

: fb-gpu-graph-chains ( -- n ) s" mt-gx-chains" fb-backend-variable-or-zero ;
: fb-last-gpu-graph-chains ( -- n ) s" mt-req-gx-chains" fb-backend-variable-or-zero ;
: fb-gpu-graph-saved-waits ( -- n ) s" mt-gx-saved-waits" fb-backend-variable-or-zero ;
: fb-last-gpu-graph-saved-waits ( -- n ) s" mt-req-gx-saved-waits" fb-backend-variable-or-zero ;
: fb-gpu-graph-barriers ( -- n ) s" mt-gx-barriers" fb-backend-variable-or-zero ;
: fb-last-gpu-graph-barriers ( -- n ) s" mt-req-gx-barriers" fb-backend-variable-or-zero ;
: fb-gpu-bf16-projection-calls ( -- n ) s" mt-bf16-gpu-calls" fb-backend-variable-or-zero ;
: fb-gpu-bf16-gemv-calls ( -- n ) s" mt-bf16-gemv-calls" fb-backend-variable-or-zero ;
: fb-gpu-bf16-gemm-calls ( -- n ) s" mt-bf16-gemm-calls" fb-backend-variable-or-zero ;
: fb-gpu-bf16-cpu-calls ( -- n ) s" mt-bf16-cpu-calls" fb-backend-variable-or-zero ;
: fb-gpu-bf16-exec-us ( -- n ) s" mt-bf16-exec-us" fb-backend-variable-or-zero ;
: fb-last-gpu-bf16-projection-calls ( -- n ) s" mt-req-bf16-gpu-calls" fb-backend-variable-or-zero ;
: fb-last-gpu-bf16-gemv-calls ( -- n ) s" mt-req-bf16-gemv-calls" fb-backend-variable-or-zero ;
: fb-last-gpu-bf16-gemm-calls ( -- n ) s" mt-req-bf16-gemm-calls" fb-backend-variable-or-zero ;
: fb-last-gpu-bf16-cpu-calls ( -- n ) s" mt-req-bf16-cpu-calls" fb-backend-variable-or-zero ;
: fb-last-gpu-bf16-exec-us ( -- n ) s" mt-req-bf16-exec-us" fb-backend-variable-or-zero ;

: fb-ops-summary ( -- ) fb-loaded? if arch-ops-summary then ;
: fb-info ( -- )
  ." fb_loaded=" fb-loaded? if 1 else 0 then .
  fb-loaded? if
    ."  model=" fb-model-name$ type
    ."  arch=" fb-model-architecture$ type
    ."  config=" fb-model-config$ type
    ."  class=" fb-support-class$ type
    ."  layers=" fb-model-layers .
    ."  width=" fb-model-width .
    ."  vocab=" fb-model-vocab .
    ."  context=" fb-model-context .
    ."  cache=" fb-context-used . ." /" fb-context-capacity .
    ."  exec=" fb-config @ .
    fb-model-params ?dup if ."  params=" . else ."  params=unknown" then
    ."  quant=" fb-model-quant$ type
    ."  work=" fb-model-bytes . ." B"
    arch-ops-summary
  then cr ;
