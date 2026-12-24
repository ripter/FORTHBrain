\ FORTHBrain 010B — OpenAI-compatible API application layer.
\
\ Application code (tools/server/), loaded by server.fs alongside
\ forthbrain.fs, src/chat-session.fs, tools/server/json.fs and
\ tools/server/httpd.fs. Forth owns all application logic and neural
\ computation; the transport (httpd.fs) is the platform layer; the engine
\ (forthbrain.fs) is untouched by any server code.
\
\ This file covers server configuration, startup (unified fb-load usage),
\ request validation, the /v1 models and health payloads, and the chat
\ completion pipeline: chat serialization through src/chat-session.fs,
\ tokenization, exact-prefix incremental generation, request-local
\ sampling with restore, stop strings (including across-token matches),
\ SSE streaming with complete-UTF-8 deltas, usage accounting with cached
\ tokens, and the centralized engine-diagnostic -> API error mapping.
\
\ Gforth 1.0.2 discipline (see json.fs/httpd.fs headers): no exit inside
\ begin loops, no >r across string throws or locals, no pictured numeric
\ output, no 32-bit stores inside locals words (httpd's pfd-set helper),
\ locals never named i alongside ?do, escape-free literals use s" and
\ CRLF-bearing literals use s\" (never ending in an escaped quote).
\
\ Public surface:
\   api-start       ( -- lfd )      config -> load -> bind; throws
\   api-serve       ( fd -- )        one request on an accepted socket
\   api-shutdown    ( -- )           release engine state
\   api-close-listen ( -- )          close the listening socket

require ../../forthbrain.fs
require ../../src/chat-session.fs
require json.fs
require httpd.fs

\ ---------------------------------------------------------------------------
\ Server configuration (plain globals, mirroring the CLI's storage style)
\ ---------------------------------------------------------------------------

18632 constant FB-DEFAULT-PORT        \ avoids 8080 (llama.cpp), 5000/8081
                                      \ (local LLM servers incl. luaLLM),
                                      \ 11434 (Ollama)
2048  constant FB-DEFAULT-CONTEXT
512   constant FB-DEFAULT-MAX-TOKENS
8     constant FB-MAX-STOPS
64    constant FB-MAX-STOP-LEN
: valid-stop-length? ( bytes -- flag ) ( F: -- ) 1 FB-MAX-STOP-LEN 1+ within ;

Create cfg-model 512 allot   Variable cfg-model-len
Create cfg-alias 128 allot   Variable cfg-alias-len
Create cfg-host 64 allot     Variable cfg-host-len
Variable cfg-port
Variable cfg-context
Variable cfg-workers
Variable cfg-batch
Variable cfg-backend          \ 0 auto 1 portable 2 native 3 experimental Metal
Variable cfg-strict           \ 0 off, 1 single, N pool
Variable cfg-gemm             \ 0 incumbent, 1 r002
Variable cfg-elem             \ 0 incumbent, 1 native
Variable cfg-profile          \ 0 precision 1 reference
Variable cfg-reuse
FVariable cfg-temp
Variable cfg-topk
FVariable cfg-topp
Variable cfg-seed-set
Variable cfg-seed
Variable cfg-max-tokens
Variable cfg-stop-count
Create cfg-stop-buf FB-MAX-STOPS FB-MAX-STOP-LEN * allot
Create cfg-stop-lens FB-MAX-STOPS cells allot
Variable cfg-body-limit
Variable cfg-timeout-ms
Variable cfg-backlog
Variable cfg-thinking           \ -1 unset 0 off 1 on
Variable cfg-effort             \ -1 unset 0 xhigh 1 medium 2 low
Variable cfg-preserve           \ -1 unset 0 off 1 on
Create cfg-serializer 64 allot
Variable cfg-serializer-len
Create cfg-graph 16 allot
Variable cfg-graph-len
Create cfg-vsum 16 allot
Variable cfg-vsum-len
Variable cfg-log-stats
Variable cfg-loaded             \ 1 after a successful load
Variable cfg-start-us           \ utime at startup (uptime base)

: cfg-init ( -- )
  0 cfg-model-len !  0 cfg-alias-len !  0 cfg-host-len !
  0 cfg-serializer-len !
  s" 127.0.0.1" dup cfg-host-len ! cfg-host swap cmove
  0 cfg-graph-len !
  0 cfg-vsum-len !
  FB-DEFAULT-PORT cfg-port !
  FB-DEFAULT-CONTEXT cfg-context !
  1 cfg-workers !
  1 cfg-batch !
  0 cfg-backend !
  0 cfg-strict !
  0 cfg-gemm !
  0 cfg-elem !
  0 cfg-profile !
  1 cfg-reuse !
  0.8e cfg-temp f!
  40 cfg-topk !
  0.95e cfg-topp f!
  0 cfg-seed-set !
  0 cfg-seed !
  FB-DEFAULT-MAX-TOKENS cfg-max-tokens !
  0 cfg-stop-count !
  1048576 cfg-body-limit !
  30000 cfg-timeout-ms !
  8 cfg-backlog !
  -1 cfg-thinking !
  -1 cfg-effort !
  -1 cfg-preserve !
  0 cfg-log-stats !
  0 cfg-loaded !
  utime drop cfg-start-us ! ;

: api-prefix? ( a u pre-a pre-u -- flag )
  { a u pa pu }
  u pu < if false exit then
  a pu pa pu compare 0= ;

\ ---------------------------------------------------------------------------
\ Model path resolution and configuration validation
\ ---------------------------------------------------------------------------

\ named model shortcuts (mirrors the CLI's cli-resolve-path)
Create api-model-buf 512 allot
\ Join dir/file into api-model-buf (bounded to 511 bytes).
\   Data stack:  ( da du fa fu -- a u )
\   FP stack:    ( -- )
: api-join-dir-file ( da du fa fu -- a u )
  { da du fa fu | len }
  du fu + 1+ 511 min to len
  da api-model-buf du 511 min move
  du 511 < if [char] / api-model-buf du + c! then
  du 1+ len < if fa api-model-buf du 1+ + len du 1+ - move then
  api-model-buf len ;
\ Resolve named model under FORTHBRAIN_MODELS_DIR (if present there) or build/models/.
\   Data stack:  ( file-a file-u -- a u )
\   FP stack:    ( -- )
: api-resolve-dir-model ( file-a file-u -- a u )
  { fa fu | da du }
  s" FORTHBRAIN_MODELS_DIR" getenv to du to da
  du 0> if
    da du fa fu api-join-dir-file
    2dup file-status nip 0= if exit then
    2drop
  then
  s" build/models" fa fu api-join-dir-file
  2dup file-status nip 0= if exit then
  du 0> if 2drop da du fa fu api-join-dir-file then ;
: api-model-path$ ( -- a u )
  cfg-model cfg-model-len @ { ma mu }
  ma mu s" smollm2" str= if
    s" FORTHBRAIN_SMOLLM2" getenv dup 0= if
      2drop s" SmolLM2-135M-Instruct-Q4_0.gguf" api-resolve-dir-model
    then
    exit
  then
  ma mu s" qwen35-0.8b" str= if
    s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
      2drop s" Qwen3.5-0.8B-UD-Q8_K_XL.gguf" api-resolve-dir-model
    then
    exit
  then
  ma mu s" qwen38-27b" str= ma mu s" qwen35-27b" str= or if
    s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
      2drop s" Qwen3.8-27B-UD-Q8_K_XL.gguf" api-resolve-dir-model
    then
    exit
  then
  ma mu ;

: api-default-alias$ ( -- a u )
  { | ma mu }
  cfg-alias cfg-alias-len @ to mu to ma
  mu 0<> if ma mu exit then
  cfg-model cfg-model-len @ to mu to ma
  ma mu s" smollm2" str= if s" smollm2" exit then
  ma mu s" qwen35-0.8b" str= if s" qwen35-0.8b" exit then
  ma mu s" qwen38-27b" str= if s" qwen38-27b" exit then
  ma mu s" qwen35-27b" str= if s" qwen38-27b" exit then
  ma mu ;

: api-verify-config ( -- )
  cfg-model-len @ 0= if
    s" server: no model configured (set --model, FORTHBRAIN_MODEL or use a model alias)" exception throw
  then
  cfg-context @ 1 < cfg-context @ CGEN-MAX-CONTEXT > or if
    s" server: context capacity must be in [1, 32768]" exception throw
  then
  cfg-workers @ 1 < cfg-workers @ 32 > or if
    s" server: workers must be in [1, 32]" exception throw
  then
  cfg-batch @ 1 < cfg-batch @ 32 > or if
    s" server: batch size must be in [1, 32]" exception throw
  then
  cfg-port @ 0 >= cfg-port @ 65536 < and 0= if
    s" server: port must be in [0, 65535]" exception throw
  then
  cfg-temp f@ fdup f-finite? 0= if fdrop
    s" server: temperature must be finite" exception throw
  then
  f0< if s" server: temperature must be non-negative" exception throw then
  cfg-topk @ 0< if s" server: top-k must be non-negative" exception throw then
  cfg-topp f@ fdup f-finite? 0= if fdrop
    s" server: top-p must be finite" exception throw
  then
  fdup f0<= if fdrop
    s" server: top-p must be in (0, 1]" exception throw
  then
  1e f> if s" server: top-p must be in (0, 1]" exception throw then ;

\ ---------------------------------------------------------------------------
\ Engine configuration and model loading
\ ---------------------------------------------------------------------------

: cfg-graph-canonical ( a u -- ca cu )
  { a u }
  a u s" 0" str= if s" 0" exit then
  a u s" off" str= if s" 0" exit then
  a u s" 1" str= if s" 1" exit then
  a u s" ffn" str= if s" 1" exit then
  a u s" 2" str= if s" 2" exit then
  a u s" on" str= if s" 2" exit then
  a u s" layer" str= if s" 2" exit then
  a u s" 3" str= if s" 3" exit then
  a u s" rec" str= if s" 3" exit then
  a u s" rec-deltanet" str= if s" 3" exit then
  a u s" linear-core" str= if s" 3" exit then
  a u s" 4" str= if s" 4" exit then
  a u s" attn" str= if s" 4" exit then
  a u s" attn-full" str= if s" 4" exit then
  a u s" full-attention" str= if s" 4" exit then
  s" server: invalid graph (0|1|2|3|4|off|ffn|layer|rec|attn)" exception throw ;

: cfg-store-graph-string ( ca cu -- )
  { ga gu }
  gu 16 > if s" server: graph value too long" exception throw then
  ga cfg-graph gu move gu cfg-graph-len ! ;

: api-apply-graph-env ( -- )
  { | xt }
  cfg-graph-len @ 0= if exit then
  s" setenv" find-name ?dup if
    name>interpret to xt
    s" FORTHBRAIN_METAL_GRAPH" cfg-graph cfg-graph-len @ 1 xt execute drop
  else drop then ;

: cfg-vsum-canonical ( a u -- ca cu )
  { a u }
  a u s" incumbent" str= if s" incumbent" exit then
  a u s" inc" str= if s" incumbent" exit then
  a u s" original" str= if s" incumbent" exit then
  a u s" orig" str= if s" incumbent" exit then
  a u s" 0" str= if s" incumbent" exit then
  a u s" optimized" str= if s" optimized" exit then
  a u s" opt" str= if s" optimized" exit then
  a u s" parallel" str= if s" optimized" exit then
  a u s" perdim" str= if s" optimized" exit then
  a u s" 1" str= if s" optimized" exit then
  a u s" auto" str= if s" auto" exit then
  a u s" default" str= if s" auto" exit then
  s" server: invalid vsum (incumbent|optimized|auto)" exception throw ;

: cfg-store-vsum-string ( ca cu -- )
  { va vu }
  vu 16 > if s" server: vsum value too long" exception throw then
  va cfg-vsum vu move vu cfg-vsum-len ! ;

: api-apply-vsum-env ( -- )
  { | xt }
  cfg-vsum-len @ 0= if exit then
  s" setenv" find-name ?dup if
    name>interpret to xt
    s" FORTHBRAIN_METAL_VSUM" cfg-vsum cfg-vsum-len @ 1 xt execute drop
  else drop then ;

: api-apply-exec-config ( -- )
  api-apply-graph-env
  api-apply-vsum-env
  \ backend first (fb-select-backend records the choice; a loaded model
  \ would be re-bound, nothing is loaded yet)
  cfg-backend @ case
    1 of fb-use-portable endof
    2 of fb-use-native endof
    3 of fb-use-metal endof
    fb-use-auto
  endcase
  cfg-workers @ fb-set-workers
  cfg-batch @ fb-set-batch-size
  cfg-reuse @ fb-set-state-reuse ;

: api-apply-profile ( -- )
  \ the precision/reference profiles exist for Qwen Brains only
  { | ca cu }
  fb-model-config$ to cu to ca
  ca cu s" qwen" api-prefix? 0= if
    exit
  then
  cfg-profile @ 1 = if
    cfg-backend @ 1 <> if
      s" server: reference profile requires portable execution (--backend portable)" exception throw
    then
    fb-use-reference
  else
    fb-use-precision
  then ;

: api-gemm-name$ ( -- a u )
  cfg-gemm @ 0<> if s" r002" else s" incumbent" then ;

: api-elem-name$ ( -- a u )
  cfg-elem @ 0<> if s" native" else s" incumbent" then ;

\ Apply qualified strict-parity, r002 batched GEMM, and/or native elementwise
\ bindings when `--strict`, `--gemm r002`, and/or `--elem native` are active.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
\   Exceptions:  Throws `"server: ..."` if portable or requested words missing.
: api-apply-strict ( -- )
  cfg-strict @ 0= cfg-gemm @ 0= cfg-elem @ 0= and and if exit then
  fb-loaded? 0= if exit then
  fb-config @ 1 = if
    cfg-strict @ 0<> if
      s" server: strict kernels require native execution" exception throw
    then
    cfg-gemm @ 0<> if
      s" server: r002 gemm kernels require native execution" exception throw
    then
    s" server: native elementwise kernels require native execution" exception throw
  then
  \ Ensure the native backend is loaded even if --backend auto left SmolLM2 unbound.
  s" forthbrain-elem-on" find-name 0= if
    fb-use-native
  then
  cfg-strict @ 0<> cfg-gemm @ 0<> or if
    cfg-strict @ ?dup 0= if fb-worker-count then { nw }
    cfg-strict @ 0<> cfg-gemm @ 0<> and if
      nw 1 <= if
        s" forthbrain-use-r002-strict-gemm"
      else
        s" forthbrain-parallel-r002-strict-gemm"
      then
    else
      cfg-strict @ 0<> if
        nw 1 <= if
          s" forthbrain-use-r002-strict"
        else
          s" forthbrain-parallel-r002-strict"
        then
      else
        nw 1 <= if
          s" forthbrain-use-r002-gemm"
        else
          s" forthbrain-parallel-r002-gemm"
        then
      then
    then
    find-name dup 0= if
      drop
      s" server: requested r002 kernels unavailable (native backend not built?)" exception throw
    then
    name>interpret
    nw 1 <= if execute else nw swap execute then
  then
  cfg-elem @ 0<> if
    s" forthbrain-elem-on" find-name dup 0= if
      drop
      s" server: requested native elementwise kernels unavailable (native backend not built?)" exception throw
    then
    name>interpret execute
  then
  \ Re-overlay Metal Q8_0 ops if Metal backend was selected so --gemm r002 /
  \ --elem native compose cleanly with Metal Q8_0 instead of overwriting it.
  fb-config @ 3 = if
    s" mt-overlay-q8" fb-run-word? 0= if
      s" server: metal overlay word missing" exception throw
    then
  then ;

: api-apply-sampler-defaults ( -- )
  cfg-temp f@ f0> if
    cfg-temp f@ cfg-topp f@ cfg-topk @ fb-sampler-prob
  else
    fb-sampler-greedy
  then ;

: api-preset-seed ( -- )
  cfg-seed-set @ 0= if exit then
  cfg-seed @ fb-seed ;

: api-apply-serializer-settings ( -- )
  cfg-thinking @ 0>= if
    CHAT-CAP-THINKING chat-capability? if
      cfg-thinking @ CHAT-SET-THINKING chat-setting!
    then
  then
  cfg-effort @ 0>= if
    CHAT-CAP-EFFORT chat-capability? if
      cfg-effort @ CHAT-SET-EFFORT chat-setting!
    then
  then
  cfg-preserve @ 0>= if
    CHAT-CAP-PRESERVE chat-capability? if
      cfg-preserve @ CHAT-SET-PRESERVE chat-setting!
    then
  then ;

\ Select and initialize chat serializer: optional explicit id from
\ `--chat-serializer` / `FORTHBRAIN_CHAT_SERIALIZER`, or default exact
\ GGUF chat-template matching.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: api-apply-chat-template ( -- )
  cfg-serializer-len @ 0> if
    cfg-serializer cfg-serializer-len @ chat-select-id drop
  else
    s" FORTHBRAIN_CHAT_SERIALIZER" getenv dup 0> if
      chat-select-id drop
    else
      2drop
      fb-chat-template dup 0= if
        2drop
        s" server: model has no chat template" exception throw
      then
      chat-select-template drop
    then
  then
  chat-init
  \ configured serializer settings (capability-gated)
  cfg-thinking @ 1 = CHAT-CAP-THINKING chat-capability? 0= and if
    ." note: thinking requested but the serializer does not support it" cr
  then
  api-apply-serializer-settings ;

: api-load-model ( -- )
  0 cfg-loaded !
  \ unified load: fb-load performs its own pre-flight and swap; on failure
  \ the engine stays cleanly unloaded and the diagnostic is reported
  api-model-path$ cfg-context @ fb-load
  1 cfg-loaded !
  api-apply-profile
  api-apply-strict
  api-preset-seed
  api-apply-sampler-defaults
  api-apply-chat-template ;

\ ---------------------------------------------------------------------------
\ Request-scoped generation state (one active generation at a time)
\ ---------------------------------------------------------------------------

Variable gq-fd                 \ current client fd (0 = none)
Variable gq-prompt             \ heap storage owned by the single active request
Variable gq-ids
Variable gq-stream             \ 1 = SSE
Variable gq-stop-requested
Variable gq-stop-at            \ truncate emitted content at this byte count
Variable gq-transport-dead
Variable gq-headers-sent
Variable gq-nstops
Create gq-stop-a FB-MAX-STOPS cells allot
Create gq-stop-n FB-MAX-STOPS cells allot
Variable gq-max-stop-len
Create gq-out sbuf allot
gq-out sbuf-init
Variable gq-flushed            \ bytes already written to the socket
Variable gq-search-from        \ first possible match start on next append
Variable gq-include-usage
Create gq-id 64 allot          \ request/response id (chatcmpl-...)
Variable gq-id-len
Variable gq-created
FVariable gq-samp-temp
Variable gq-samp-topk
FVariable gq-samp-topp

\ sampler snapshot for request-local restore (mode + parameters)
Variable gq-samp-xt
Create gq-saved-rng 4 cells allot
Variable gq-local-seed

: gq-samp-snapshot ( -- )
  sampler-current gq-samp-xt ! false gq-local-seed !
  samp-temp f@ gq-samp-temp f!
  samp-top-k @ gq-samp-topk !
  samp-top-p f@ gq-samp-topp f! ;

: gq-samp-restore ( -- )
  gq-samp-temp f@ samp-temp f! gq-samp-topp f@ samp-top-p f!
  gq-samp-topk @ samp-top-k ! gq-samp-xt @ is op-select-token
  gq-local-seed @ if gq-saved-rng rng-s 4 cells move then ;

\ per-request id (chatcmpl-<hex of utime + counter>)
Variable gq-id-counter

: gq-make-id ( -- )
  utime drop { base }
  gq-id-counter @ base 32 lshift xor to base
  gq-id-counter @ 1+ gq-id-counter !
  s" chatcmpl-" dup gq-id-len ! gq-id swap move
  \ append 12 hex digits of base
  base { v }
  12 0 ?do
    v 15 and { d }
    d 10 < if [char] 0 d + else [char] a d 10 - + then
    gq-id 9 + 11 i - + c!     \ "chatcmpl-" = 9 chars; digits at 9..20
    v 4 rshift to v
  loop
  21 gq-id-len ! ;

: gq-now-seconds ( -- n )
  utime drop 1000000 / ;

\ stop-string scan over the accumulated emitted content
Variable gq-best-pos
Variable gq-best-len

\ Clamp byte offset pos downward to a UTF-8 codepoint boundary (>= gq-flushed @).
\   Data stack:  ( pos -- pos' )
\   FP stack:    ( -- )
: gq-utf8-floor ( pos -- pos' )
  { pos | floor base olen }
  gq-flushed @ to floor
  gq-out sbuf-len@ to olen
  pos olen >= if olen exit then
  pos floor <= if floor exit then
  gq-out sbuf-a@ to base
  begin
    pos floor > if
      base pos + c@ $c0 and $80 =
    else false then
  while
    pos 1- to pos
  repeat
  pos ;

\ Only new bytes and the preceding max-length-minus-one overlap can match.
\ Sets gq-stop-at to the earliest match byte offset (longest match on tie)
\ and gq-stop-requested to 1 when found.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: gq-scan-stops ( -- )
  gq-nstops @ 0= if exit then
  gq-out sbuf-len@ { olen | sa su from ma mu res }
  gq-search-from @ to from
  olen gq-best-pos !
  0 gq-best-len !
  gq-nstops @ 0 ?do
    i cells gq-stop-a + @ to sa
    i cells gq-stop-n + @ to su
    gq-out sbuf-a@ from + olen from - sa su search to res to mu to ma
    res if
      ma gq-out sbuf-a@ - { pos }
      pos gq-best-pos @ < if
        pos gq-best-pos !
        su gq-best-len !
      else
        pos gq-best-pos @ = if
          su gq-best-len @ > if
            su gq-best-len !
          then
        then
      then
    then
  loop
  olen gq-max-stop-len @ - 1+ 0 max gq-search-from !
  gq-best-pos @ olen < if
    gq-best-pos @ gq-stop-at !
    1 gq-stop-requested !
  then ;

\ one SSE content delta, JSON text built via the emitter
: gq-sse-delta ( a u -- ok? )
  { da du | ba bu }
  json-begin
  json-begin-obj
  s" id" json-key gq-id gq-id-len @ json-put-str
  s" object" json-key s" chat.completion.chunk" json-put-str
  s" created" json-key gq-created @ s>d json-put-int
  s" model" json-key cfg-alias cfg-alias-len @ json-put-str
  s" choices" json-key
  json-begin-arr
  json-begin-obj
  s" index" json-key 0 s>d json-put-int
  s" delta" json-key
  json-begin-obj
  s" content" json-key da du json-put-str
  json-end
  s" finish_reason" json-key json-put-null
  json-end
  json-end
  json-end
  json-finish to bu to ba
  gq-fd @ ba bu sse-data ;

: gq-sse-final ( finish$ -- ok? )
  { fa fu | ba bu }
  json-begin
  json-begin-obj
  s" id" json-key gq-id gq-id-len @ json-put-str
  s" object" json-key s" chat.completion.chunk" json-put-str
  s" created" json-key gq-created @ s>d json-put-int
  s" model" json-key cfg-alias cfg-alias-len @ json-put-str
  s" choices" json-key
  json-begin-arr
  json-begin-obj
  s" index" json-key 0 s>d json-put-int
  s" delta" json-key json-begin-obj json-end
  s" finish_reason" json-key fa fu json-put-str
  json-end
  json-end
  json-end
  json-finish to bu to ba
  gq-fd @ ba bu sse-data ;

\ Emitted byte callback (complete UTF-8 sequences from tok-stream-push):
\ accumulates into gq-out, checks stop strings, and in streaming mode emits
\ UTF-8-aligned content deltas while holding back max_stop_len - 1 bytes.
\   Data stack:  ( a u -- )
\   FP stack:    ( -- )
: gq-emit ( a u -- )
  { a u | olen hold flush fa fn stream-ok }
  gq-transport-dead @ gq-stop-requested @ or if exit then
  u 0<= if exit then
  a u gq-out sbuf-append
  gq-scan-stops
  gq-stream @ if
    gq-out sbuf-len@ to olen
    gq-stop-requested @ if
      gq-stop-at @ gq-utf8-floor to flush
    else
      gq-max-stop-len @ 1- 0 max to hold
      olen hold > if
        olen hold - gq-utf8-floor to flush
      else
        0 to flush
      then
    then
    flush gq-flushed @ > if
      gq-out sbuf-a@ gq-flushed @ + to fa
      flush gq-flushed @ - to fn
      fa fn gq-sse-delta to stream-ok
      stream-ok 0= if
        1 gq-transport-dead !
      else
        flush gq-flushed !
      then
    then
  then ;

\ Per-token hook: stops decode on dead transport, stop string, SIGTERM
\ request, or client socket disconnect.
\   Data stack:  ( tok step -- stop? )
\   FP stack:    ( -- )
: gq-token-hook ( tok step -- stop? )
  2drop
  gq-transport-dead @ if true exit then
  gq-stop-requested @ if true exit then
  fb-term-requested? if
    1 gq-transport-dead !
    true exit
  then
  gq-fd @ fd-disconnected? if
    1 gq-transport-dead !
    true
  else
    false
  then ;

\ installed once at startup (application-level hook policy)
: gq-install-hooks ( -- )
  ['] gq-emit fb-set-emit
  ['] gq-token-hook fb-set-token-hook
  1 fb-set-stream ;

\ ---------------------------------------------------------------------------
\ API errors: centralized status/message, engine-diagnostic mapping
\ ---------------------------------------------------------------------------

Variable api-err-status
Create api-err-msg 512 allot Variable api-err-len
Create api-err-code-buf 32 allot Variable api-err-code-len

\ the API layer's own error throw (code -4000; details in the globals)
: api-throw-err ( status code-a code-u msg-a msg-u -- )
  { st ca cu ma mu }
  st api-err-status !
  mu 512 > if 512 to mu then
  ma api-err-msg mu move  mu api-err-len !
  cu 32 > if 32 to cu then
  ca api-err-code-buf cu move cu api-err-code-len !
  -4000 throw ;

: api-status$ ( n -- a u )
  dup 200 = if drop s" OK" exit then
  dup 400 = if drop s" Bad Request" exit then
  dup 404 = if drop s" Not Found" exit then
  dup 405 = if drop s" Method Not Allowed" exit then
  dup 408 = if drop s" Request Timeout" exit then
  dup 413 = if drop s" Payload Too Large" exit then
  dup 429 = if drop s" Too Many Requests" exit then
  dup 500 = if drop s" Internal Server Error" exit then
  dup 501 = if drop s" Not Implemented" exit then
  dup 503 = if drop s" Service Unavailable" exit then
  drop s" Error" ;

: api-respond-error ( fd status msg-a msg-u code-a code-u -- ok? )
  { fd st ma mu ca cu | ba bu }
  json-begin
  json-begin-obj
  s" error" json-key
  json-begin-obj
  s" message" json-key ma mu json-put-str
  s" type" json-key
  st 500 < if s" invalid_request_error" else s" server_error" then json-put-str
  s" param" json-key json-put-null
  s" code" json-key ca cu json-put-str
  json-end
  json-end
  json-finish to bu to ba
  fd st dup api-status$ s" application/json" ba bu http-respond ;

\ engine diagnostic prefix -> ( status ); the caller composes the
\ message from the diagnostic itself. This is the single place the server
\ couples to engine diagnostic strings (010A.2 readiness contract); the
\ regression suite pins the prefixes below.
: api-map-diag ( a u -- status )
  { da du }
  da du s" model loading:" api-prefix? if 503 exit then
  da du s" chat:" api-prefix? if 400 exit then
  da du s" tok:" api-prefix? if 400 exit then
  da du s" cgen:" api-prefix? if 400 exit then
  da du s" engine:" api-prefix? if 400 exit then
  da du s" sampler:" api-prefix? if 400 exit then
  da du s" brain:" api-prefix? if 500 exit then
  da du s" arch:" api-prefix? if 400 exit then
  da du s" ml:" api-prefix? if 500 exit then
  da du s" json:" api-prefix? if 400 exit then
  da du s" server:" api-prefix? if 400 exit then
  da du s" http: request body too large" api-prefix? if 413 exit then
  da du s" http: request headers too large" api-prefix? if 413 exit then
  da du s" http: chunked transfer encoding" api-prefix? if 501 exit then
  da du s" http: client read timeout" api-prefix? if 408 exit then
  da du s" http:" api-prefix? if 400 exit then
  500 ;

: api-report-error ( fd code -- )
  { fd code | ea eu st }
  code -4000 = if
    fd api-err-status @ api-err-msg api-err-len @ api-err-code-buf api-err-code-len @
    api-respond-error drop
    exit
  then
  code error$ to eu to ea
  ea eu api-map-diag to st
  \ keep the engine diagnostic verbatim as the client message; classify as
  \ invalid_request_error for 4xx and internal_error otherwise
  fd st ea eu s" engine_error" api-respond-error drop ;

\ ---------------------------------------------------------------------------
\ Request validation helpers (operate on parsed JSON nodes)
\ ---------------------------------------------------------------------------

Create qc-content sbuf allot   \ dynamic text-content accumulation buffer
qc-content sbuf-init

: qc-add-content ( a u -- )
  { a u }
  u 0<= if exit then
  a u qc-content sbuf-append ;

\ content: string | [{"type":"text","text":...}] | null/missing
: api-check-content ( node -- ok? )
  { n | ok t t2 }
  n 0= if true exit then
  n jn-type@ JN-T-STR = if true exit then
  n jn-type@ JN-T-ARR = if
    true to ok
    n jn-count 0 ?do
      ok 0= if leave then
      n i jn-child { item }
      item jn-type@ JN-T-OBJ <> if
        false to ok
        leave
      then
      item s" type" jn-find { typ }
      typ jn-absent? if
        \ no type -> require "text"
        item s" text" jn-find 0= if
          false to ok
          leave
        then
      else
        typ jn-str$ to t2 to t
        t t2 s" text" str= 0= if
          \ explicit reject for image/audio/video/tool content
          false to ok
          leave
        then
        item s" text" jn-find 0= if
          false to ok
          leave
        then
      then
    loop
    ok exit
  then
  false ;

\ ---------------------------------------------------------------------------
\ Chat completion request handling
\ ---------------------------------------------------------------------------

Variable cp-stream
Variable cp-usage-flag
Variable cp-max-tokens
FVariable cp-temp           \ unset marker = -1
Variable cp-topk            \ unset marker = -1
FVariable cp-topp           \ unset marker = -1
Variable cp-seed-set
Variable cp-seed

\ -- json value accessors ------------------------------------------------

: api-opt-i64 ( node key-a key-u -- lo hi flag )
  { n ka ku | c }
  n ka ku jn-find to c
  c jn-absent? if 0 s>d false exit then
  c jn-int64 true ;

: api-opt-f ( node key-a key-u -- ) ( F: -- r flag )
  { n ka ku | c }
  n ka ku jn-find to c
  c jn-absent? if 0e false exit then
  c jn-double true ;

: api-opt-bool ( node key-a key-u -- v flag )
  { n ka ku | c }
  n ka ku jn-find to c
  c jn-absent? if 0 false exit then
  c jn-bool true ;

\ stop parameter: string or array of 1..8 strings of 1..64 bytes; the
\ strings point into the parsed tree (live for the request duration)
: api-stop-parse ( stop-node -- )
  { sn | cnt sa su c2 }
  0 gq-nstops !
  0 gq-max-stop-len !
  sn jn-type@ JN-T-ARR = if
    sn jn-count to cnt
    cnt 0= if
      400 s" bad_request" s" stop must be a non-empty string or array" api-throw-err
    then
    cnt FB-MAX-STOPS > if
      400 s" bad_request" s" too many stop strings (max 8)" api-throw-err
    then
    cnt 0 ?do
      sn i jn-child to c2
      c2 jn-type@ JN-T-STR <> if
        400 s" bad_request" s" stop entries must be strings" api-throw-err
      then
      c2 jn-str$ to su to sa
      su valid-stop-length? 0= if
        400 s" bad_request" s" stop strings must be 1..64 bytes" api-throw-err
      then
      sa gq-stop-a i cells + !
      su gq-stop-n i cells + !
      su gq-max-stop-len @ > if su gq-max-stop-len ! then
    loop
    cnt gq-nstops !
    exit
  then
  sn jn-type@ JN-T-STR = if
    sn jn-str$ to su to sa
    su valid-stop-length? 0= if
      400 s" bad_request" s" stop strings must be 1..64 bytes" api-throw-err
    then
    sa gq-stop-a !
    su gq-stop-n !
    1 gq-nstops !
    su gq-max-stop-len !
    exit
  then
  400 s" bad_request" s" stop must be a string or array of strings" api-throw-err ;

\ one message: role + content (string, text-only array, null, or missing)
: api-add-msg ( m -- )
  { m | ra rn role cn item typ ta tn txt txa txn cta ctn rz cnt }
  m s" role" jn-find { rnode }
  rnode jn-absent? if
    400 s" bad_request" s" message role must be a string" api-throw-err
  then
  rnode jn-type@ JN-T-STR <> if
    400 s" bad_request" s" message role must be a string" api-throw-err
  then
  rnode jn-str$ to rn to ra
  3 to role                 \ invalid sentinel
  ra rn s" system" str= if 2 to role then
  ra rn s" developer" str= if 2 to role then
  ra rn s" user" str= if 0 to role then
  ra rn s" assistant" str= if 1 to role then
  role 3 = if
    400 s" unsupported_role" s" unsupported message role" api-throw-err
  then
  \ assistant reasoning-content history is not representable
  role 1 = if
    m s" reasoning" jn-find to rz
    rz jn-absent? 0= if
      400 s" feature_not_supported" s" assistant reasoning contents are not supported" api-throw-err
    then
  then
  m s" content" jn-find to cn
  cn jn-absent? if
    role s" " chat-add
    exit
  then
  cn jn-type@ JN-T-STR = if
    cn jn-str$ to ctn to cta
    role cta ctn chat-add
    exit
  then
  cn jn-type@ JN-T-ARR = if
    qc-content sbuf-reset
    cn jn-count to cnt
    cnt 0 ?do
      cn i jn-child to item
      item jn-type@ JN-T-OBJ <> if
        400 s" bad_request" s" content items must be objects" api-throw-err
      then
      item s" type" jn-find to typ
      typ jn-absent? 0= if
        typ jn-type@ JN-T-STR <> if
          400 s" content_type_unsupported" s" multimodal content is not supported (text only)" api-throw-err
        then
        typ jn-str$ to tn to ta
        ta tn s" text" str= 0= if
          400 s" content_type_unsupported" s" multimodal content is not supported (text only)" api-throw-err
        then
      then
      item s" text" jn-find to txt
      txt jn-absent? if
        400 s" content_type_unsupported" s" multimodal content is not supported (text only)" api-throw-err
      then
      txt jn-type@ JN-T-STR <> if
        400 s" bad_request" s" text content item must be a string" api-throw-err
      then
      txt jn-str$ to txn to txa
      txa txn qc-add-content
    loop
    role qc-content sbuf-a@ qc-content sbuf-len@ chat-add
    exit
  then
  400 s" bad_request" s" message content must be a string or text items" api-throw-err ;

: api-msgs-chat ( msgs -- )
  { msgs | cnt m }
  msgs jn-count to cnt
  cnt 0= if
    400 s" bad_request" s" messages must not be empty" api-throw-err
  then
  cnt 0 ?do
    msgs i jn-child to m
    m jn-type@ JN-T-OBJ <> if
      400 s" bad_request" s" each message must be an object" api-throw-err
    then
    m api-add-msg
  loop ;


: api-uptime-s ( -- n )
  utime drop cfg-start-us @ - 1000000 / ;

: api-backend-name$ ( -- a u )
  fb-config @ 3 = if s" metal-experimental-hybrid" exit then
  fb-execution-kind
  dup 2 = if drop s" native" exit then
  dup 1 = if drop s" native" exit then
  0= if s" portable" exit then
  s" unknown" ;

: api-health ( fd -- ok? )
  { fd | ba bu }
  json-begin
  json-begin-obj
  s" status" json-key
  fb-loaded? if s" ok" json-put-str else s" degraded" json-put-str then
  s" ready" json-key fb-loaded? json-put-bool
  s" model" json-key
  json-begin-obj
  s" id" json-key cfg-alias cfg-alias-len @ json-put-str
  s" config" json-key fb-model-config$ json-put-str
  s" architecture" json-key fb-model-architecture$ json-put-str
  s" name" json-key fb-model-name$ json-put-str
  s" support_class" json-key fb-support-class$ json-put-str
  s" quant" json-key fb-model-quant$ json-put-str
  s" limitations" json-key fb-model-limitations$ json-put-str
  s" params" json-key fb-model-params s>d json-put-int
  s" workers" json-key fb-worker-count s>d json-put-int
  s" batch_size" json-key fb-batch-size s>d json-put-int
  s" state_reuse" json-key fb-state-reuse? json-put-bool
  s" context" json-key
  json-begin-obj
  s" model_metadata" json-key fb-model-context s>d json-put-int
  s" allocated_capacity" json-key fb-context-capacity s>d json-put-int
  s" max_supported" json-key fb-max-context s>d json-put-int
  s" used" json-key fb-context-used s>d json-put-int
  json-end
  s" backend" json-key fb-profile$ json-put-str
  s" execution" json-key api-backend-name$ json-put-str
  s" strict" json-key cfg-strict @ s>d json-put-int
  s" gemm" json-key api-gemm-name$ json-put-str
  s" elem" json-key api-elem-name$ json-put-str
  s" metal_kernel" json-key fb-gpu-kernel$ json-put-str
  s" metal_q8_decode" json-key fb-gpu-q8-decode$ json-put-str
  s" metal_q8_gemm" json-key fb-gpu-q8-gemm$ json-put-str
  s" metal_bf16_kernel" json-key fb-gpu-bf16-kernel$ json-put-str
  s" metal_rec_kernel" json-key fb-gpu-rec-kernel$ json-put-str
  s" metal_vsum" json-key fb-gpu-vsum$ json-put-str
  s" metal_vsum_selector" json-key fb-gpu-vsum-selector$ json-put-str
  s" chat_serializer" json-key chat-active-id json-put-str
  s" engine_bytes" json-key fb-model-bytes s>d json-put-int
  json-end
  s" server" json-key
  json-begin-obj
  s" uptime_s" json-key api-uptime-s s>d json-put-int
  s" address" json-key cfg-host cfg-host-len @ json-put-str
  s" port" json-key cfg-port @ s>d json-put-int
  json-end
  json-end
  json-finish to bu to ba
  fd 200 s" OK" s" application/json" ba bu http-respond ;

: api-models ( fd -- ok? )
  { fd | ba bu created }
  gq-now-seconds to created
  fb-loaded? 0= if
    fd 503 s" no model loaded" s" model_unavailable" api-respond-error
    exit
  then
  json-begin
  json-begin-obj
  s" object" json-key s" list" json-put-str
  s" data" json-key
  json-begin-arr
  json-begin-obj
  s" id" json-key cfg-alias cfg-alias-len @ json-put-str
  s" object" json-key s" model" json-put-str
  s" created" json-key created s>d json-put-int
  s" owned_by" json-key s" FORTHBrain" json-put-str
  s" config" json-key fb-model-config$ json-put-str
  s" support_class" json-key fb-support-class$ json-put-str
  s" limitations" json-key fb-model-limitations$ json-put-str
  json-end
  json-end
  json-end
  json-finish to bu to ba
  fd 200 s" OK" s" application/json" ba bu http-respond ;

\ ---------------------------------------------------------------------------
\ Environment and command-line configuration
\ ---------------------------------------------------------------------------


: cfg-env-str ( key-a key-u buf max var-len -- )
  { ka ku buf max vl | v vn }
  ka ku getenv dup 0= if 2drop exit then
  to vn to v
  vn max > if exit then
  v buf vn move
  vn vl ! ;

: cfg-env-str-eq ( key-a key-u want-a want-u -- flag )
  { ka ku wa wu | v vn }
  ka ku getenv dup 0= if 2drop false exit then
  to vn to v
  v vn wa wu str= ;

: cfg-env-int ( key-a key-u var -- )
  { ka ku var | v vn rem-a rem-n }
  ka ku getenv dup 0= if 2drop exit then
  to vn to v
  0 0 v vn >number to rem-n to rem-a
  rem-n 0<> if 2drop exit then
  d>s var ! ;

: cfg-env-fvar ( key-a key-u fvar -- )
  { ka ku fv | v vn }
  ka ku getenv dup 0= if 2drop exit then
  to vn to v
  v vn >float 0= if exit then
  fv f! ;

: cfg-env-on? ( key-a key-u -- flag )
  { ka ku }
  ka ku s" 1" cfg-env-str-eq ka ku s" on" cfg-env-str-eq or ;

: cfg-env-off? ( key-a key-u -- flag )
  { ka ku }
  ka ku s" 0" cfg-env-str-eq ka ku s" off" cfg-env-str-eq or ;

: cfg-set-seed ( a u -- ) ( F: -- )
  decimal-cell? 0= if drop s" server: expected signed 64-bit seed" exception throw then
  dup cfg-seed ! -1 <> cfg-seed-set ! ;
: cfg-env-seed ( key-a key-u -- )
  getenv dup if cfg-set-seed else 2drop then ;

: cfg-set-stop ( a u -- )
  { a u | n }
  u valid-stop-length? 0= if s" server: stop strings must be 1..64 bytes" exception throw then
  cfg-stop-count @ FB-MAX-STOPS >= if
    s" server: too many stop strings (max 8)" exception throw
  then
  cfg-stop-count @ to n
  a cfg-stop-buf n FB-MAX-STOP-LEN * + u move
  u cfg-stop-lens n cells + !
  cfg-stop-count @ 1+ cfg-stop-count ! ;

: cfg-parse-env ( -- )
  s" FORTHBRAIN_MODEL" cfg-model 512 cfg-model-len cfg-env-str
  s" FORTHBRAIN_ALIAS" cfg-alias 128 cfg-alias-len cfg-env-str
  s" FORTHBRAIN_HOST" cfg-host 64 cfg-host-len cfg-env-str
  s" FORTHBRAIN_PORT" cfg-port cfg-env-int
  s" FORTHBRAIN_CONTEXT" cfg-context cfg-env-int
  s" FORTHBRAIN_WORKERS" cfg-workers cfg-env-int
  s" FORTHBRAIN_BATCH_SIZE" cfg-batch cfg-env-int
  s" FORTHBRAIN_MAX_TOKENS" cfg-max-tokens cfg-env-int
  s" FORTHBRAIN_MAX_BODY_BYTES" cfg-body-limit cfg-env-int
  s" FORTHBRAIN_REQUEST_TIMEOUT" cfg-timeout-ms cfg-env-int
  s" FORTHBRAIN_BACKLOG" cfg-backlog cfg-env-int
  s" FORTHBRAIN_TEMPERATURE" cfg-temp cfg-env-fvar
  s" FORTHBRAIN_TOP_K" cfg-topk cfg-env-int
  s" FORTHBRAIN_TOP_P" cfg-topp cfg-env-fvar
  s" FORTHBRAIN_SEED" cfg-env-seed
  s" FORTHBRAIN_BACKEND" s" portable" cfg-env-str-eq if
    1 cfg-backend !
  then
  s" FORTHBRAIN_BACKEND" s" native" cfg-env-str-eq if
    2 cfg-backend !
  then
  s" FORTHBRAIN_BACKEND" s" metal" cfg-env-str-eq if
    3 cfg-backend !
  then
  s" FORTHBRAIN_PROFILE" s" reference" cfg-env-str-eq if
    1 cfg-profile !
  then
  s" FORTHBRAIN_STRICT" s" 1" cfg-env-str-eq if 1 cfg-strict ! then
  s" FORTHBRAIN_GEMM" getenv dup 0> if
    2dup s" r002" str= if
      2drop 1 cfg-gemm !
    else
      2dup s" incumbent" str= if
        2drop 0 cfg-gemm !
      else
        2drop s" server: invalid FORTHBRAIN_GEMM (incumbent|r002)" exception throw
      then
    then
  else
    2drop
  then
  s" FORTHBRAIN_ELEM" getenv dup 0> if
    2dup s" native" str= if
      2drop 1 cfg-elem !
    else
      2dup s" incumbent" str= if
        2drop 0 cfg-elem !
      else
        2drop s" server: invalid FORTHBRAIN_ELEM (incumbent|native)" exception throw
      then
    then
  else
    2drop
  then
  s" FORTHBRAIN_STATE_REUSE" cfg-env-off? if 0 cfg-reuse ! then
  s" FORTHBRAIN_THINKING" cfg-env-on? if 1 cfg-thinking ! then
  s" FORTHBRAIN_THINKING" cfg-env-off? if 0 cfg-thinking ! then
  s" FORTHBRAIN_EFFORT" s" xhigh" cfg-env-str-eq if 0 cfg-effort ! then
  s" FORTHBRAIN_EFFORT" s" medium" cfg-env-str-eq if 1 cfg-effort ! then
  s" FORTHBRAIN_EFFORT" s" low" cfg-env-str-eq if 2 cfg-effort ! then
  s" FORTHBRAIN_PRESERVE" cfg-env-on? if 1 cfg-preserve ! then
  s" FORTHBRAIN_PRESERVE" cfg-env-off? if 0 cfg-preserve ! then
  s" FORTHBRAIN_LOG_STATS" cfg-env-on? if 1 cfg-log-stats ! then
  s" FORTHBRAIN_LOG_STATS" cfg-env-off? if 0 cfg-log-stats ! then
  s" FORTHBRAIN_CHAT_SERIALIZER" cfg-serializer 64 cfg-serializer-len cfg-env-str
  s" FORTHBRAIN_METAL_GRAPH" getenv dup 0> if
    cfg-graph-canonical cfg-store-graph-string
  else 2drop then
  s" FORTHBRAIN_METAL_VSUM" getenv dup 0> if
    cfg-vsum-canonical cfg-store-vsum-string
  else 2drop then ;

\ -- arguments ---------------------------------------------------------------

Variable cfg-arg-pushed-a
Variable cfg-arg-pushed-n
Variable cfg-arg-pushed?

: cfg-arg-unget ( a u -- )
  cfg-arg-pushed-n !  cfg-arg-pushed-a !
  1 cfg-arg-pushed? ! ;

: cfg-arg-value ( -- a u | throws )
  { | v vn }
  next-arg dup 0= if
    2drop
    s" server: missing option value" exception throw
  then
  to vn to v
  v vn ;

: cfg-arg-int ( var -- )
  { var | v vn rem-a rem-n }
  cfg-arg-value to vn to v
  0 0 v vn >number to rem-n to rem-a
  rem-n 0<> if
    2drop
    s" server: expected an integer option value" exception throw
  then
  d>s var ! ;

: cfg-arg-fvar ( fvar -- )
  { fv | v vn }
  cfg-arg-value to vn to v
  v vn >float 0= if
    s" server: expected a numeric option value" exception throw
  then
  fv f! ;

: cfg-arg-name ( a u -- )
  { a u | v vn rem-a rem-n }
  a u s" --model" str= if
    cfg-arg-value to vn to v
    vn 512 > if s" server: model path too long" exception throw then
    v cfg-model vn move vn cfg-model-len ! exit
  then
  a u s" --alias" str= if
    cfg-arg-value to vn to v
    vn 128 > if s" server: alias too long" exception throw then
    v cfg-alias vn move vn cfg-alias-len ! exit
  then
  a u s" --host" str= if
    cfg-arg-value to vn to v
    vn 64 > if s" server: host too long" exception throw then
    v cfg-host vn move vn cfg-host-len ! exit
  then
  a u s" --port" str= if cfg-port cfg-arg-int exit then
  a u s" --context" str= if cfg-context cfg-arg-int exit then
  a u s" --workers" str= if cfg-workers cfg-arg-int exit then
  a u s" --batch" str= if
    cfg-arg-value { ba bu }
    ba bu s" seq" str= if 1 cfg-batch ! exit then
    ba bu s" sequential" str= if 1 cfg-batch ! exit then
    0 0 ba bu >number to rem-n to rem-a
    rem-n 0<> if
      2drop
      s" server: invalid batch size" exception throw
    then
    d>s cfg-batch ! exit
  then
  a u s" --backend" str= if
    cfg-arg-value to vn to v
    v vn s" auto" str= if 0 cfg-backend ! exit then
    v vn s" portable" str= if 1 cfg-backend ! exit then
    v vn s" native" str= if 2 cfg-backend ! exit then
    v vn s" metal" str= if 3 cfg-backend ! exit then
    s" server: invalid backend (auto|portable|native|metal)" exception throw
  then
  a u s" --profile" str= if
    cfg-arg-value to vn to v
    v vn s" precision" str= if 0 cfg-profile ! exit then
    v vn s" reference" str= if 1 cfg-profile ! exit then
    s" server: invalid profile (precision|reference)" exception throw
  then
  a u s" --strict" str= if
    \ optional numeric value; trailing bare --strict defaults to 1, and a
    \ non-numeric next argument is pushed back
    next-arg dup 0= if
      2drop 1 cfg-strict ! exit
    then
    to vn to v
    0 0 v vn >number to rem-n to rem-a
    rem-n 0<> if
      2drop
      1 cfg-strict !      \ bare --strict means single-worker strict
      v vn cfg-arg-unget
    else
      d>s cfg-strict !
    then
    exit
  then
  a u s" --gemm" str= if
    cfg-arg-value to vn to v
    v vn s" incumbent" str= if 0 cfg-gemm ! exit then
    v vn s" r002" str= if 1 cfg-gemm ! exit then
    s" server: invalid gemm (incumbent|r002)" exception throw
  then
  a u s" --elem" str= if
    cfg-arg-value to vn to v
    v vn s" incumbent" str= if 0 cfg-elem ! exit then
    v vn s" native" str= if 1 cfg-elem ! exit then
    s" server: invalid elem (incumbent|native)" exception throw
  then
  a u s" --graph" str= if
    cfg-arg-value cfg-graph-canonical cfg-store-graph-string exit
  then
  a u s" --vsum" str= if
    cfg-arg-value cfg-vsum-canonical cfg-store-vsum-string exit
  then
  a u s" --reuse" str= if
    cfg-arg-value to vn to v
    v vn s" on" str= if 1 cfg-reuse ! exit then
    v vn s" off" str= if 0 cfg-reuse ! exit then
    s" server: invalid reuse value (on|off)" exception throw
  then
  a u s" --temperature" str= if cfg-temp cfg-arg-fvar exit then
  a u s" --top-k" str= if cfg-topk cfg-arg-int exit then
  a u s" --top-p" str= if cfg-topp cfg-arg-fvar exit then
  a u s" --seed" str= if cfg-arg-value cfg-set-seed exit then
  a u s" --max-tokens" str= if cfg-max-tokens cfg-arg-int exit then
  a u s" --stop" str= if cfg-arg-value cfg-set-stop exit then
  a u s" --thinking" str= if
    cfg-arg-value { ta tu }
    ta tu s" on" str= if 1 cfg-thinking ! exit then
    ta tu s" off" str= if 0 cfg-thinking ! exit then
    s" server: invalid thinking value (on|off)" exception throw
  then
  a u s" --effort" str= if
    cfg-arg-value { ea eu }
    ea eu s" xhigh" str= if 0 cfg-effort ! exit then
    ea eu s" medium" str= if 1 cfg-effort ! exit then
    ea eu s" low" str= if 2 cfg-effort ! exit then
    s" server: invalid effort (xhigh|medium|low)" exception throw
  then
  a u s" --preserve" str= if
    cfg-arg-value { pa pu }
    pa pu s" on" str= if 1 cfg-preserve ! exit then
    pa pu s" off" str= if 0 cfg-preserve ! exit then
    s" server: invalid preserve value (on|off)" exception throw
  then
  a u s" --chat-serializer" str= if
    cfg-arg-value { sa su }
    su 64 > if s" server: serializer id too long" exception throw then
    sa cfg-serializer su move su cfg-serializer-len ! exit
  then
  a u s" --log-stats" str= if
    next-arg dup 0= if
      2drop 1 cfg-log-stats ! exit
    then
    to vn to v
    v vn s" on" str= v vn s" 1" str= or if 1 cfg-log-stats ! exit then
    v vn s" off" str= v vn s" 0" str= or if 0 cfg-log-stats ! exit then
    1 cfg-log-stats !
    v vn cfg-arg-unget
    exit
  then
  a u s" --body-limit" str= if cfg-body-limit cfg-arg-int exit then
  a u s" --request-timeout" str= if cfg-timeout-ms cfg-arg-int exit then
  a u s" --backlog" str= if cfg-backlog cfg-arg-int exit then
  a u s" --help" str= if
    s" started with --help; see README" exception throw
  then
  s" server: unknown option" exception throw ;

: cfg-parse-args ( -- )
  0 cfg-arg-pushed? !
  begin
    cfg-arg-pushed? @ if
      0 cfg-arg-pushed? !
      cfg-arg-pushed-a @ cfg-arg-pushed-n @
    else
      next-arg
    then
    dup 0<>
  while
    cfg-arg-name
  repeat
  2drop ;

\ ---------------------------------------------------------------------------
\ Chat completion pipeline
\ ---------------------------------------------------------------------------

\ request-local sampling application (validated values guaranteed by the
\ validation step); the sampler snapshot is restored by the caller
: api-apply-sampling ( -- )
  cp-temp f@ f0< if cfg-temp f@ else cp-temp f@ then { F: eff-temp }
  cp-topk @ 0< if cfg-topk @ else cp-topk @ then { eff-topk }
  cp-topp f@ f0< if cfg-topp f@ else cp-topp f@ then { F: eff-topp }
  eff-temp f0= if
    fb-sampler-greedy
  else
    eff-temp eff-topp eff-topk fb-sampler-prob
  then
  cp-seed-set @ if
    rng-s gq-saved-rng 4 cells move true gq-local-seed !
    cp-seed @ fb-seed
  then ;

: api-finish-reason$ ( -- a u )
  gq-transport-dead @ if s" error" exit then
  gq-stop-requested @ if s" stop" exit then
  fb-stop-reason dup GEN-STOP-MAX = if drop s" length" exit then
  drop s" stop" ;

\ Print a microsecond duration in milliseconds with 1 decimal digit (rounded).
\   Data stack:  ( us -- )
\   FP stack:    ( -- )
: api-print-ms1 ( us -- )
  dup 0<= if drop ." 0.0" exit then
  50 + 100 / { tenths }
  tenths 10 / 0 .r [char] . emit tenths 10 mod 0 .r ;

\ Print a throughput in tokens/sec with 1 decimal digit.
\   Data stack:  ( tokens us -- )
\   FP stack:    ( -- )
: api-print-rate1 ( tokens us -- )
  { toks us | tenths }
  toks 0<= us 0<= or if ." 0.0" exit then
  toks 10000000 * us / to tenths
  tenths 10 / 0 .r [char] . emit tenths 10 mod 0 .r ;

\ Emit one concise per-request summary line when --log-stats is active.
\ Logs only token counts, timings, batch size, and replay metadata (never
\ prompt text, message contents, or character cards).
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: api-log-request-stats ( -- )
  cfg-log-stats @ 0= if exit then
  ." [stats] id=" gq-id gq-id-len @ type
  ."  stream=" cp-stream @ if 1 else 0 then 0 .r
  ."  finish=" gq-transport-dead @ if s" cancelled" else api-finish-reason$ then type
  ."  prompt=" fb-last-prompt-tokens 0 .r
  ."  reused=" fb-last-reused-tokens 0 .r
  ."  new=" fb-last-new-prompt-tokens 0 .r
  ."  batch=" fb-last-effective-batch 0 .r
  ."  prefill_ms=" fb-last-prefill-us api-print-ms1
  ."  prompt_tps=" fb-last-new-prompt-tokens fb-last-prefill-us api-print-rate1
  ."  ttft_ms=" fb-last-ttft-us api-print-ms1
  ."  gen=" fb-last-token-count 0 .r
  ."  gen_tps=" fb-last-token-count fb-last-decode-us api-print-rate1
  ."  decode_tps=" fb-last-token-count 1- 0 max fb-last-decode-us api-print-rate1
  ."  total_ms=" fb-last-total-us api-print-ms1
  ."  replay=" fb-last-replay-reason$ type
  ."  ctx=" fb-context-used 0 .r [char] / emit fb-context-capacity 0 .r
  cfg-backend @ 3 = if
    ."  metal_mode=" fb-gpu-mode$ type
    ."  metal_kernel=" fb-gpu-kernel$ type
    ."  metal_q8_decode=" fb-gpu-q8-decode$ type
    ."  metal_q8_gemm=" fb-gpu-q8-gemm$ type
    ."  metal_q8_decode_calls=" fb-gpu-q8-decode-calls 0 .r
    ."  metal_q8_r2b8_calls=" fb-gpu-q8-r2b8-calls 0 .r
    ."  metal_q8_r4b4_calls=" fb-gpu-q8-r4b4-calls 0 .r
    ."  metal_q8_r4b8_calls=" fb-gpu-q8-r4b8-calls 0 .r
    ."  metal_q8_fallbacks=" fb-gpu-q8-fallbacks 0 .r
    ."  metal_bf16_kernel=" fb-gpu-bf16-kernel$ type
    ."  metal_bf16_a7_calls=" fb-gpu-bf16-a7-calls 0 .r
    ."  metal_bf16_a7_fallbacks=" fb-gpu-bf16-a7-fallbacks 0 .r
    ."  metal_bf16_l2_rows=" fb-gpu-bf16-l2-rows 0 .r
    ."  metal_bf16_l3_rows=" fb-gpu-bf16-l3-rows 0 .r
    ."  metal_bf16_req_l2_rows=" fb-last-gpu-bf16-l2-rows 0 .r
    ."  metal_bf16_req_l3_rows=" fb-last-gpu-bf16-l3-rows 0 .r
    ."  metal_rec_kernel=" fb-gpu-rec-kernel$ type
    ."  metal_rec_gate_opt_calls=" fb-gpu-rec-gate-opt-calls 0 .r
    ."  metal_rec_gate_host_fallbacks=" fb-gpu-rec-gate-host-fallbacks 0 .r
    ."  metal_rec_gate_req_total=" fb-last-gpu-rec-gate-total 0 .r
    ."  metal_rec_gate_req_fallback=" fb-last-gpu-rec-gate-fallback 0 .r
    ."  metal_rec_gate_req_guard=" fb-last-gpu-rec-gate-guard 0 .r
    ."  metal_rec_gate_req_cert=" fb-last-gpu-rec-gate-cert 0 .r
    ."  metal_rec_sig_opt_calls=" fb-gpu-rec-sig-opt-calls 0 .r
    ."  metal_rec_sig_req_total=" fb-last-gpu-rec-sig-total 0 .r
    ."  metal_rec_sig_req_fallback=" fb-last-gpu-rec-sig-fallback 0 .r
    ."  metal_vsum=" fb-gpu-vsum$ type
    ."  metal_vsum_selector=" fb-gpu-vsum-selector$ type
    ."  batch_fb=" fb-last-batch-fallback$ type
    ."  gpu_req_q8_calls=" fb-last-gpu-projection-calls 0 .r
    ."  gpu_req_gemm=" fb-last-gpu-gemm-calls 0 .r
    ."  gpu_req_gemv=" fb-last-gpu-gemv-calls 0 .r
    ."  gpu_req_tok_proj=" fb-last-gpu-token-projections 0 .r
    ."  gpu_req_dispatches=" fb-last-gpu-dispatches 0 .r
    ."  gpu_req_cmd_buffers=" fb-last-gpu-cmd-buffers 0 .r
    ."  gpu_req_sync_waits=" fb-last-gpu-sync-waits 0 .r
    ."  gpu_req_exec_ms=" fb-last-gpu-execution-us api-print-ms1
    ."  gpu_req_wait_ms=" fb-last-gpu-wait-us api-print-ms1
    ."  gpu_total_q8_calls=" fb-gpu-projection-calls 0 .r
    ."  gpu_gemm=" fb-gpu-gemm-calls 0 .r
    ."  gpu_gemv=" fb-gpu-gemv-calls 0 .r
    ."  gpu_tok_proj=" fb-gpu-token-projections 0 .r
    ."  gpu_dispatches=" fb-gpu-dispatches 0 .r
    ."  gpu_cmd_buffers=" fb-gpu-cmd-buffers 0 .r
    ."  gpu_sync_waits=" fb-gpu-sync-waits 0 .r
    ."  cpu_total_q8_fallbacks=" fb-cpu-q8-projection-calls 0 .r
    ."  gpu_total_exec_ms=" fb-gpu-execution-us api-print-ms1
    ."  gpu_total_command_ms=" fb-gpu-command-us api-print-ms1
    ."  gpu_total_submit_ms=" fb-gpu-submission-us api-print-ms1
    ."  gpu_total_wait_ms=" fb-gpu-wait-us api-print-ms1
    ."  effective_graph=" fb-gpu-graph-mode$ type
    ."  g4_attn_blocks=" fb-g4-attn-blocks 0 .r
    ."  g4_attn_fallbacks=" fb-g4-attn-fallbacks 0 .r
    ."  g4_kv_writes=" s" mt4-kv-writes" find-name ?dup if name>interpret execute @ else 0 then 0 .r
    ."  g4_kv_alloc_b=" fb-g4-kv-allocated-bytes 0 .r
    ."  g4_kv_populated_b=" fb-g4-kv-populated-bytes 0 .r
    ."  g4_kv_up_bytes=" fb-g4-kv-upload-bytes 0 .r
    ."  g4_kv_down_bytes=" fb-g4-kv-download-bytes 0 .r
  then cr
  stdout flush-file drop ;

\ tail flush for streaming: deliver the unflushed window (stop-trimmed)
: gq-flush-tail ( -- )
  gq-stream @ gq-transport-dead @ 0= and if
    gq-out sbuf-len@ { olen | fl fa fn stream-ok }
    gq-stop-requested @ if
      gq-stop-at @ olen min to olen
    then
    olen gq-flushed @ > if
      gq-out sbuf-a@ gq-flushed @ + olen gq-flushed @ - to fn to fa
      fa fn gq-sse-delta to stream-ok
      stream-ok 0= if 1 gq-transport-dead ! else olen gq-flushed ! then
    then
  then ;

: gq-sse-role ( fd -- ok? )
  { fd | ba bu }
  json-begin
  json-begin-obj
  s" id" json-key gq-id gq-id-len @ json-put-str
  s" object" json-key s" chat.completion.chunk" json-put-str
  s" created" json-key gq-created @ s>d json-put-int
  s" model" json-key cfg-alias cfg-alias-len @ json-put-str
  s" choices" json-key
  json-begin-arr
  json-begin-obj
  s" index" json-key 0 s>d json-put-int
  s" delta" json-key
  json-begin-obj
  s" role" json-key s" assistant" json-put-str
  json-end
  s" finish_reason" json-key json-put-null
  json-end
  json-end
  json-end
  json-finish to bu to ba
  fd ba bu sse-data ;

: gq-put-usage-obj ( -- )
  s" usage" json-key
  json-begin-obj
  s" prompt_tokens" json-key fb-last-prompt-tokens s>d json-put-int
  s" completion_tokens" json-key fb-last-token-count s>d json-put-int
  s" total_tokens" json-key
  fb-last-prompt-tokens fb-last-token-count + s>d json-put-int
  s" prompt_tokens_details" json-key
  json-begin-obj
  s" cached_tokens" json-key fb-last-reused-tokens s>d json-put-int
  json-end
  json-end ;

\ Emit optional FORTHBrain reuse & timing diagnostics (`"x_fb": {...}`).
\ Ignored by ordinary OpenAI-compatible clients; emitted on non-streaming JSON
\ responses and on streaming usage chunks (`stream_options.include_usage`).
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: gq-put-xfb-obj ( -- )
  s" x_fb" json-key
  json-begin-obj
  s" replayed" json-key fb-last-full-replay? json-put-bool
  s" replay_reason" json-key fb-last-replay-reason$ json-put-str
  s" reused_tokens" json-key fb-last-reused-tokens s>d json-put-int
  s" new_prompt_tokens" json-key fb-last-new-prompt-tokens s>d json-put-int
  s" context_used" json-key fb-context-used s>d json-put-int
  s" prefill_us" json-key fb-last-prefill-us s>d json-put-int
  s" decode_us" json-key fb-last-decode-us s>d json-put-int
  s" ttft_us" json-key fb-last-ttft-us s>d json-put-int
  s" total_us" json-key fb-last-total-us s>d json-put-int
  s" exec" json-key api-backend-name$ json-put-str
  s" workers" json-key fb-worker-count s>d json-put-int
  s" batch_effective" json-key fb-last-effective-batch s>d json-put-int
  cfg-backend @ 3 = if
    s" metal_mode" json-key fb-gpu-mode$ json-put-str
    s" metal_kernel" json-key fb-gpu-kernel$ json-put-str
    s" metal_q8_decode" json-key fb-gpu-q8-decode$ json-put-str
    s" metal_q8_gemm" json-key fb-gpu-q8-gemm$ json-put-str
    s" gpu_q8_decode_calls" json-key fb-gpu-q8-decode-calls s>d json-put-int
    s" gpu_q8_r2b8_calls" json-key fb-gpu-q8-r2b8-calls s>d json-put-int
    s" gpu_q8_r4b4_calls" json-key fb-gpu-q8-r4b4-calls s>d json-put-int
    s" gpu_q8_r4b8_calls" json-key fb-gpu-q8-r4b8-calls s>d json-put-int
    s" gpu_q8_fallbacks" json-key fb-gpu-q8-fallbacks s>d json-put-int
    s" metal_bf16_kernel" json-key fb-gpu-bf16-kernel$ json-put-str
    s" gpu_bf16_a7_calls" json-key fb-gpu-bf16-a7-calls s>d json-put-int
    s" gpu_bf16_a7_fallbacks" json-key fb-gpu-bf16-a7-fallbacks s>d json-put-int
    s" gpu_bf16_l2_rows" json-key fb-gpu-bf16-l2-rows s>d json-put-int
    s" gpu_bf16_l3_rows" json-key fb-gpu-bf16-l3-rows s>d json-put-int
    s" gpu_bf16_req_l2_rows" json-key fb-last-gpu-bf16-l2-rows s>d json-put-int
    s" gpu_bf16_req_l3_rows" json-key fb-last-gpu-bf16-l3-rows s>d json-put-int
    s" metal_rec_kernel" json-key fb-gpu-rec-kernel$ json-put-str
    s" gpu_rec_gate_opt_calls" json-key fb-gpu-rec-gate-opt-calls s>d json-put-int
    s" gpu_rec_gate_host_fallbacks" json-key fb-gpu-rec-gate-host-fallbacks s>d json-put-int
    s" gpu_rec_gate_req_total" json-key fb-last-gpu-rec-gate-total s>d json-put-int
    s" gpu_rec_gate_req_fallback" json-key fb-last-gpu-rec-gate-fallback s>d json-put-int
    s" gpu_rec_gate_req_guard" json-key fb-last-gpu-rec-gate-guard s>d json-put-int
    s" gpu_rec_gate_req_cert" json-key fb-last-gpu-rec-gate-cert s>d json-put-int
    s" gpu_rec_sig_opt_calls" json-key fb-gpu-rec-sig-opt-calls s>d json-put-int
    s" gpu_rec_sig_req_total" json-key fb-last-gpu-rec-sig-total s>d json-put-int
    s" gpu_rec_sig_req_fallback" json-key fb-last-gpu-rec-sig-fallback s>d json-put-int
    s" metal_vsum" json-key fb-gpu-vsum$ json-put-str
    s" metal_vsum_selector" json-key fb-gpu-vsum-selector$ json-put-str
    s" effective_graph" json-key fb-gpu-graph-mode$ json-put-str
    s" g4_vsum_opt_calls" json-key fb-g4-vsum-opt-calls s>d json-put-int
    s" g4_vsum_inc_calls" json-key fb-g4-vsum-inc-calls s>d json-put-int
    s" g4_vsum_fallbacks" json-key fb-g4-vsum-fallbacks s>d json-put-int
    s" g4_attn_blocks" json-key fb-g4-attn-blocks s>d json-put-int
    s" g4_attn_fallbacks" json-key fb-g4-attn-fallbacks s>d json-put-int
    s" g4_kv_allocated_bytes" json-key fb-g4-kv-allocated-bytes s>d json-put-int
    s" g4_kv_populated_bytes" json-key fb-g4-kv-populated-bytes s>d json-put-int
    s" g4_kv_upload_bytes" json-key fb-g4-kv-upload-bytes s>d json-put-int
    s" g4_kv_download_bytes" json-key fb-g4-kv-download-bytes s>d json-put-int
    s" gpu_projections" json-key fb-last-gpu-projection-calls s>d json-put-int
    s" gpu_gemm_calls" json-key fb-last-gpu-gemm-calls s>d json-put-int
    s" gpu_gemv_calls" json-key fb-last-gpu-gemv-calls s>d json-put-int
    s" gpu_token_projections" json-key fb-last-gpu-token-projections s>d json-put-int
    s" gpu_dispatches" json-key fb-last-gpu-dispatches s>d json-put-int
    s" gpu_cmd_buffers" json-key fb-last-gpu-cmd-buffers s>d json-put-int
    s" gpu_sync_waits" json-key fb-last-gpu-sync-waits s>d json-put-int
    s" gpu_execution_us" json-key fb-last-gpu-execution-us s>d json-put-int
    s" gpu_wait_us" json-key fb-last-gpu-wait-us s>d json-put-int
  then
  json-end ;

: gq-sse-usage-chunk ( fd -- ok? )
  { fd | ba bu }
  json-begin
  json-begin-obj
  s" id" json-key gq-id gq-id-len @ json-put-str
  s" object" json-key s" chat.completion.chunk" json-put-str
  s" created" json-key gq-created @ s>d json-put-int
  s" model" json-key cfg-alias cfg-alias-len @ json-put-str
  s" choices" json-key json-begin-arr json-end
  gq-put-usage-obj
  gq-put-xfb-obj
  json-end
  json-finish to bu to ba
  fd ba bu sse-data ;

\ Emit a terminal SSE error event + [DONE] when a failure occurs after SSE
\ headers have already been written to the client socket.
\   Data stack:  ( fd msg-a msg-u code-a code-u -- ok? )
\   FP stack:    ( -- )
: gq-sse-error ( fd msg-a msg-u code-a code-u -- ok? )
  { fd ma mu ca cu | ba bu ok1 }
  json-begin
  json-begin-obj
  s" error" json-key
  json-begin-obj
  s" message" json-key ma mu json-put-str
  s" type" json-key s" server_error" json-put-str
  s" param" json-key json-put-null
  s" code" json-key ca cu json-put-str
  json-end
  json-end
  json-finish to bu to ba
  fd ba bu sse-data to ok1
  ok1 if fd sse-done else false then ;

: gq-respond-json ( fd -- ok? )
  { fd | ba bu olen }
  json-begin
  json-begin-obj
  s" id" json-key gq-id gq-id-len @ json-put-str
  s" object" json-key s" chat.completion" json-put-str
  s" created" json-key gq-created @ s>d json-put-int
  s" model" json-key cfg-alias cfg-alias-len @ json-put-str
  s" choices" json-key
  json-begin-arr
  json-begin-obj
  s" index" json-key 0 s>d json-put-int
  s" message" json-key
  json-begin-obj
  s" role" json-key s" assistant" json-put-str
  \ content: emitted bytes, stop-trimmed
  gq-out sbuf-len@ to olen
  gq-stop-requested @ if
    gq-stop-at @ olen min to olen
  then
  s" content" json-key gq-out sbuf-a@ olen json-put-str
  json-end
  s" finish_reason" json-key api-finish-reason$ json-put-str
  json-end
  json-end
  gq-put-usage-obj
  \ FORTHBrain extension info (documented; ignored by ordinary clients)
  gq-put-xfb-obj
  json-end
  json-finish to bu to ba
  fd 200 s" OK" s" application/json" ba bu http-respond ;


: sse-head ( sfd -- ok? )
  { sfd | stream-ok }
  true to stream-ok
  stream-ok if sfd s" HTTP/1.1 200 OK" fd-write-all to stream-ok then
  stream-ok if sfd s\" \r\nContent-Type: text/event-stream" fd-write-all to stream-ok then
  stream-ok if sfd s\" \r\nCache-Control: no-cache" fd-write-all to stream-ok then
  stream-ok if sfd s\" \r\nAccess-Control-Allow-Origin: *" fd-write-all to stream-ok then
  stream-ok if sfd s\" \r\nConnection: close\r\n\r\n" fd-write-all to stream-ok then
  stream-ok ;

: api-apply-default-stops ( -- )
  0 gq-nstops !
  0 gq-max-stop-len !
  cfg-stop-count @ 0> if
    cfg-stop-count @ gq-nstops !
    cfg-stop-count @ 0 ?do
      cfg-stop-buf i FB-MAX-STOP-LEN * + gq-stop-a i cells + !
      cfg-stop-lens i cells + @ dup gq-stop-n i cells + !
      dup gq-max-stop-len @ > if gq-max-stop-len ! else drop then
    loop
  then ;

\ Reject a unit-neutral penalty field if present with a value != 1.0.
\   Data stack:  ( root key-a key-u msg-a msg-u -- )
\   FP stack:    ( -- )
\   Exceptions:  Throws 400 feature_not_supported via api-throw-err.
: api-require-unit ( root key-a key-u msg-a msg-u -- )
  { rnode ka ku ma mu | fnode }
  rnode ka ku jn-find to fnode
  fnode jn-absent? 0= if
    fnode jn-double 1e f- fabs 1e-9 f> if
      400 s" feature_not_supported" ma mu api-throw-err
    then
  then ;

: api-chat-impl ( fd root -- )
  { fd root | msgs }
  \ -- model identity
  root s" model" jn-find { mn }
  mn jn-absent? if
    400 s" bad_request" s" missing model field" api-throw-err
  then
  mn jn-type@ JN-T-STR <> if
    400 s" bad_request" s" model field must be a string" api-throw-err
  then
  mn jn-str$ { mda mdu }
  mda mdu cfg-alias cfg-alias-len @ str= 0= if
    404 s" model_not_found" s" requested model is not loaded" api-throw-err
  then
  \ -- explicit feature rejections (no silent reinterpretation)
  root s" tools" jn-find jn-absent? 0= if
    400 s" feature_not_supported" s" tool calling is not supported" api-throw-err
  then
  root s" tool_choice" jn-find jn-absent? 0= if
    400 s" feature_not_supported" s" tool calling is not supported" api-throw-err
  then
  root s" response_format" jn-find { rf }
  rf jn-absent? 0= if
    rf jn-type@ JN-T-OBJ <> if
      400 s" feature_not_supported" s" response_format is not supported (text only)" api-throw-err
    then
    rf s" type" jn-find { rt }
    rt jn-absent? if
      400 s" feature_not_supported" s" response_format is not supported (text only)" api-throw-err
    then
    rt jn-type@ JN-T-STR <> if
      400 s" feature_not_supported" s" response_format is not supported (text only)" api-throw-err
    then
    rt jn-str$ { rta rtn }
    rta rtn s" text" str= 0= if
      400 s" feature_not_supported" s" response_format is not supported (text only)" api-throw-err
    then
  then
  root s" logprobs" api-opt-bool { lb lf }
  lf if lb if
    400 s" feature_not_supported" s" logprobs is not supported" api-throw-err
  then then
  root s" top_logprobs" jn-find jn-absent? 0= if
    400 s" feature_not_supported" s" top_logprobs is not supported" api-throw-err
  then
  root s" n" api-opt-i64 { nl nh nf }
  nf if
    nh 0<> nl 1 <> or if
      400 s" feature_not_supported" s" n != 1 is not supported" api-throw-err
    then
  then
  root s" presence_penalty" jn-find { pp }
  pp jn-absent? 0= if
    pp jn-double fabs 1e-9 f> if
      400 s" feature_not_supported" s" presence_penalty is not supported (0 only)" api-throw-err
    then
  then
  root s" frequency_penalty" jn-find { fp2 }
  fp2 jn-absent? 0= if
    fp2 jn-double fabs 1e-9 f> if
      400 s" feature_not_supported" s" frequency_penalty is not supported (0 only)" api-throw-err
    then
  then
  root s" min_p" jn-find { mp }
  mp jn-absent? 0= if
    mp jn-double fabs 1e-9 f> if
      400 s" feature_not_supported" s" min_p is not supported (0 only)" api-throw-err
    then
  then
  root s" repeat_penalty" s" repeat_penalty is not supported (1.0 only)" api-require-unit
  root s" repetition_penalty" s" repetition_penalty is not supported (1.0 only)" api-require-unit
  root s" logit_bias" jn-find jn-absent? 0= if
    400 s" feature_not_supported" s" logit_bias is not supported" api-throw-err
  then
  \ -- stream / usage reporting
  0 cp-stream !
  root s" stream" api-opt-bool { sb sf }
  sf if sb cp-stream ! then
  0 cp-usage-flag !
  root s" stream_options" jn-find { so }
  so jn-absent? 0= if
    so jn-type@ JN-T-OBJ <> if
      400 s" bad_request" s" stream_options must be an object" api-throw-err
    then
    so s" include_usage" api-opt-bool { ib ibf }
    ibf if ib cp-usage-flag ! then
  then
  \ -- generation limits (request-local; never mutate cfg-max-tokens)
  cfg-max-tokens @ cp-max-tokens !
  root s" max_tokens" api-opt-i64 { m1l m1h m1f }
  root s" max_completion_tokens" api-opt-i64 { m2l m2h m2f }
  m1f m2f and if
    m1h m2h <> m1l m2l <> or if
      400 s" bad_request" s" max_tokens and max_completion_tokens conflict" api-throw-err
    then
  then
  m1f if
    m1h 0<> m1l 0< or if
      400 s" bad_request" s" max_tokens must be non-negative" api-throw-err
    then
    m1l cp-max-tokens !
  else
    m2f if
      m2h 0<> m2l 0< or if
        400 s" bad_request" s" max_completion_tokens must be non-negative" api-throw-err
      then
      m2l cp-max-tokens !
    then
  then
  \ -- sampling parameters
  root s" temperature" jn-find { tn2 }
  tn2 jn-absent? if
    -1e cp-temp f!
  else
    tn2 jn-double
    fdup f-finite? 0= if fdrop
      400 s" bad_request" s" temperature must be finite" api-throw-err
    then
    fdup f0< if fdrop
      400 s" bad_request" s" temperature must be non-negative" api-throw-err
    then
    cp-temp f!
  then
  root s" top_k" api-opt-i64 { kl kh kf }
  kf if
    kh 0<> kl 0< or if
      400 s" bad_request" s" top_k must be non-negative" api-throw-err
    then
    kl cp-topk !
  else
    -1 cp-topk !
  then
  root s" top_p" jn-find { pn }
  pn jn-absent? if
    -1e cp-topp f!
  else
    pn jn-double
    fdup f-finite? 0= if fdrop
      400 s" bad_request" s" top_p must be finite" api-throw-err
    then
    fdup f0<= if fdrop
      400 s" bad_request" s" top_p must be in (0, 1]" api-throw-err
    then
    fdup 1e f> if fdrop
      400 s" bad_request" s" top_p must be in (0, 1]" api-throw-err
    then
    cp-topp f!
  then
  0 cp-seed-set !
  root s" seed" api-opt-i64 { sl sh sf2 }
  sf2 if
    sl -1 <> cp-seed-set !
    sl cp-seed !
  then
  \ -- stops
  root s" stop" jn-find { sn }
  sn jn-absent? if
    api-apply-default-stops
  else
    sn api-stop-parse
  then
  \ -- messages
  root s" messages" jn-find to msgs
  msgs jn-absent? if
    400 s" bad_request" s" messages must be an array" api-throw-err
  then
  msgs jn-type@ JN-T-ARR <> if
    400 s" bad_request" s" messages must be an array" api-throw-err
  then
  chat-init
  api-apply-serializer-settings
  msgs api-msgs-chat
  \ -- serialize + tokenize + capacity
  chat-build-alloc { pbuf plen | ids np }
  pbuf gq-prompt !
  plen 16 + cells allocate throw to ids
  ids gq-ids !
  pbuf plen ids plen 16 + fb-tokenize to np
  pbuf free throw 0 gq-prompt !
  np 0= if
    400 s" bad_request" s" the conversation serializes to zero tokens" api-throw-err
  then
  np fb-context-capacity > if
    400 s" context_length_exceeded"
    s" prompt longer than the engine context capacity" api-throw-err
  then
  \ effective per-turn limit: request value clamped to remaining capacity
  fb-context-capacity np - 1+ 0 max cp-max-tokens @ min cp-max-tokens !
  \ -- request-local sampling (snapshot was taken before catch by caller)
  api-apply-sampling
  \ -- request identity and per-request state
  gq-make-id
  gq-now-seconds gq-created !
  0 gq-stop-requested !
  0 gq-stop-at !
  0 gq-transport-dead !
  0 gq-flushed !
  0 gq-search-from !
  gq-out sbuf-reset
  fd gq-fd !
  cp-stream @ gq-stream !
  \ -- stream? -> SSE head + role introduction
  cp-stream @ if
    1 gq-headers-sent !
    fd sse-head { stream-ok }
    stream-ok 0= if 1 gq-transport-dead ! then
    gq-transport-dead @ 0= if
      fd gq-sse-role to stream-ok
      stream-ok 0= if 1 gq-transport-dead ! then
    then
  then
  \ -- disconnect check before generation (avoid wasted prefill/decode)
  gq-transport-dead @ 0= if
    fd fd-disconnected? if 1 gq-transport-dead ! then
  then
  gq-transport-dead @ if exit then
  \ -- generation (exact-prefix reuse; hooks stream content)
  ids np cp-max-tokens @ fb-generate-tokens-incremental drop
  gq-flush-tail
  api-log-request-stats
  \ a cancelled (transport-dead) rollout is not a completed conversation
  gq-transport-dead @ if fb-invalidate then
  \ -- response
  gq-transport-dead @ if exit then
  cp-stream @ if
    api-finish-reason$ { fa fu }
    fa fu gq-sse-final drop
    cp-usage-flag @ if
      fd gq-sse-usage-chunk drop
    then
    fd sse-done drop
  else
    fd gq-respond-json drop
  then ;


\ One chat request under a guard that always restores the sampler and never
\ replaces an already-started SSE stream with a second HTTP status line.
\   Data stack:  ( fd root -- )
\   FP stack:    ( -- )
\   Cleanup:     Always restores sampler snapshot; invalidates cache if a
\                post-header streaming error leaves partial neural state.
: api-chat-guarded ( fd root -- )
  { fd root | errc ea eu st }
  0 gq-transport-dead !
  0 gq-headers-sent !
  gq-samp-snapshot
  fd root ['] api-chat-impl catch to errc
  \ Free on every exit (including acquisition, tokenizer and transport errors).
  gq-prompt @ ?dup if free drop 0 gq-prompt ! then
  gq-ids @ ?dup if free drop 0 gq-ids ! then
  gq-samp-restore
  errc 0<> if
    2drop \ CATCH restored two stack slots; use the fd local.
    gq-headers-sent @ if
      fb-invalidate
      gq-transport-dead @ 0= if
        errc -4000 = if
          fd api-err-msg api-err-len @
          api-err-code-buf api-err-code-len @ gq-sse-error drop
        else
          errc error$ to eu to ea
          fd ea eu s" engine_error" gq-sse-error drop
        then
      then
    else
      errc -4000 = if
        fd api-err-status @ api-err-msg api-err-len @
        api-err-code-buf api-err-code-len @ api-respond-error drop
      else
        errc error$ to eu to ea
        ea eu api-map-diag to st
        fd st ea eu s" engine_error" api-respond-error drop
      then
    then
  then ;

: api-chat-json ( fd body-a body-u -- )
  { fd ba bu | root errc }
  ba bu json-parse to root
  root jn-type@ JN-T-OBJ <> if
    root json-free
    fd 400 s" bad_request" s" request body must be a JSON object" api-respond-error drop
    exit
  then
  fd root ['] api-chat-guarded catch to errc
  root json-free
  errc 0<> if
    \ uncaught (unexpected) failure: report with the normal mapping
    2drop
    fd errc api-report-error
  then ;

\ ---------------------------------------------------------------------------
\ Router
\ ---------------------------------------------------------------------------

: api-route ( fd hq -- )
  { fd hq | ta tu m1 m2 }
  hq hq-target$ to tu to ta
  hq hq-method$ to m2 to m1
  ta tu s" /health" str= if
    m1 m2 s" GET" str= if
      fd api-health drop
    else
      fd 405 s" method not allowed" s" method_not_allowed" api-respond-error drop
    then
    exit
  then
  ta tu s" /v1/models" str= if
    m1 m2 s" GET" str= if
      fd api-models drop
    else
      fd 405 s" method not allowed" s" method_not_allowed" api-respond-error drop
    then
    exit
  then
  ta tu s" /v1/chat/completions" str= if
    m1 m2 s" POST" str= 0= if
      fd 405 s" method not allowed" s" method_not_allowed" api-respond-error drop
      exit
    then
    hq hq-content-length 0> if
      hq hq-body$ { b1 b2 }
      fd b1 b2 api-chat-json
      exit
    then
    fd 400 s" POST body required" s" bad_request" api-respond-error drop
    exit
  then
  fd 404 s" endpoint not found" s" not_found" api-respond-error drop ;

Variable gq-hq

: api-request ( cfd -- )
  { cfd | hq }
  cfd http-read-request to hq
  hq gq-hq !
  cfd hq api-route ;

\ one connection: read a request, answer, close. Errors during transport
\ parsing also produce machine-readable bodies where possible.
: api-serve ( cfd -- )
  { cfd | errc }
  0 gq-hq !
  cfd gq-fd !
  cfd ['] api-request catch to errc
  errc 0<> if
    drop \ discard restored descriptor slot; cfd owns the integer fd
    cfd errc api-report-error
    cfd fd-drain-brief
  then
  gq-hq @ ?dup if http-req-free 0 gq-hq ! then
  0 gq-fd ! ;

\ ---------------------------------------------------------------------------
\ Startup and shutdown
\ ---------------------------------------------------------------------------

Variable api-lfd

: api-bind ( -- lfd )
  { | lfd }
  cfg-host cfg-host-len @ cfg-port @ fb-server-bind to lfd
  lfd api-lfd !
  lfd cfg-backlog @ fb-server-listen
  lfd ;

: api-close-listen ( -- )
  api-lfd @ ?dup if close drop then
  0 api-lfd ! ;

: api-fill-alias ( -- )
  cfg-alias-len @ 0<> if exit then
  api-default-alias$ { aa an }
  an 128 > if 128 to an then
  an 0> if
    aa cfg-alias an move
    an cfg-alias-len !
  then ;

: api-start ( -- lfd )
  cfg-init
  cfg-parse-env
  cfg-parse-args
  api-fill-alias
  api-verify-config
  cfg-body-limit @ http-max-body !
  cfg-timeout-ms @ http-read-timeout-ms !
  s" chat/catalog.txt" file-status nip 0<> if
    s" server: run from the repository root (chat/catalog.txt required)" exception throw
  then
  api-apply-exec-config
  api-load-model
  fb-loaded? 0= if
    s" server: model did not load" exception throw
  then
  gq-install-hooks
  fb-install-signals
  api-bind ;

: api-banner ( -- )
  ." FORTHBrain OpenAI-compatible inference server" cr
  ."   model: " fb-model-name$ type ."  (" fb-model-config$ type ." )" cr
  ."   support: " fb-support-class$ type cr
  ."   limitations: " fb-model-limitations$ type cr
  ."   model id: " cfg-alias cfg-alias-len @ type cr
  ."   listening: http://" cfg-host cfg-host-len @ type ." :" cfg-port @ . cr
  ."   backend: " api-backend-name$ type
  ."   profile: " fb-profile$ type
  ."   workers: " fb-worker-count .
  ."   batch: " fb-batch-size .
  cfg-backend @ 3 = if
    ."   GPU device: " fb-gpu-device$ type ."   mode: " fb-gpu-mode$ type
    ."   kernel: " fb-gpu-kernel$ type
    ."  q8_decode: " fb-gpu-q8-decode$ type
    ."  q8_gemm: " fb-gpu-q8-gemm$ type
    ."  bf16_kernel: " fb-gpu-bf16-kernel$ type
    ."  rec_kernel: " fb-gpu-rec-kernel$ type
    ."   vsum: " fb-gpu-vsum$ type ."  (" fb-gpu-vsum-selector$ type ." )"
    ."   state reuse: " fb-state-reuse? if ." on" else ." off" then cr
    ."   effective graph: " fb-gpu-graph-mode$ type
    ."   weights=" fb-gpu-weight-mode$ type cr
    ."   Metal scope: Q8_0 projections on GPU for qwen35-0.8b/qwen38-27b (TIER-METAL-FUSED2-EXP, weights="
    fb-gpu-weight-mode$ type
    fb-gpu-graph-mode$ s" attn-full" str= if
      ." ); graph=4 keeps connected residual/RMSNorm/linear recurrent layers AND full attention + persistent KV cache GPU-resident (strict exact)" cr
    else
      fb-gpu-graph-mode$ s" rec-deltanet" str= if
        ." ); graph=3 keeps connected residual/RMSNorm/Conv1D/Gated DeltaNet layers GPU-resident; full attention/KV/final logits on CPU" cr
      else
        ." ); graph=2 keeps connected residual/RMSNorm/FFN layer connections GPU-resident; linear-attention recurrence/full attention/KV on CPU" cr
      then
    then
  then
  cfg-strict @ ?dup if ."   strict: " . then
  cfg-gemm @ 0<> if ."   gemm: " api-gemm-name$ type then
  cfg-elem @ 0<> if ."   elem: " api-elem-name$ type then cr
  cfg-backend @ 0= fb-execution-kind 0= and if
    ."   note: native backend libraries unavailable; running in portable mode (build with: sh bench/build-engine.sh)" cr
  then
  cfg-log-stats @ 0<> if ."   request stats: on" cr then
  ."   context capacity: " fb-context-capacity .
  ."  (max supported: " fb-max-context . ." , model metadata: " fb-model-context . ." )" cr
  ."   engine working set: " fb-model-bytes . ." bytes" cr
  ."  endpoints: GET /health, GET /v1/models, POST /v1/chat/completions" cr
  ."  stop with SIGINT or SIGTERM" cr
  stdout flush-file drop ;

: api-shutdown ( -- )
  fb-loaded? if fb-close then
  qc-content sbuf-free
  gq-out sbuf-free
  api-close-listen
  ." server shutdown complete" cr
  stdout flush-file drop ;

\ the accept loop: serial processing (bounded kernel backlog queues other
\ connections while one request runs); signals land as throws at these
\ boundaries and unwind to the caller of api-run
: api-run ( lfd -- )
  { lfd | cfd errc }
  begin
    lfd fb-accept to cfd
    cfd ['] api-serve catch to errc
    errc ?dup if
      nip \ keep the diagnostic, discard the restored cfd slot
      dup -28 = if drop cfd fd-close -28 throw then
      ." [server] request error (" dup . ." ): " error$ type cr
      stdout flush-file drop
    then
    cfd fd-close
  again ;
