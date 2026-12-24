\ FORTHBrain standalone interactive CLI (Experiment 009B / 009I.3A.1).
\ Optional application layer. It consumes forthbrain.fs and contains no neural
\ inference logic of its own.

require ../../forthbrain.fs
\ Model-independent conversation state and on-demand chat serializers.
require ../../src/chat-session.fs

4096 constant CLI-LINE-CAP
\ Centralized theme, shared command metadata, and coordinate-tracked line editor.
require cli-theme.fs
require cli-registry.fs
require cli-lineedit.fs
Create cli-line CLI-LINE-CAP allot
Variable cli-cmd-a
Variable cli-cmd-n
Variable cli-arg-a
Variable cli-arg-n
Variable cli-msg-len
Variable cli-np
Variable cli-dispatch-a
Variable cli-dispatch-n
\ Static formatter buffer retained for the 009B byte-compatibility test.
\ Interactive turns use chat-build-alloc so history growth is not output-bound.
Create cli-msg 32768 allot
0 Value cli-ids
0 Value cli-last-prompt
Variable cli-id-cap 0 cli-id-cap !
Variable cli-last-np 0 cli-last-np !
0 Value cli-asst
Variable cli-asst-len 0 cli-asst-len !
Variable cli-asst-cap 0 cli-asst-cap !
Create cli-path 512 allot
Variable cli-path-len 0 cli-path-len !
FVariable cli-temp 0.8e cli-temp f!
Variable cli-topk 40 cli-topk !
FVariable cli-topp 0.95e cli-topp f!
Variable cli-seed 12345 cli-seed !
Variable cli-max-tokens 512 cli-max-tokens !
Variable cli-turn-max 0 cli-turn-max !
Variable cli-load-context 2048 cli-load-context !
Variable cli-scan-a
Variable cli-scan-n
Variable cli-trim-ch
Variable cli-forth-exit 0 cli-forth-exit !
Variable cli-stats 0 cli-stats !
\ 010A: qualified strict-parity kernel selection (0 = stock family, 1 = single,
\ N > 1 = strict N-worker pool). Kept in the CLI so ordinary users select the
\ integrated R002 kernels without research-specific Forth knowledge; the
\ engine's /ops command shows the resulting bindings.
Variable cli-strict 0 cli-strict !
Variable cli-gemm 0 cli-gemm !
Variable cli-elem 0 cli-elem !
Variable cli-interactive 0 cli-interactive !

\ 010A / 009I.5C / 009I.6 — qualified optimized kernel selection through ordinary
\ configuration: /strict [N] selects strict-parity GEMV kernels,
\ /gemm [incumbent|r002] selects R002 batched GEMM kernels (default incumbent), and
\ /elem [incumbent|native] selects native ARM64 elementwise & normalization kernels.
\ /portable and /native return to the stock binding families.
: cli-apply-elem ( -- )
  fb-loaded? 0= if exit then
  fb-config @ 1 = if exit then
  fb-reference-profile @ if exit then
  cli-elem @ 0<> if
    s" forthbrain-elem-on" find-name ?dup if name>interpret execute else 0 cli-elem ! then
  else
    s" forthbrain-elem-off" find-name ?dup if name>interpret execute then
  then ;

: cli-apply-kernels ( -- )
  fb-loaded? 0= if exit then
  fb-config @ 1 = if exit then              \ portable selected: keep stock portable
  fb-reference-profile @ if exit then       \ reference profile is portable-only
  cli-strict @ 0<> cli-gemm @ 0<> or if
    cli-strict @ ?dup 0= if fb-workers @ then { nw }
    cli-strict @ 0<> cli-gemm @ 0<> and if
      nw 1 <= if
        s" forthbrain-use-r002-strict-gemm"
      else
        s" forthbrain-parallel-r002-strict-gemm"
      then
    else
      cli-strict @ 0<> if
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
    find-name ?dup 0= if
      0 cli-strict ! 0 cli-gemm !
      exit
    then
    name>interpret
    nw 1 <= if execute else nw swap execute then
  then
  cli-apply-elem
  fb-config @ 3 = if
    s" mt-overlay-q8" find-name ?dup if name>interpret execute then
  then ;

: cli-apply-strict ( -- ) cli-apply-kernels ;
Variable cli-tokenize-us 0 cli-tokenize-us !
Variable cli-prog-drawn 0 cli-prog-drawn !
Variable cli-prog-phase -1 cli-prog-phase !
Variable cli-prog-start 0 cli-prog-start !
Variable cli-prog-last 0 cli-prog-last !
Variable cli-prog-done 0 cli-prog-done !
Variable cli-prog-total 0 cli-prog-total !

: cli-trim ( a n -- a n )
  begin dup 0> while
    2dup + 1- c@ cli-trim-ch !
    cli-trim-ch @ bl = cli-trim-ch @ 9 = or cli-trim-ch @ 10 = or cli-trim-ch @ 13 = or if 1- else exit then
  repeat ;
: cli-parse ( a n -- )
  { a n }
  a n cli-trim to n to a
  a n bl scan cli-scan-n ! cli-scan-a !
  cli-scan-n @ 0= if
    a cli-cmd-a !  n cli-cmd-n !
    a cli-arg-a !  0 cli-arg-n !
  else
    a cli-cmd-a !
    cli-scan-a @ a - cli-cmd-n !
    cli-scan-a @ 1+ cli-arg-a !
    cli-scan-n @ 1- cli-arg-n !
  then ;
: cli-cmd$ ( -- c-addr u ) cli-cmd-a @ cli-cmd-n @ ;
: cli-arg$ ( -- c-addr u ) cli-arg-a @ cli-arg-n @ ;
: cli-arg-u ( -- u )
  cli-arg$ 0 0 2swap >number
  dup 0<> if 2drop 2drop s" invalid integer argument" exception throw then
  2drop d>s ;
: cli-arg-f ( -- ) ( F: -- r )
  cli-arg$ >float 0= if s" invalid floating-point argument" exception throw then ;
: cli-.path ( -- ) cli-path cli-path-len @ type ;
\ Named reference Brains. Overridable via FORTHBRAIN_SMOLLM2, FORTHBRAIN_QWEN35_08B,
\ FORTHBRAIN_QWEN38_27B, or FORTHBRAIN_MODELS_DIR (default: build/models).
Create cli-smol-buf 512 allot
Create cli-qwen08-buf 512 allot
Create cli-qwen27-buf 512 allot
\ Join dir/file into dst (bounded to 511 bytes).
\   Data stack:  ( da du fa fu dst -- c-addr u )
\   FP stack:    ( -- )
: cli-join-dir-file ( da du fa fu dst -- c-addr u )
  { da du fa fu dst | len }
  du fu + 1+ 511 min to len
  da dst du 511 min move
  du 511 < if [char] / dst du + c! then
  du 1+ len < if fa dst du 1+ + len du 1+ - move then
  dst len ;
\ Resolve named model under FORTHBRAIN_MODELS_DIR (if present there) or build/models/.
\   Data stack:  ( file-a file-u dst -- c-addr u )
\   FP stack:    ( -- )
: cli-resolve-dir-model ( file-a file-u dst -- c-addr u )
  { fa fu dst | da du }
  s" FORTHBRAIN_MODELS_DIR" getenv to du to da
  du 0> if
    da du fa fu dst cli-join-dir-file
    2dup file-status nip 0= if exit then
    2drop
  then
  s" build/models" fa fu dst cli-join-dir-file
  2dup file-status nip 0= if exit then
  du 0> if 2drop da du fa fu dst cli-join-dir-file then ;
: cli-smollm2-path ( -- c-addr u )
  s" FORTHBRAIN_SMOLLM2" getenv dup 0= if
    2drop s" SmolLM2-135M-Instruct-Q4_0.gguf" cli-smol-buf cli-resolve-dir-model
  then ;
: cli-qwen-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" Qwen3.5-0.8B-UD-Q8_K_XL.gguf" cli-qwen08-buf cli-resolve-dir-model
  then ;
: cli-qwen27-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" Qwen3.8-27B-UD-Q8_K_XL.gguf" cli-qwen27-buf cli-resolve-dir-model
  then ;
: cli-resolve-path ( a n -- a n )
  { a n }
  a n s" smollm2" str= if cli-smollm2-path exit then
  a n s" qwen35-0.8b" str= if cli-qwen-path exit then
  a n s" qwen35-27b" str= if cli-qwen27-path exit then
  a n s" qwen38-27b" str= if cli-qwen27-path exit then
  a n ;
: cli-xt-name$ ( xt -- c-addr u ) >name name>string ;
: cli-error ( n -- ) error$ type ;
: cli-restore-terminal ( -- )
  cli-menu-clear
  cli-style-reset ;
: cli-execution ( -- )
  fb-config @ 3 = if
    cli-style-ok ." METAL / experimental hybrid" cli-style-reset exit
  then
  fb-execution-kind case
    0 of cli-style-warn ." PORTABLE / CPU" cli-style-reset endof
    2 of cli-style-ok   ." NATIVE / NEON"  cli-style-reset endof
    1 of cli-style-ok   ." NATIVE"         cli-style-reset endof
    3 of cli-style-err  ." FIXTURE (non-production)" cli-style-reset endof
    cli-style-warn ." UNKNOWN" cli-style-reset
  endcase ;
: cli-profile-info ( -- )
  cli-style-muted ." profile: " cli-style-reset fb-profile$ type
  cli-style-muted ."   backend: " cli-style-reset cli-execution
  cli-style-muted ."   workers: " cli-style-reset fb-worker-count .
  cli-style-muted ."   batch: " cli-style-reset fb-batch-size . cr ;
: cli-qwen-loaded? ( -- flag )
  fb-loaded? if chat-active-id s" qwen" cli-prefix? else false then ;
: cli-perf-warning ( -- )
  fb-loaded? 0= if exit then
  fb-execution-kind 0= if
    cli-style-warn ." note: " cli-style-reset
    cli-style-muted ." portable execution is active; generation is much slower." cli-style-reset cr
    fb-config @ 0= if
      cli-style-muted ."       optional native libraries are unavailable (build on Apple ARM64 with: sh bench/build-engine.sh)." cli-style-reset cr
    then
    cli-qwen-loaded? if
      cli-style-muted ."       Qwen portable generation costs seconds per token; keep /max-tokens small (4-8) or use /native." cli-style-reset cr
    else
      cli-style-muted ."       use /native when compatible native libraries are available." cli-style-reset cr
    then
  else
    fb-experimental-27b? if
      \ 010A.1 (F5): the 27B graduated in 010A; keep the hint, drop the
      \ obsolete "experimental" label.
      cli-style-warn ." note: " cli-style-reset
      cli-style-muted ." Qwen3.8-27B active; large model — use /thinking off and small /max-tokens for faster turns." cli-style-reset cr
    then
  then ;
: cli-env-off? ( a u -- flag )
  2dup s" 0" str= if 2drop true exit then
  2dup s" off" str= if 2drop true exit then
  2drop false ;
: cli-init ( -- )
  \ Statistics are on by default only for a real terminal. Piped/redirected
  \ output stays plain unless FORTHBRAIN_STATS or /stats explicitly enables it.
  cli-tty-ansi? cli-interactive !
  cli-interactive @ if 1 cli-stats ! else 0 cli-stats ! then
  s" FORTHBRAIN_STATS" getenv dup if
    cli-env-off? 0= cli-stats !
  else 2drop then
  \ A script-launched Gforth has not cold-loaded the interactive history file.
  \ Suppress unsolicited OSC 10/11 color queries so terminal replies cannot
  \ alter attributes during interactive line editing.
  cli-interactive @ if
    0 to term-rgb?
    history-cold
    0 to term-rgb?
  then
  \ Default Brain family. Loading a model re-selects from its GGUF template.
  s" smollm2" chat-select-id drop
  chat-init
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" { a n }
  a cli-path n move  n cli-path-len ! ;
: cli-assistant-reset ( -- )
  cli-asst ?dup if free drop then
  0 to cli-asst
  0 cli-asst-cap !
  0 cli-asst-len ! ;
: cli-assistant-grow ( need -- )
  dup cli-asst-cap @ <= if drop exit then
  { need | newcap new }
  cli-asst-cap @ 0= if 4096 else cli-asst-cap @ 2* then to newcap
  need newcap > if need to newcap then
  newcap allocate throw to new
  cli-asst 0<> if
    \ Copy the existing response prefix forward before releasing its owner.
    \ Keep this orientation explicit: `move ( src dst n -- )`.
    cli-asst new cli-asst-len @ move
    cli-asst free drop
  then
  new to cli-asst
  newcap cli-asst-cap ! ;
: cli-emit ( a n -- )
  { a n }
  cli-asst-len @ n + cli-assistant-grow
  a cli-asst cli-asst-len @ + n move
  cli-asst-len @ n + cli-asst-len !
  a n type outfile-id flush-file throw ;
: cli-apply-sampler ( -- )
  cli-temp f@ 0e f> if
    cli-topk @ cli-temp f@ cli-topp f@ fb-sampler-prob
  else
    fb-sampler-greedy
  then
  cli-seed @ fb-seed ;
: cli-free-id-bufs ( -- )
  cli-ids ?dup if free drop then
  0 to cli-ids
  cli-last-prompt ?dup if free drop then
  0 to cli-last-prompt
  0 cli-id-cap !
  0 cli-last-np ! ;

: cli-ensure-id-bufs ( need -- )
  dup 0<= if drop exit then
  dup cli-id-cap @ <= if drop exit then
  { need | newcap nids nlast }
  cli-id-cap @ 0= if 2048 else cli-id-cap @ 2* then to newcap
  begin newcap need < while newcap 2* to newcap repeat
  newcap 1+ cells allocate throw to nids
  newcap cells allocate ?dup if nip nids free drop throw then to nlast
  cli-ids 0<> if
    cli-ids nids cli-id-cap @ cells move
    cli-ids free drop
  then
  cli-last-prompt 0<> if
    cli-last-prompt nlast cli-id-cap @ cells move
    cli-last-prompt free drop
  then
  nids to cli-ids
  nlast to cli-last-prompt
  newcap cli-id-cap ! ;

: cli-unload ( -- )
  fb-loaded? if
    act-restore
    act-obs-free
    fb-close
  then
  chat-clear
  cli-free-id-bufs
  cli-assistant-reset
  cli-style-muted ." unloaded" cli-style-reset cr ;
\ Apply optional explicit serializer settings from environment variables.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: cli-apply-serializer-env ( -- )
  s" FORTHBRAIN_THINKING" getenv { ta tu }
  tu 0> if
    ta tu s" off" str= ta tu s" 0" str= or if
      CHAT-CAP-THINKING chat-capability? if 0 CHAT-SET-THINKING chat-setting! then
    else
      ta tu s" on" str= ta tu s" 1" str= or if
        CHAT-CAP-THINKING chat-capability? if 1 CHAT-SET-THINKING chat-setting! then
      then
    then
  then
  s" FORTHBRAIN_PRESERVE" getenv { pa pu }
  pu 0> if
    pa pu s" off" str= pa pu s" 0" str= or if
      CHAT-CAP-PRESERVE chat-capability? if 0 CHAT-SET-PRESERVE chat-setting! then
    else
      pa pu s" on" str= pa pu s" 1" str= or if
        CHAT-CAP-PRESERVE chat-capability? if 1 CHAT-SET-PRESERVE chat-setting! then
      then
    then
  then ;

: cli-chat-select ( -- )
  s" FORTHBRAIN_CHAT_SERIALIZER" getenv dup 0> if
    chat-select-id if chat-init then
    cli-apply-serializer-env
    exit
  then
  2drop
  fb-chat-template dup 0= if 2drop exit then
  ['] chat-select-template catch ?dup if throw then
  if chat-init then
  cli-apply-serializer-env ;
\ --- Optional terminal progress and performance statistics -----------------
\ All rendering lives here; the engine only emits generic (phase done total)
\ callbacks. Disabled progress installs no engine callback at all.
: cli-.2digits ( u -- )
  dup 10 < if [char] 0 emit then cli-dec. ;
: cli-.fixed2 ( F: r -- )
  fdup 0e f<= if fdrop ." 0.00" exit then
  fdup 0.01e f< if
    10000e f* fround f>s { ten-k }
    ." 0."
    ten-k 1000 / cli-dec.
    ten-k 100 / 10 mod cli-dec.
    ten-k 10 / 10 mod cli-dec.
    ten-k 10 mod cli-dec.
    exit
  then
  100e f* fround f>s { cents }
  cents 100 / cli-dec. [char] . emit cents 100 mod cli-.2digits ;
: cli-progress-enabled? ( -- flag ) cli-stats @ cli-interactive @ and ;
: cli-.secs ( us -- ) { us } us s>f 1e6 f/ cli-.fixed2 ." s" ;
: cli-.rate ( n us -- )
  { n us }
  us 0<= if ." n/a" exit then
  n s>f us s>f 1e6 f/ f/ cli-.fixed2 ." /s" ;
: cli-prog-clear-line ( -- )
  cli-prog-drawn @ if
    13 emit cli-el0
    outfile-id flush-file drop
    0 cli-prog-drawn !
  then ;
: cli-prog-finalize ( -- )
  cli-prog-drawn @ if cr then
  0 cli-prog-drawn ! ;
: cli-prog-label ( phase -- a u )
  dup PROGRESS-LOAD          = if drop s" load"     exit then
  dup PROGRESS-LOAD-METADATA = if drop s" metadata" exit then
  dup PROGRESS-LOAD-TENSORS  = if drop s" tensors"  exit then
  dup PROGRESS-TOKENIZE      = if drop s" tokenize" exit then
  dup PROGRESS-PREFILL       = if drop s" prefill"  exit then
  dup PROGRESS-DECODE        = if drop s" generate" exit then
  drop s" progress" ;
: cli-prog-bar-cells { done total width -- }
  total 0<= width 0<= or if exit then
  done 0 max total min { d }
  d 100 * total / { pct }
  cli-style-ok
  width 0 ?do
    i 100 * width / pct < if [char] # emit then
  loop
  cli-style-reset
  cli-style-muted
  width 0 ?do
    i 100 * width / pct >= if [char] - emit then
  loop ;
: cli-prog-metrics$ ( done total elapsed -- c-addr u )
  [: { done total elapsed }
     ."  " done cli-dec. ." /" total cli-dec.
     total 0> if ."  " done 100 * total / cli-dec. ." %" then
     ."  " elapsed cli-.secs
     total 0> done 0> and if ."  " done elapsed cli-.rate then
     done 2 >= total 0> and elapsed 200000 u> and if
       ."  eta "
       total done - s>f
       done s>f
       elapsed s>f 1e6 f/
       f/ f/ cli-.fixed2 ." s"
     then
  ;] $tmp ;
: cli-prog-draw ( phase done total -- )
  { phase done total | now changed maxw barw la lu used elapsed }
  phase cli-prog-phase @ <> to changed
  changed if
    cli-prog-clear-line
    phase cli-prog-phase !
    utime drop cli-prog-start !
    0 cli-prog-last !
  then
  done cli-prog-done !  total cli-prog-total !
  utime drop to now
  changed 0= now cli-prog-last @ - 100000 u< and
  done total <> and if exit then
  now cli-prog-last !
  now cli-prog-start @ - to elapsed
  cli-term-cols 1- 1 max to maxw
  maxw 68 >= if 20 else maxw 48 >= if 10 else 0 then then to barw
  phase cli-prog-label to lu to la
  13 emit
  barw 0> total 0> and if
    cli-style-cmd la lu type ."  [" cli-style-reset
    done total barw cli-prog-bar-cells
    cli-style-muted [char] ] emit
    lu 3 + barw + to used
    done total elapsed cli-prog-metrics$ maxw used - 0 max cli-type-clip drop
    cli-style-reset
  else
    cli-style-cmd
    la lu done total elapsed [: { la lu done total elapsed }
      la lu type done total elapsed cli-prog-metrics$ type
    ;] $tmp
    maxw cli-type-clip drop
    cli-style-reset
  then
  cli-el0
  outfile-id flush-file drop
  1 cli-prog-drawn ! ;
: cli-progress ( phase done total -- )
  cli-progress-enabled? 0= if 2drop drop exit then
  { phase done total }
  phase PROGRESS-DECODE = if
    \ Generation starts: keep the completed prefill line and start streamed
    \ response text on a clean line.
    cli-prog-finalize
    exit
  then
  phase done total cli-prog-draw
  done total = if
    phase PROGRESS-LOAD = phase PROGRESS-PREFILL = or
    phase PROGRESS-TOKENIZE = or if
      cli-prog-finalize
      -1 cli-prog-phase !
    then
  then ;
: cli-progress-reset ( -- )
  -1 cli-prog-phase !  0 cli-prog-drawn ! ;
: cli-progress-begin ( -- )
  cli-progress-reset
  cli-progress-enabled? if ['] cli-progress fb-set-progress then ;
: cli-progress-abort ( -- )
  fb-progress-off cli-prog-clear-line ;
: cli-decode-rate ( -- )
  fb-last-token-count 1- dup 0> if
    fb-last-decode-us cli-.rate
  else
    drop ." n/a"
  then ;
: cli-stop-kind$ ( -- a n )
  fb-stop-reason dup GEN-STOP-EOG = if drop s" eog" exit then
  dup GEN-STOP-USER = if drop s" user" exit then
  dup GEN-STOP-MAX = if
    drop
    cli-turn-max @ cli-max-tokens @ < if
      s" context_capacity"
    else
      s" max_tokens"
    then
    exit
  then
  drop s" unknown" ;
: cli-print-stats ( -- )
  cli-stats @ 0= if exit then
  cli-style-muted
  ." stats: prompt_tokens=" cli-np @ cli-dec.
  ."  reused=" fb-last-reused-tokens cli-dec.
  ."  new_prompt=" fb-last-new-prompt-tokens cli-dec.
  ."  replay=" fb-last-full-replay? if
    ." full(" fb-last-replay-reason$ type ." )"
  else
    ." incremental"
  then
  ."  batch=" fb-last-effective-batch cli-dec. ." /" fb-batch-size cli-dec.
  fb-last-batch-fallback ARCH-BATCH-FB-NONE <> if
    ." (" fb-last-batch-fallback$ type ." )"
  then cr
  ."   tokenize=" cli-tokenize-us @ cli-.secs
  ."  prefill=" fb-last-prefill-us cli-.secs
  ."  prefill_rate=" fb-last-new-prompt-tokens fb-last-prefill-us cli-.rate
  ."  ttft=" fb-last-ttft-us cli-.secs cr
  ."   generated=" fb-last-token-count cli-dec.
  ."  decode=" fb-last-decode-us cli-.secs
  ."  decode_rate=" cli-decode-rate
  ."  engine_total=" fb-last-total-us cli-.secs
  ."  stop=" cli-stop-kind$ type
  fb-config @ 3 = if cr
    ."   metal: device=" fb-gpu-device$ type
    ."  mode=" fb-gpu-mode$ type
    ."  kernel=" fb-gpu-kernel$ type
    ."  q8_decode=" fb-gpu-q8-decode$ type
    ."  q8_gemm=" fb-gpu-q8-gemm$ type
    ."  q8_decode_calls=" fb-gpu-q8-decode-calls cli-dec.
    ."  q8_r2b8_calls=" fb-gpu-q8-r2b8-calls cli-dec.
    ."  q8_r4b4_calls=" fb-gpu-q8-r4b4-calls cli-dec.
    ."  q8_r4b8_calls=" fb-gpu-q8-r4b8-calls cli-dec.
    ."  q8_fallbacks=" fb-gpu-q8-fallbacks cli-dec.
    ."  bf16_kernel=" fb-gpu-bf16-kernel$ type
    ."  bf16_a7_calls=" fb-gpu-bf16-a7-calls cli-dec.
    ."  bf16_a7_fallbacks=" fb-gpu-bf16-a7-fallbacks cli-dec.
    ."  bf16_req_l2_rows=" fb-last-gpu-bf16-l2-rows cli-dec.
    ."  bf16_req_l3_rows=" fb-last-gpu-bf16-l3-rows cli-dec.
    ."  rec_kernel=" fb-gpu-rec-kernel$ type
    ."  rec_gate_opt_calls=" fb-gpu-rec-gate-opt-calls cli-dec.
    ."  rec_gate_host_fallbacks=" fb-gpu-rec-gate-host-fallbacks cli-dec.
    ."  rec_gate_req_total=" fb-last-gpu-rec-gate-total cli-dec.
    ."  rec_gate_req_fallback=" fb-last-gpu-rec-gate-fallback cli-dec.
    ."  rec_gate_req_guard=" fb-last-gpu-rec-gate-guard cli-dec.
    ."  rec_gate_req_cert=" fb-last-gpu-rec-gate-cert cli-dec.
    ."  rec_sig_opt_calls=" fb-gpu-rec-sig-opt-calls cli-dec.
    ."  rec_sig_req_total=" fb-last-gpu-rec-sig-total cli-dec.
    ."  rec_sig_req_fallback=" fb-last-gpu-rec-sig-fallback cli-dec.
    ."  vsum=" fb-gpu-vsum$ type
    ."  projections=" fb-last-gpu-projection-calls cli-dec.
    ."  gemm=" fb-last-gpu-gemm-calls cli-dec.
    ."  gemv=" fb-last-gpu-gemv-calls cli-dec.
    ."  tok_proj=" fb-last-gpu-token-projections cli-dec.
    ."  dispatches=" fb-last-gpu-dispatches cli-dec.
    ."  cmd_buffers=" fb-last-gpu-cmd-buffers cli-dec.
    ."  commits=" fb-last-gpu-cmd-commits cli-dec.
    ."  sync_waits=" fb-last-gpu-sync-waits cli-dec.
    ."  cpu_q8_fallbacks=" fb-cpu-q8-projection-calls cli-dec.
    fb-g4-graph-enabled? if
      ."  graph_mode=" fb-gpu-graph-mode$ type
      ."  vsum_selector=" fb-gpu-vsum-selector$ type
      ."  vsum_opt_calls=" fb-g4-vsum-opt-calls cli-dec.
      ."  vsum_inc_calls=" fb-g4-vsum-inc-calls cli-dec.
      ."  vsum_fallbacks=" fb-g4-vsum-fallbacks cli-dec.
      ."  attn_blocks=" fb-g4-attn-blocks cli-dec.
      ."  attn_fallbacks=" fb-g4-attn-fallbacks cli-dec.
      ."  kv_writes=" fb-g4-kv-writes cli-dec.
      ."  kv_alloc=" fb-g4-kv-allocated-bytes cli-dec.
      ."  kv_pop=" fb-g4-kv-populated-bytes cli-dec.
      ."  kv_up_bytes=" fb-g4-kv-upload-bytes cli-dec.
      ."  kv_down_bytes=" fb-g4-kv-download-bytes cli-dec.
    then cr
    ."   gpu_execution=" fb-last-gpu-execution-us cli-.secs
    ."  gpu_command=" fb-last-gpu-command-us cli-.secs
    ."  gpu_submit=" fb-last-gpu-submission-us cli-.secs
    ."  gpu_wait=" fb-last-gpu-wait-us cli-.secs
    ."  grouped=" fb-last-gpu-grouped-cmds cli-dec.
    ."  overlapped=" fb-last-gpu-overlapped-cmds cli-dec.
    ."  weight_buffers=" fb-gpu-weight-buffers cli-dec.
  then
  cli-style-reset cr ;

: (cli-load-with) ( a n open-xt -- )
  { a n opener }
  n 512 > if s" model path too long" exception throw then
  \ 010A: pre-flight inspection first. On failure the loaded Brain, its
  \ conversation and any activation-observation state are all preserved.
  a n ['] fb-load-check catch ?dup if throw then
  \ The replacement is validated: retire the current session state, then load.
  fb-loaded? if act-restore act-obs-free then
  chat-clear
  cli-assistant-reset
  a n cli-load-context @ opener execute
  ['] cli-chat-select catch ?dup if
    fb-close
    throw
  then
  cli-apply-sampler
  cli-apply-strict
  n cli-path-len ! a cli-path n move
  cli-style-ok ." model loaded" cli-style-reset ." : " cli-path cli-path-len @ type cr
  cli-style-muted fb-info cli-style-reset
  cli-style-muted ." support: " cli-style-reset fb-support-class$ type
  cli-style-muted ."   limitations: " cli-style-reset fb-model-limitations$ type cr
  cli-profile-info
  cli-perf-warning
  cli-style-muted ." ready. type a message, or /help for commands" cli-style-reset cr ;
: cli-load-with ( a n open-xt -- )
  \ F: -- . On failure discard CATCH's three slots, retaining the diagnostic.
  cli-progress-begin
  ['] (cli-load-with) catch ?dup if
    { errc } 2drop drop cli-progress-abort errc
    cli-style-err ." load failed: " cli-error cli-style-reset cr
    exit
  then
  fb-progress-off ;
: cli-load ( a n -- )
  { a n }
  a n cli-resolve-path
  \ 010A.1 (F10): the pre-flight has already run inside (cli-load-with); the
  \ swap half must not re-run it, so /load performs the full validation
  \ exactly once per request while keeping every admission guarantee (the
  \ engine-level fb-load word still validates fully for direct callers).
  ['] fb-load-swap cli-load-with ;
\ 010A legacy alias: same underlying mechanism as /load (fb-load); the ordinary
\ command now handles the Qwen3.8-27B as a supported configuration.
: cli-load-experimental-27b ( a n -- )
  dup 0= if 2drop s" /load-experimental-27b requires a GGUF path" exception throw then
  cli-style-muted ." note: /load-experimental-27b is deprecated; /load loads Qwen3.8-27B directly" cli-style-reset cr
  cli-load ;

\ Tokenize the complete serialized prompt into a byte-sized temporary ID buffer.
\ This lets an over-capacity conversation be reported as context exhaustion
\ instead of as a tokenizer buffer overflow. cli-last-prompt only stores prompts
\ that fit the maximum CLI context capacity.
: cli-copy-tokenized { a n ids -- np } ( F: -- )
  \ ids is borrowed; the caller releases it even if persistent buffers fail to grow.
  utime drop cli-tokenize-us !
  a n ids n 1+ fb-tokenize { np }
  utime drop cli-tokenize-us @ - cli-tokenize-us !
  np cli-ensure-id-bufs
  np 0> if
    ids cli-last-prompt np cells move
    ids cli-ids np cells move
  then
  np ;
: cli-tokenize-message { a n -- np } ( F: -- )
  n 1+ cells allocate throw { ids }
  a n ids ['] cli-copy-tokenized catch
  ids free drop throw ;

: cli-context-exhausted$ ( np capacity -- a n )
  [: { np capacity }
     ." context exhausted: prompt=" np . ." tokens, capacity=" capacity .
     ." tokens; /new or reduce conversation history" ;] $tmp ;

: (cli-commit-assistant) ( -- )
  1 cli-asst cli-asst-len @ chat-add ;

: (cli-generate-turn) ( -- )
  chat-build-alloc { msg mlen | np }
  msg mlen ['] cli-tokenize-message catch ?dup if
    >r msg free drop r> throw
  then
  to np
  msg free throw \ CLI tokenization copied the IDs; no later step needs prompt text
  np cli-np !
  np cli-last-np !
  np fb-context-capacity > if
    np fb-context-capacity cli-context-exhausted$ exception throw
  then
  \ The configured /max-tokens value is an upper bound. Clamp only when the
  \ remaining context is smaller, and remember the effective per-turn limit so
  \ a MAX stop can be labelled as configured-limit versus context-capacity.
  fb-context-capacity np - 1+ cli-max-tokens @ min cli-turn-max !
  cli-stats @ if
    cli-style-muted ." prompt: " np . ." tokens" cli-style-reset cr
  then
  cr
  cli-assistant-reset
  ['] cli-emit fb-set-emit
  1 fb-set-stream
  cli-ids np cli-turn-max @ fb-generate-tokens-incremental drop
  cr
  \ Generation has already advanced the neural sequence. If committing the
  \ assistant text fails, the text commit is rolled back by cli-ask, but the
  \ advanced cache/pending state must not remain silently reusable. Mark it
  \ invalid so the next request performs an explicit full replay.
  ['] (cli-commit-assistant) catch ?dup if
    >r fb-invalidate r> throw
  then
  cli-assistant-reset
  cli-print-stats ;
: cli-generate-turn ( -- )
  cli-progress-begin
  ['] (cli-generate-turn) catch ?dup if
    >r cli-progress-abort r> throw
  then
  fb-progress-off ;
: cli-ask ( a n -- )
  { a n }
  fb-loaded? 0= if
    cli-style-warn ." load a Brain first: /load" cli-style-reset cr exit
  then
  0 a n chat-add
  ['] cli-generate-turn catch ?dup if
    chat-pop
    cli-assistant-reset
    cli-style-err ." generation failed: " cli-error cli-style-reset cr
  then ;
: .sampling ( -- )
  cli-style-muted
  ." temperature=" cli-temp f@ f.
  ."  top-k=" cli-topk @ .
  ."  top-p=" cli-topp f@ f.
  ."  seed=" cli-seed @ .
  ."  max_tokens=" cli-max-tokens @ .
  cli-style-reset cr ;
\ Live-Forth sampling settings. The slash commands write these same values.
\ max-tokens is a generation limit, not a sampler parameter, so it stays unprefixed.
: max-tokens ( -- n ) cli-max-tokens @ ;
: max-tokens! ( n -- )
  dup 0<= if drop s" max-tokens must be > 0" exception throw then
  cli-max-tokens ! ;
: sampling-temperature ( -- ) ( F: -- r ) cli-temp f@ ;
: sampling-temperature! ( -- ) ( F: r -- ) cli-temp f! cli-apply-sampler ;
: sampling-top-k ( -- n ) cli-topk @ ;
: sampling-top-k! ( n -- ) cli-topk ! cli-apply-sampler ;
: sampling-top-p ( -- ) ( F: -- r ) cli-topp f@ ;
: sampling-top-p! ( -- ) ( F: r -- ) cli-topp f! cli-apply-sampler ;
: sampling-seed ( -- n ) cli-seed @ ;
: sampling-seed! ( n -- ) cli-seed ! cli-apply-sampler ;
: sampling-settings ( -- ) .sampling ;
: sampling ( -- ) .sampling ;
\ Short aliases for the sampler parameters that do not collide with Gforth.
: temperature ( -- ) ( F: -- r ) sampling-temperature ;
: temperature! ( -- ) ( F: r -- ) sampling-temperature! ;
: top-k ( -- n ) sampling-top-k ;
: top-k! ( n -- ) sampling-top-k! ;
: top-p ( -- ) ( F: -- r ) sampling-top-p ;
: top-p! ( -- ) ( F: r -- ) sampling-top-p! ;
\ Generic capability-gated thinking mode (qwen35-0.8b). Serializers that do not
\ advertise the capability are left untouched; unsupported settings are not
\ exposed by this CLI (no reasoning_effort or preserve_thinking commands).
: cli-thinking-on? ( -- flag )
  CHAT-SET-THINKING chat-setting@ 0<> ;
: cli-.thinking ( -- )
  cli-thinking-on? if ." on" else ." off" then ;
: cli-thinking ( -- )
  CHAT-CAP-THINKING chat-capability? 0= if
    cli-style-muted ." thinking: unsupported by " chat-active-id type cli-style-reset cr exit
  then
  ." thinking: " cli-.thinking ."  (serializer " chat-active-id type ." )" cr ;
: cli-thinking! ( flag -- )
  { flag }
  CHAT-CAP-THINKING chat-capability? 0= if
    cli-style-muted ." thinking: unsupported by " chat-active-id type cli-style-reset cr exit
  then
  flag CHAT-SET-THINKING chat-setting!
  fb-loaded? if fb-reset then
  ." thinking: " cli-.thinking cr ;
: cli-thinking-arg ( -- n )
  cli-arg$ dup 0= if drop s" /thinking requires on or off" exception throw then
  2dup s" on" str= if 2drop 1 exit then
  2dup s" off" str= if 2drop 0 exit then
  2dup s" 1" str= if 2drop 1 exit then
  2dup s" 0" str= if 2drop 0 exit then
  2drop s" /thinking requires on or off" exception throw ;
: cli-model-info ( -- )
  fb-loaded? if
    cli-style-muted ." support:  " cli-style-reset fb-support-class$ type cr
    cli-style-muted ." config:   " cli-style-reset fb-model-config$ type cr
    cli-style-muted ." arch:     " cli-style-reset fb-model-architecture$ type cr
    cli-style-muted ." name:     " cli-style-reset fb-model-name$ type cr
    fb-model-params ?dup if
      cli-style-muted ." params:   " cli-style-reset cli-dec. cr
    then
    cli-style-muted ." quant:    " cli-style-reset fb-model-quant$ type cr
    cli-style-muted ." work:     " cli-style-reset fb-model-bytes cli-dec. ."  B (state+scratch+batch)" cr
  then ;
: cli-info ( -- )
  fb-loaded? if
    cli-style-muted ." status: " cli-style-reset cli-style-ok ." loaded" cli-style-reset cr
    cli-style-muted ." model:  " cli-style-reset cli-.path cr
    cli-profile-info
    cli-model-info
  else
    cli-style-muted ." status: " cli-style-reset cli-style-warn ." no Brain loaded" cli-style-reset ."  (use /load)" cr
    cli-style-muted ." model:  " cli-style-reset cli-.path ."  (not loaded)" cr
  then
  cli-style-muted ." chat:   " cli-style-reset chat-active-id type
  CHAT-CAP-THINKING chat-capability? if ."   thinking=" cli-.thinking then cr
  fb-loaded? if cli-style-muted fb-info cli-style-reset then
  cli-style-muted ." system: " cli-style-reset ." [" chat-system$ type ." ]" cr
  cli-style-muted ." turns:  " cli-style-reset chat-turns . cr
  .sampling ;
: cli-context ( -- )
  fb-loaded? if
    ." context_used=" fb-context-used . ."  capacity=" fb-context-capacity .
    ."  turns=" chat-turns . ."  max_tokens=" cli-max-tokens @ .
    ."  cache_valid=" fb-cache-valid? if 1 else 0 then .
    ."  state_reuse=" fb-state-reuse? if 1 else 0 then .
    ."  batch_size=" fb-batch-size .
    ."  max_supported=" fb-max-context . ."  model_metadata=" fb-model-context . cr
  else
    cli-style-warn ." no Brain loaded" cli-style-reset cr
  then
  cli-style-muted ." next_load_capacity=" cli-load-context @ . cli-style-reset cr ;
: cli-context! ( n -- )
  dup 1 < over CGEN-MAX-CONTEXT > or if
    drop s" /context capacity must be in [1, 32768]" exception throw
  then
  cli-load-context !
  cli-context ;
: cli-profile ( -- )
  fb-loaded? 0= if cli-style-warn ." no Brain loaded" cli-style-reset cr exit then
  cli-profile-info ;
: cli-profile-command ( -- )
  cli-arg$ { a n }
  n if
    a n s" precision" str= if
      fb-use-precision
    else
      a n s" reference" str= 0= if
        s" /profile requires precision or reference" exception throw
      then
      fb-use-reference
    then
  then
  cli-profile
  n if
    a n s" reference" str= if cli-perf-warning then
  then ;
: cli-.exists ( a n -- )
  2dup file-status nip if
    cli-style-warn ."   [missing]" cli-style-reset
  else
    cli-style-ok ."   [present]" cli-style-reset
  then 2drop ;
: cli-brains ( -- )
  cli-style-heading ." named reference Brains:" cli-style-reset cr
  ."   " cli-style-cmd ." smollm2" cli-style-reset ."       "
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 2dup type cli-.exists cr
  ."   " cli-style-cmd ." qwen35-0.8b" cli-style-reset ."   "
  cli-qwen-path 2dup type cli-.exists cr
  cli-style-muted ."   /load NAME   or   /load PATH" cli-style-reset cr ;
: cli-ops ( -- )
  fb-loaded? 0= if cli-style-warn ." no Brain loaded" cli-style-reset cr exit then
  arch-ops-info ;
: cli-clear-stack ( -- ) begin depth 0> while drop repeat ;
: cli-clear-fstack ( -- ) begin fdepth 0> while fdrop repeat ;
: chat-resume ( -- ) cli-clear-stack cli-clear-fstack 1 cli-forth-exit ! ;
: cli-forth ( -- )
  0 cli-forth-exit !
  cr
  cli-style-heading ." Forth REPL — Brain and conversation retained." cli-style-reset cr
  cli-style-muted ." Blank lines stay in Forth. Settings: sampling-settings, max-tokens ., 128 max-tokens!" cli-style-reset cr
  cli-style-muted ." chat-resume returns (and clears the stack); bye exits." cli-style-reset cr
  begin cli-forth-exit @ 0= while
    cli-forth-prompt
    cli-line CLI-LINE-CAP ['] accept catch ?dup if
      drop 2drop 1 cli-forth-exit !
    else
      dup 0= if drop else
        cli-line swap ['] evaluate catch ?dup if
          >r 2drop r> cli-style-err ." forth: " cli-error cli-style-reset cr
        else
          cli-forth-exit @ 0= if cli-style-ok ."  ok" cli-style-reset cr then
        then
      then
    then
  repeat
  cli-style-muted ." returned to chat" cli-style-reset cr
  fb-loaded? if fb-reset then ;
: cli-help-group-name ( group -- a u )
  case
    1 of s" Chat"     endof
    2 of s" Brain"    endof
    3 of s" Sampling" endof
    4 of s" Session"  endof
    s" Other"
  endcase ;
: cli-.pad ( a u width -- ) { a u width } a u type width u - 2 max spaces ;
: cli-help-group ( group -- )
  { group | count narrow? }
  0 to count
  cli-reg-count @ 0 do
    i cli-reg-group group = i cli-reg-hidden? 0= and if count 1+ to count then
  loop
  count 0= if exit then
  cli-tty-ansi? cli-term-cols 56 < and to narrow?
  cli-style-heading group cli-help-group-name type cli-style-reset cr
  group 3 = if
    cli-style-muted ."   (defaults: temperature=0.8 top-k=40 top-p=0.95 seed=12345)" cli-style-reset cr
  then
  cli-reg-count @ 0 do
    i cli-reg-group group = i cli-reg-hidden? 0= and if
      narrow? if
        ."   " cli-style-cmd i cli-reg-usage type cli-style-reset cr
        ."     " cli-style-muted i cli-reg-desc cli-term-cols 5 - 10 max cli-type-clip drop cli-style-reset cr
      else
        ."   " cli-style-cmd i cli-reg-usage 31 cli-.pad cli-style-reset
        cli-style-muted
        cli-tty-ansi? if
          i cli-reg-desc cli-term-cols 34 - 8 max cli-type-clip drop
        else
          i cli-reg-desc type
        then
        cli-style-reset cr
      then
    then
  loop
  cr ;
: cli-help ( -- )
  cr
  5 1 do i cli-help-group loop ;

\ --- Command handlers shared by dispatch and the registry -------------------
: cli-load-command ( -- )
  cli-arg-n @ 0= if cli-path cli-path-len @ cli-load else cli-arg$ cli-load then ;
: cli-load-experimental-27b-command ( -- ) cli-arg$ cli-load-experimental-27b ;
: cli-new-command ( -- )
  chat-clear fb-reset cli-assistant-reset
  cli-style-ok ." new conversation" cli-style-reset cr ;
: cli-system-command ( -- )
  cli-arg-n @ 0= if
    ." system=[" chat-system$ type ." ]" cr
  else
    cli-arg$ chat-system! fb-reset
    cli-style-ok ." system prompt updated" cli-style-reset cr
  then ;
: cli-temperature-command ( -- )
  cli-arg-n @ 0= if .sampling else cli-arg-f temperature! .sampling then ;
: cli-top-k-command ( -- )
  cli-arg-n @ 0= if .sampling else cli-arg-u top-k! .sampling then ;
: cli-top-p-command ( -- )
  cli-arg-n @ 0= if .sampling else cli-arg-f top-p! .sampling then ;
: cli-seed-command ( -- )
  cli-arg-n @ 0= if .sampling else cli-arg-u sampling-seed! .sampling then ;
: cli-max-tokens-command ( -- )
  cli-arg-n @ 0= if .sampling else cli-arg-u max-tokens! .sampling then ;
: cli-context-command ( -- )
  cli-arg-n @ 0= if cli-context else cli-arg-u cli-context! then ;
: cli-thinking-command ( -- )
  cli-arg-n @ 0= if cli-thinking else cli-thinking-arg cli-thinking! then ;
: cli-strict-command ( -- )
  cli-arg-n @ 0= if 1 else cli-arg-u then
  dup fb-valid-workers? 0= if
    drop s" /strict workers must be in [1, 32]" exception throw
  then
  fb-reference-profile @ if
    cli-style-err ." /strict is a native configuration; /profile reference requires portable execution" cli-style-reset cr
    exit
  then
  dup cli-strict !
  fb-set-workers
  fb-config @ 1 <> if fb-use-native then
  cli-apply-strict
  cli-strict @ 1 <= if
    cli-style-ok ." strict-parity kernels selected (single worker)" cli-style-reset cr
  else
    cli-style-ok ." strict-parity kernels selected (" cli-style-reset
    cli-strict @ cli-dec. cli-style-ok ."  workers)" cli-style-reset cr
  then ;
: cli-gemm-show ( -- )
  ." gemm: " cli-gemm @ 0<> if ." r002" else ." incumbent" then cr ;
: cli-gemm-command ( -- )
  cli-arg-n @ 0= if
    cli-gemm-show exit
  then
  cli-arg$ { a n }
  a n s" incumbent" str= if
    0 cli-gemm !
    cli-strict @ 0<> if
      cli-apply-kernels
    else
      fb-loaded? fb-config @ 1 <> and fb-reference-profile @ 0= and if
        fb-use-native
      then
    then
    cli-style-ok ." batched GEMM kernels selected: incumbent" cli-style-reset cr
    exit
  then
  a n s" r002" str= if
    fb-reference-profile @ if
      cli-style-err ." /gemm r002 is a native configuration; /profile reference requires portable execution" cli-style-reset cr
      exit
    then
    fb-config @ 1 = if
      cli-style-err ." /gemm r002 requires native execution (/native)" cli-style-reset cr
      exit
    then
    1 cli-gemm !
    fb-use-native
    cli-apply-kernels
    cli-style-ok ." batched GEMM kernels selected: r002 (" cli-style-reset
    fb-worker-count cli-dec. cli-style-ok ."  workers)" cli-style-reset cr
    exit
  then
  s" /gemm expects incumbent or r002" exception throw ;
: cli-graph-command ( -- )
  cli-arg$ dup 0= if 2drop
    fb-loaded? 0= if ." no Brain loaded" cr exit then
    cli-style-ok ." graph: " fb-gpu-graph-mode$ type cli-style-reset cr exit
  then
  { ga gu }
  fb-loaded? 0= if s" /graph requires a loaded Metal Brain" exception throw then
  fb-config @ 3 <> if s" /graph requires the Metal backend" exception throw then
  gu 0<> if
    ga gu s" 0" str= ga gu s" off" str= or if
      s" metal-use-graph-off" find-name ?dup 0= if s" /graph unavailable" exception throw then
      name>interpret execute
    else
    ga gu s" 1" str= ga gu s" ffn" str= or if
      s" metal-use-graph-ffn" find-name ?dup 0= if s" /graph unavailable" exception throw then
      name>interpret execute
    else
    ga gu s" 2" str= ga gu s" on" str= or ga gu s" layer" str= or if
      s" metal-use-graph-layer" find-name ?dup 0= if s" /graph unavailable" exception throw then
      name>interpret execute
    else
    ga gu s" 3" str= ga gu s" rec" str= or ga gu s" rec-deltanet" str= or if
      s" metal-use-graph-rec" find-name ?dup 0= if s" /graph unavailable" exception throw then
      name>interpret execute
    else
      ga gu s" 4" str= ga gu s" attn" str= or ga gu s" full-attention" str= or ga gu s" attn-full" str= or if
        s" metal-use-graph-full" find-name ?dup 0= if s" /graph unavailable" exception throw then
        name>interpret execute
      else
        s" /graph expects 0|1|2|3|4|off|ffn|layer|rec|attn" exception throw
      then
    then then then then then
  fb-reset
  cli-style-ok ." graph selected: " fb-gpu-graph-mode$ type ." (state reset)" cli-style-reset cr ;

: cli-vsum-command ( -- )
  cli-arg$ dup 0= if 2drop
    fb-loaded? 0= if ." no Brain loaded" cr exit then
    cli-style-ok ." vsum: " fb-gpu-vsum$ type
    ."  selector=" fb-gpu-vsum-selector$ type cli-style-reset cr exit
  then
  { va vu }
  fb-loaded? 0= if s" /vsum requires a loaded Metal Brain" exception throw then
  fb-config @ 3 <> if s" /vsum requires the Metal backend" exception throw then
  vu 0<> if
    va vu s" optimized" str= va vu s" opt" str= or va vu s" parallel" str= or va vu s" 1" str= or if
      s" metal-use-vsum-optimized" find-name ?dup 0= if s" /vsum unavailable" exception throw then
      name>interpret execute
    else
      va vu s" incumbent" str= va vu s" inc" str= or va vu s" original" str= or va vu s" 0" str= or if
        s" metal-use-vsum-incumbent" find-name ?dup 0= if s" /vsum unavailable" exception throw then
        name>interpret execute
      else
        va vu s" auto" str= va vu s" default" str= or if
          s" metal-use-vsum-auto" find-name ?dup 0= if s" /vsum unavailable" exception throw then
          name>interpret execute
        else
          s" /vsum expects incumbent|optimized|auto" exception throw
        then
      then
    then
  then
  fb-reset
  cli-style-ok ." vsum selected: " fb-gpu-vsum$ type
  ."  (selector " fb-gpu-vsum-selector$ type ." , state reset)" cli-style-reset cr ;

: cli-elem-show ( -- )
  ." elem: " cli-elem @ 0<> if ." native" else ." incumbent" then cr ;
: cli-elem-command ( -- )
  cli-arg-n @ 0= if
    cli-elem-show exit
  then
  cli-arg$ { a n }
  a n s" incumbent" str= if
    0 cli-elem !
    cli-apply-elem
    cli-style-ok ." elementwise/norm kernels selected: incumbent" cli-style-reset cr
    exit
  then
  a n s" native" str= if
    fb-reference-profile @ if
      cli-style-err ." /elem native is a native configuration; /profile reference requires portable execution" cli-style-reset cr
      exit
    then
    fb-config @ 1 = if
      cli-style-err ." /elem native requires native execution (/native)" cli-style-reset cr
      exit
    then
    1 cli-elem !
    fb-use-native
    cli-apply-kernels
    cli-style-ok ." elementwise/norm kernels selected: native (" cli-style-reset
    fb-worker-count cli-dec. cli-style-ok ."  workers)" cli-style-reset cr
    exit
  then
  s" /elem expects incumbent or native" exception throw ;
: cli-portable-command ( -- )
  0 cli-strict !
  0 cli-gemm !
  0 cli-elem !
  fb-use-portable
  cli-style-warn ." portable execution selected" cli-style-reset cr
  cli-perf-warning ;
: cli-native-command ( -- )
  0 cli-strict !
  0 cli-gemm !
  0 cli-elem !
  fb-use-native
  cli-style-ok ." native execution selected" cli-style-reset cr ;
: cli-workers-show ( -- )
  ." workers: " fb-worker-count cli-dec.
  fb-configured-workers fb-worker-count <> if
    cli-style-muted ."  (configured: " fb-configured-workers cli-dec. ." )" cli-style-reset
  then cr ;
: cli-workers-command ( -- )
  cli-arg-n @ 0= if
    cli-workers-show exit
  then
  cli-arg-u fb-set-workers
  fb-loaded? if
    fb-cache-valid? 0= if fb-reset then
  then
  cli-workers-show
  \ 010A / 009I.5C / 009I.6: re-apply qualified strict / r002-gemm / native-elem at the new worker count.
  cli-strict @ 0<> cli-gemm @ 0<> cli-elem @ 0<> or or if
    cli-strict @ 0<> if fb-workers @ cli-strict ! then
    cli-apply-kernels
  then ;
: cli-batch-show ( -- )
  ." batch_size: " fb-batch-size cli-dec.
  cli-style-muted ."  (mode: " fb-batch-size 1 > if ." batched" else ." sequential" then ." )"
  fb-batch-scratch-bytes ?dup if ."   scratch=" cli-dec. ." B" then
  cli-style-reset cr ;
: cli-batch-arg ( -- n )
  cli-arg$ { a n }
  a n s" seq" str= a n s" sequential" str= or if 1 else cli-arg-u then ;
: cli-batch-command ( -- )
  cli-arg-n @ 0= if
    cli-batch-show exit
  then
  cli-batch-arg fb-set-batch-size
  cli-batch-show ;
: cli-say-command ( -- ) cli-arg$ cli-ask ;
: cli-quit-command ( -- ) cli-restore-terminal cli-unload bye ;
: cli-stats-arg ( -- n )
  cli-arg$ dup 0= if drop s" /stats requires on or off" exception throw then
  2dup s" on" str= if 2drop 1 exit then
  2dup s" off" str= if 2drop 0 exit then
  2dup s" 1" str= if 2drop 1 exit then
  2dup s" 0" str= if 2drop 0 exit then
  2drop s" /stats requires on or off" exception throw ;
: cli-stats-show ( -- )
  ." stats: " cli-stats @ if ." on" else ." off" then cr ;
: cli-stats-command ( -- )
  cli-arg-n @ 0= if cli-stats-show else cli-stats-arg cli-stats ! cli-stats-show then ;
: cli-reuse-arg ( -- n )
  cli-arg$ dup 0= if drop s" /reuse requires on or off" exception throw then
  2dup s" on" str= if 2drop 1 exit then
  2dup s" off" str= if 2drop 0 exit then
  2dup s" 1" str= if 2drop 1 exit then
  2dup s" 0" str= if 2drop 0 exit then
  2drop s" /reuse requires on or off" exception throw ;
: cli-reuse-show ( -- )
  ." state_reuse: " fb-state-reuse? if ." on" else ." off" then cr ;
: cli-reuse-command ( -- )
  cli-arg-n @ 0= if cli-reuse-show else cli-reuse-arg fb-set-state-reuse cli-reuse-show then ;

\ --- Registry completion and availability metadata -------------------------
: cli-always ( -- flag ) true ;
: cli-brain-loaded? ( -- flag ) fb-loaded? ;
: cli-comp-none ( a n -- ) 2drop ;
: cli-comp-profile ( a n -- )
  { a n }
  s" precision" a n cli-prefix? if
    s" precision" s" portable precision profile" 0 cli-cand+
  then
  s" reference" a n cli-prefix? if
    s" reference" s" R001 reference-compatible profile" 0 cli-cand+
  then ;
: cli-comp-onoff ( a n -- )
  { a n }
  s" on" a n cli-prefix? if s" on" s" enable" 0 cli-cand+ then
  s" off" a n cli-prefix? if s" off" s" disable" 0 cli-cand+ then ;
: cli-comp-workers ( a n -- )
  { a n }
  s" 1"  a n cli-prefix? if s" 1"  s" serial execution" 0 cli-cand+ then
  s" 4"  a n cli-prefix? if s" 4"  s" 4 parallel workers" 0 cli-cand+ then
  s" 6"  a n cli-prefix? if s" 6"  s" 6 parallel workers" 0 cli-cand+ then
  s" 8"  a n cli-prefix? if s" 8"  s" 8 parallel workers" 0 cli-cand+ then
  s" 10" a n cli-prefix? if s" 10" s" 10 parallel workers" 0 cli-cand+ then
  s" 12" a n cli-prefix? if s" 12" s" 12 parallel workers" 0 cli-cand+ then ;
: cli-comp-batch ( a n -- )
  { a n }
  s" 1"   a n cli-prefix? if s" 1"   s" sequential prefill (fallback)" 0 cli-cand+ then
  s" 2"   a n cli-prefix? if s" 2"   s" batched prefill (2 tokens)"    0 cli-cand+ then
  s" 4"   a n cli-prefix? if s" 4"   s" batched prefill (4 tokens)"    0 cli-cand+ then
  s" 8"   a n cli-prefix? if s" 8"   s" batched prefill (8 tokens)"    0 cli-cand+ then
  s" 16"  a n cli-prefix? if s" 16"  s" batched prefill (16 tokens)"   0 cli-cand+ then
  s" seq" a n cli-prefix? if s" seq" s" sequential prefill alias"      0 cli-cand+ then ;
: cli-comp-load ( a n -- )
  { a n }
  s" smollm2" a n cli-prefix? if
    s" smollm2" s" named reference Brain" 0 cli-cand+
  then
  s" qwen35-0.8b" a n cli-prefix? if
    s" qwen35-0.8b" s" named reference Brain" 0 cli-cand+
  then
  s" qwen35-27b" a n cli-prefix? if
    s" qwen35-27b" s" named reference Brain" 0 cli-cand+
  then
  a n cli-path-complete ;

Variable cli-registered 0 cli-registered !
: cli-register-commands ( -- )
  cli-registered @ if exit then
  \ Keep the help entry first so the initial discovery menu always shows it.
  s" /help" s" show every command" s" /help"
  ['] cli-help ['] cli-comp-none ['] cli-always 4 false cli-register
  \ Chat
  s" /new" s" start a new conversation" s" /new"
  ['] cli-new-command ['] cli-comp-none ['] cli-always 1 false cli-register
  s" /system" s" set or show the system prompt" s" /system [TEXT]"
  ['] cli-system-command ['] cli-comp-none ['] cli-always 1 false cli-register
  s" /thinking" s" show or set serializer thinking mode" s" /thinking [on|off]"
  ['] cli-thinking-command ['] cli-comp-onoff ['] cli-always 1 false cli-register
  s" /say" s" send text beginning with a slash" s" /say TEXT"
  ['] cli-say-command ['] cli-comp-none ['] cli-always 1 false cli-register
  \ Brain
  s" /load" s" load a supported Brain by name or GGUF path" s" /load [NAME|PATH]"
  ['] cli-load-command ['] cli-comp-load ['] cli-always 2 false cli-register
  s" /load-experimental-27b" s" deprecated alias; /load handles Qwen3.8-27B"
  s" /load-experimental-27b PATH"
  ['] cli-load-experimental-27b-command ['] cli-path-complete ['] cli-always 2 false cli-register
  s" /brains" s" list named reference models and local presence" s" /brains"
  ['] cli-brains ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /unload" s" release Brain and generation state" s" /unload"
  ['] cli-unload ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /info" s" show model and execution information" s" /info"
  ['] cli-info ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /context" s" show usage or set next-load context capacity" s" /context [N]"
  ['] cli-context-command ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /profile" s" Qwen numerical profile (reference is portable)" s" /profile [precision|reference]"
  ['] cli-profile-command ['] cli-comp-profile ['] cli-brain-loaded? 2 false cli-register
  s" /ops" s" show active numerical operations" s" /ops"
  ['] cli-ops ['] cli-comp-none ['] cli-brain-loaded? 2 false cli-register
  s" /graph" s" show or set Metal execution graph (0|1|2|3|4)" s" /graph [0|1|2|3|4|off|ffn|layer|rec|attn]"
  ['] cli-graph-command ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /vsum" s" show or set Metal graph=4 V-accumulation kernel" s" /vsum [incumbent|optimized|auto]"
  ['] cli-vsum-command ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /portable" s" select portable execution" s" /portable"
  ['] cli-portable-command ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /native" s" select compatible native execution" s" /native"
  ['] cli-native-command ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /workers" s" show or set native worker count (1-32)" s" /workers [N]"
  ['] cli-workers-command ['] cli-comp-workers ['] cli-always 2 false cli-register
  s" /strict" s" use the qualified strict-parity native kernels" s" /strict [N]"
  ['] cli-strict-command ['] cli-comp-workers ['] cli-always 2 false cli-register
  s" /gemm" s" select batched GEMM kernels (incumbent or r002)" s" /gemm [incumbent|r002]"
  ['] cli-gemm-command ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /elem" s" select elementwise/norm kernels (incumbent or native)" s" /elem [incumbent|native]"
  ['] cli-elem-command ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /batch" s" show or set prefill batch size (1-32 or seq)" s" /batch [N|seq]"
  ['] cli-batch-command ['] cli-comp-batch ['] cli-always 2 false cli-register
  \ Sampling
  s" /temperature" s" sampling temperature (0 = greedy)" s" /temperature [N]"
  ['] cli-temperature-command ['] cli-comp-none ['] cli-always 3 false cli-register
  s" /top-k" s" probabilistic top-k" s" /top-k [N]"
  ['] cli-top-k-command ['] cli-comp-none ['] cli-always 3 false cli-register
  s" /top-p" s" probabilistic top-p" s" /top-p [N]"
  ['] cli-top-p-command ['] cli-comp-none ['] cli-always 3 false cli-register
  s" /seed" s" RNG seed" s" /seed [N]"
  ['] cli-seed-command ['] cli-comp-none ['] cli-always 3 false cli-register
  s" /max-tokens" s" response limit (default 512)" s" /max-tokens [N]"
  ['] cli-max-tokens-command ['] cli-comp-none ['] cli-always 3 false cli-register
  \ Session
  s" /forth" s" enter the live Forth REPL; chat-resume returns" s" /forth"
  ['] cli-forth ['] cli-comp-none ['] cli-always 4 false cli-register
  s" /stats" s" show or set performance statistics" s" /stats [on|off]"
  ['] cli-stats-command ['] cli-comp-onoff ['] cli-always 4 false cli-register
  s" /reuse" s" show or set incremental state reuse" s" /reuse [on|off]"
  ['] cli-reuse-command ['] cli-comp-onoff ['] cli-always 4 false cli-register
  s" /quit" s" clean shutdown" s" /quit"
  ['] cli-quit-command ['] cli-comp-none ['] cli-always 4 false cli-register
  s" /bye" s" /quit" cli-reg-find cli-register-alias
  1 cli-registered ! ;
cli-register-commands

: cli-dispatch ( a n -- )
  cli-dispatch-n ! cli-dispatch-a !
  cli-dispatch-a @ cli-dispatch-n @ cli-parse
  cli-cmd-n @ 0= if
    cli-dispatch-a @ cli-dispatch-n @ cli-ask exit
  then
  cli-cmd-a @ c@ [char] / <> if
    cli-dispatch-a @ cli-dispatch-n @ cli-ask exit
  then
  cli-cmd$ cli-reg-find dup 0< if
    drop
    cli-style-err ." unknown command: " cli-cmd$ type cli-style-reset
    cli-style-muted ."  (use /help; /say TEXT sends a leading slash)" cli-style-reset cr
    exit
  then
  cli-reg-execute ;
: cli-banner ( -- )
  cr
  cli-style-brand ." FORTHBrain" cli-style-reset cr
  cli-style-muted ." The programmable neural computer." cli-style-reset cr
  cr
  cli-style-muted ." No Brain loaded. Type /help for commands, or /load NAME to begin." cli-style-reset cr
  cr ;
: (cli-read-line) ( -- n ) cli-line CLI-LINE-CAP cli-edit-line ;
: cli-read-line ( -- n )
  cli-interactive @ if
    ['] (cli-read-line) catch ?dup if
      cli-restore-terminal
      throw
    then
  else
    cli-line CLI-LINE-CAP accept
  then ;
: cli-main ( -- )
  cli-init
  cli-banner
  begin
    cli-prompt
    ['] cli-read-line catch ?dup if
      drop cli-restore-terminal cli-unload bye
    else
      dup 0= if drop else
        cli-line swap ['] cli-dispatch catch ?dup if
          >r 2drop r> cli-style-err ." error: " cli-error cli-style-reset cr
        then
      then
    then
  again ;
