\ FORTHBrain standalone interactive CLI (Experiment 009B).
\ Optional application layer. It consumes forthbrain.fs and contains no neural
\ inference logic of its own.

require ../../forthbrain.fs
\ Model-independent conversation state and on-demand chat serializers.
require ../../src/chat-session.fs

4096 constant CLI-LINE-CAP
\ Shared command metadata and the Gforth-based interactive line editor.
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
Create cli-msg 32768 allot
Create cli-ids 4096 cells allot
Create cli-last-prompt 4096 cells allot
Variable cli-last-np 0 cli-last-np !
Create cli-asst CHAT-TURN-CAP allot
Variable cli-asst-len 0 cli-asst-len !
Create cli-path 512 allot
Variable cli-path-len 0 cli-path-len !
FVariable cli-temp 0.8e cli-temp f!
Variable cli-topk 40 cli-topk !
FVariable cli-topp 0.95e cli-topp f!
Variable cli-seed 12345 cli-seed !
Variable cli-max-tokens 32 cli-max-tokens !
Variable cli-load-context 2048 cli-load-context !
Variable cli-scan-a
Variable cli-scan-n
Variable cli-trim-ch
Variable cli-forth-exit 0 cli-forth-exit !
Variable cli-stats 0 cli-stats !
Variable cli-interactive 0 cli-interactive !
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
\ Named reference Brains. The Qwen path may be overridden for a different host.
: cli-qwen-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;
: cli-resolve-path ( a n -- a n )
  { a n }
  a n s" smollm2" str= if
    s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" exit
  then
  a n s" qwen35-0.8b" str= if cli-qwen-path exit then
  a n ;
: cli-term-dumb? ( -- flag )
  s" TERM" getenv dup if s" dumb" str= else 2drop false then ;
: cli-ansi ( -- flag ) stdout isatty cli-term-dumb? 0= and ;
: cli-color-on ( c-addr u -- )
  cli-ansi 0= if 2drop exit then
  27 emit ." [" type ." m" ;
: cli-color-off ( -- ) cli-ansi if 27 emit ." [0m" then ;
: cli-green ( -- ) s" 1;32" cli-color-on ;
: cli-yellow ( -- ) s" 1;33" cli-color-on ;
: cli-red ( -- ) s" 1;31" cli-color-on ;
: cli-xt-name$ ( xt -- c-addr u ) >name name>string ;
: cli-error ( n -- ) error$ type ;
: cli-execution ( -- )
  fb-execution-kind case
    0 of cli-yellow ." PORTABLE / CPU" cli-color-off endof
    2 of cli-green ." NATIVE / NEON" cli-color-off endof
    1 of cli-green ." NATIVE" cli-color-off endof
    3 of cli-red ." FIXTURE (non-production)" cli-color-off endof
    cli-yellow ." UNKNOWN" cli-color-off
  endcase ;
: cli-profile-info ( -- )
  ." profile: " fb-profile$ type
  ."   backend: " cli-execution
  ."   workers: " fb-worker-count . cr ;
: cli-env-off? ( a u -- flag )
  2dup s" 0" str= if 2drop true exit then
  2dup s" off" str= if 2drop true exit then
  2drop false ;
: cli-init ( -- )
  \ Statistics are on by default only for a real terminal. Piped/redirected
  \ output stays plain unless FORTHBRAIN_STATS or /stats explicitly enables it.
  stdin isatty stdout isatty and cli-term-dumb? 0= and cli-interactive !
  cli-interactive @ if 1 cli-stats ! else 0 cli-stats ! then
  s" FORTHBRAIN_STATS" getenv dup if
    cli-env-off? 0= cli-stats !
  else 2drop then
  \ A script-launched Gforth has not cold-loaded the interactive history file.
  cli-interactive @ if history-cold then
  \ Default Brain family. Loading a model re-selects from its GGUF template.
  s" smollm2" chat-select-id drop
  chat-init
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" { a n }
  a cli-path n move  n cli-path-len ! ;
: cli-assistant-reset ( -- ) 0 cli-asst-len ! ;
: cli-emit ( a n -- )
  { a n }
  cli-asst-len @ n + CHAT-TURN-CAP >= if s" assistant output too long" exception throw then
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
: cli-unload ( -- )
  fb-loaded? if
    act-restore
    act-obs-free
    fb-close
  then
  chat-clear
  ." unloaded" cr ;
: cli-chat-select ( -- )
  fb-chat-template dup 0= if 2drop exit then
  ['] chat-select-template catch ?dup if throw then
  if chat-init then ;
\ --- Optional terminal progress and performance statistics -----------------
\ All rendering lives here; the engine only emits generic (phase done total)
\ callbacks. Disabled progress installs no engine callback at all.
Variable cli-old-precision 0 cli-old-precision !
: cli-.f2 ( F: r -- )
  precision cli-old-precision !
  2 to precision f.
  cli-old-precision @ to precision ;
: cli-progress-enabled? ( -- flag ) cli-stats @ cli-interactive @ and ;
: cli-.secs ( us -- ) { us } us s>f 1e6 f/ cli-.f2 ." s" ;
: cli-.rate ( n us -- )
  { n us }
  us 0<= if ." n/a" exit then
  n s>f us s>f 1e6 f/ f/ cli-.f2 ." /s" ;
: cli-prog-clear-line ( -- )
  cli-prog-drawn @ if
    13 emit 27 emit [char] [ emit [char] K emit
    0 cli-prog-drawn !
  then ;
: cli-prog-finalize ( -- )
  cli-prog-drawn @ if cr then
  0 cli-prog-drawn ! ;
: cli-prog-label ( phase -- a u )
  case
    PROGRESS-LOAD          of s" load"     endof
    PROGRESS-LOAD-METADATA of s" metadata" endof
    PROGRESS-LOAD-TENSORS  of s" tensors"  endof
    PROGRESS-TOKENIZE      of s" tokenize" endof
    PROGRESS-PREFILL       of s" prefill"  endof
    PROGRESS-DECODE        of s" generate" endof
    s" progress"
  endcase ;
: cli-prog-bar ( done total -- )
  { done total }
  total 0<= if exit then
  done 0 max total min { d }
  d 100 * total / { pct }
  [char] [ emit
  20 0 do
    i 100 * 20 / pct < if [char] # else [char] - then emit
  loop
  [char] ] emit ;
: cli-prog-draw ( phase done total -- )
  { phase done total | now changed }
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
  13 emit
  phase cli-prog-label type ."  "
  done total cli-prog-bar
  ."  " done . ." /" total .
  total 0> if ."  " done 100 * total / . ." %" then
  ."  " now cli-prog-start @ - cli-.secs
  total 0> done 0> and if
    ."  " done now cli-prog-start @ - cli-.rate
  then
  done 2 >= total 0> and now cli-prog-start @ - 200000 u> and if
    ."  eta "
    total done - s>f
    done s>f
    now cli-prog-start @ - s>f 1e6 f/
    f/ f/ cli-.f2 ." s"
  then
  27 emit [char] [ emit [char] K emit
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
: cli-print-stats ( -- )
  cli-stats @ 0= if exit then
  ." stats: prompt_tokens=" cli-np @ .
  ."  tokenize=" cli-tokenize-us @ cli-.secs
  ."  prefill=" fb-last-prefill-us cli-.secs
  ."  prefill_rate=" cli-np @ fb-last-prefill-us cli-.rate
  ."  ttft=" fb-last-ttft-us cli-.secs cr
  ."        generated=" fb-last-token-count .
  ."  decode=" fb-last-decode-us cli-.secs
  ."  decode_rate=" cli-decode-rate
  ."  engine_total=" fb-last-total-us cli-.secs cr ;

: (cli-load-with) ( a n open-xt -- )
  { a n opener }
  n 512 > if s" model path too long" exception throw then
  fb-loaded? if cli-unload then
  a n cli-load-context @ opener execute
  ['] cli-chat-select catch ?dup if
    fb-close
    throw
  then
  cli-apply-sampler
  n cli-path-len ! a cli-path n move
  cli-green ." model loaded" cli-color-off ." : " cli-path cli-path-len @ type cr
  fb-info
  cli-profile-info
  native-backend-active @ 0= if
    ." note: portable execution is active; generation is much slower." cr
    ."      expect seconds per generated token; keep /max-tokens small." cr
    ."      use /native when compatible native libraries are available." cr
  then
  ." ready. type a message, or /help for commands" cr ;
: cli-load-with ( a n open-xt -- )
  cli-progress-begin
  ['] (cli-load-with) catch ?dup if
    >r cli-progress-abort r>
    ." load failed: " cli-error cr
    exit
  then
  fb-progress-off ;
: cli-load ( a n -- ) cli-resolve-path ['] fb-open cli-load-with ;
: cli-load-experimental-27b ( a n -- )
  dup 0= if 2drop s" /load-experimental-27b requires a GGUF path" exception throw then
  ['] fb-open-experimental-27b cli-load-with ;

: (cli-generate-turn) ( -- )
  cli-msg 32768 chat-build cli-msg-len !
  cli-stats @ if
    ." replay: " chat-turns . ." turns" cr
  then
  utime drop cli-tokenize-us !
  cli-msg cli-msg-len @ cli-ids 4096 fb-tokenize cli-np !
  utime drop cli-tokenize-us @ - cli-tokenize-us !
  cli-ids cli-last-prompt cli-np @ cells move
  cli-np @ cli-last-np !
  cli-np @ cli-max-tokens @ 1- + fb-context-capacity > if
    s" context exhausted: /new or /max-tokens lower" exception throw
  then
  cli-stats @ if
    ." prompt: " cli-np @ . ." tokens" cr
  then
  cr
  cli-assistant-reset
  ['] cli-emit fb-set-emit
  1 fb-set-stream
  cli-ids cli-np @ cli-max-tokens @ fb-generate-tokens drop
  cr
  1 cli-asst cli-asst-len @ chat-add
  cli-print-stats ;
: cli-generate-turn ( -- )
  cli-progress-begin
  ['] (cli-generate-turn) catch ?dup if
    >r cli-progress-abort r> throw
  then
  fb-progress-off ;
: cli-ask ( a n -- )
  { a n }
  fb-loaded? 0= if ." load a Brain first: /load" cr exit then
  chat-turns 2 + CHAT-MAX-TURNS > if
    ." chat history full: /new" cr exit
  then
  0 a n chat-add
  ['] cli-generate-turn catch ?dup if
    chat-pop
    ." generation failed: " cli-error cr
  then ;
: .sampling ( -- )
  ." temperature=" cli-temp f@ f.
  ."  top-k=" cli-topk @ .
  ."  top-p=" cli-topp f@ f.
  ."  seed=" cli-seed @ .
  ."  max_tokens=" cli-max-tokens @ . cr ;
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
    ." thinking: unsupported by " chat-active-id type cr exit
  then
  ." thinking: " cli-.thinking ."  (serializer " chat-active-id type ." )" cr ;
: cli-thinking! ( flag -- )
  { flag }
  CHAT-CAP-THINKING chat-capability? 0= if
    ." thinking: unsupported by " chat-active-id type cr exit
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
: cli-info ( -- )
  fb-loaded? if
    ." status: " cli-green ." loaded" cli-color-off cr
    ." model:  " cli-.path cr
    cli-profile-info
  else
    ." status: " cli-yellow ." no Brain loaded" cli-color-off ."  (use /load)" cr
    ." model:  " cli-.path ."  (not loaded)" cr
  then
  ." chat:   " chat-active-id type
  CHAT-CAP-THINKING chat-capability? if ."   thinking=" cli-.thinking then cr
  fb-loaded? if fb-info then
  ." system: [" chat-system$ type ." ]" cr
  ." turns:  " chat-turns . cr
  .sampling ;
: cli-context ( -- )
  fb-loaded? if
    ." context_used=" fb-context-used . ."  capacity=" fb-context-capacity .
    ."  turns=" chat-turns . ."  max_tokens=" cli-max-tokens @ .
    ."  cache_valid=" fb-cache-valid? if 1 else 0 then . cr
  else
    ." no Brain loaded" cr
  then
  ." next_load_capacity=" cli-load-context @ . cr ;
: cli-context! ( n -- )
  dup 1 < over CGEN-MAX-CONTEXT > or if
    drop s" /context capacity must be in [1, 4096]" exception throw
  then
  cli-load-context !
  cli-context ;
: cli-profile ( -- )
  fb-loaded? 0= if ." no Brain loaded" cr exit then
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
  cli-profile ;
: cli-.exists ( a n -- )
  2dup file-status nip if ."   [missing]" else ."   [present]" then 2drop ;
: cli-brains ( -- )
  ." named reference Brains:" cr
  ."   smollm2      " s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
  2dup type cli-.exists cr
  ."   qwen35-0.8b  " cli-qwen-path 2dup type cli-.exists cr
  ."   /load NAME   or   /load PATH" cr ;
: cli-ops ( -- )
  fb-loaded? 0= if ." no Brain loaded" cr exit then
  arch-ops-info ;
: cli-clear-stack ( -- ) begin depth 0> while drop repeat ;
: cli-clear-fstack ( -- ) begin fdepth 0> while fdrop repeat ;
: chat-resume ( -- ) cli-clear-stack cli-clear-fstack 1 cli-forth-exit ! ;
: cli-forth ( -- )
  0 cli-forth-exit !
  cr
  ." Forth REPL — Brain and conversation retained." cr
  ." Blank lines stay in Forth. Settings: sampling-settings, max-tokens ., 128 max-tokens!" cr
  ." chat-resume returns (and clears the stack); bye exits." cr
  begin cli-forth-exit @ 0= while
    ." forth> "
     cli-line CLI-LINE-CAP ['] accept catch ?dup if
       drop 2drop 1 cli-forth-exit !
    else
      dup 0= if drop else
       cli-line swap ['] evaluate catch ?dup if
           >r 2drop r> ." forth: " cli-error cr
        else
          cli-forth-exit @ 0= if ."  ok" cr then
        then
      then
    then
  repeat
  ." returned to chat" cr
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
  { group | count }
  0 to count
  cli-reg-count @ 0 do
    i cli-reg-group group = i cli-reg-hidden? 0= and if count 1+ to count then
  loop
  count 0= if exit then
  group cli-help-group-name type cr
  group 3 = if
    ."   (defaults: temperature=0.8 top-k=40 top-p=0.95 seed=12345)" cr
  then
  cli-reg-count @ 0 do
    i cli-reg-group group = i cli-reg-hidden? 0= and if
      ."   " i cli-reg-usage 38 cli-.pad i cli-reg-desc type cr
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
  chat-clear fb-reset cli-assistant-reset ." new conversation" cr ;
: cli-system-command ( -- )
  cli-arg-n @ 0= if
    ." system=[" chat-system$ type ." ]" cr
  else
    cli-arg$ chat-system! fb-reset ." system prompt updated" cr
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
: cli-portable-command ( -- )
  fb-use-portable ." portable execution selected" cr ;
: cli-native-command ( -- )
  fb-use-native ." native execution selected" cr ;
: cli-say-command ( -- ) cli-arg$ cli-ask ;
: cli-quit-command ( -- ) cli-unload bye ;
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
: cli-comp-load ( a n -- )
  { a n }
  s" smollm2" a n cli-prefix? if
    s" smollm2" s" named reference Brain" 0 cli-cand+
  then
  s" qwen35-0.8b" a n cli-prefix? if
    s" qwen35-0.8b" s" named reference Brain" 0 cli-cand+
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
  s" /load" s" load a Brain by name or GGUF path" s" /load [NAME|PATH]"
  ['] cli-load-command ['] cli-comp-load ['] cli-always 2 false cli-register
  s" /load-experimental-27b" s" opt in for the exact Qwen3.8-27B Brain"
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
  s" /portable" s" select portable execution" s" /portable"
  ['] cli-portable-command ['] cli-comp-none ['] cli-always 2 false cli-register
  s" /native" s" select compatible native execution" s" /native"
  ['] cli-native-command ['] cli-comp-none ['] cli-always 2 false cli-register
  \ Sampling
  s" /temperature" s" sampling temperature (0 = greedy)" s" /temperature [N]"
  ['] cli-temperature-command ['] cli-comp-none ['] cli-always 3 false cli-register
  s" /top-k" s" probabilistic top-k" s" /top-k [N]"
  ['] cli-top-k-command ['] cli-comp-none ['] cli-always 3 false cli-register
  s" /top-p" s" probabilistic top-p" s" /top-p [N]"
  ['] cli-top-p-command ['] cli-comp-none ['] cli-always 3 false cli-register
  s" /seed" s" RNG seed" s" /seed [N]"
  ['] cli-seed-command ['] cli-comp-none ['] cli-always 3 false cli-register
  s" /max-tokens" s" response limit (default 32)" s" /max-tokens [N]"
  ['] cli-max-tokens-command ['] cli-comp-none ['] cli-always 3 false cli-register
  \ Session
  s" /forth" s" enter the live Forth REPL; chat-resume returns" s" /forth"
  ['] cli-forth ['] cli-comp-none ['] cli-always 4 false cli-register
  s" /stats" s" show or set performance statistics" s" /stats [on|off]"
  ['] cli-stats-command ['] cli-comp-onoff ['] cli-always 4 false cli-register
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
    ." unknown command: " cli-cmd$ type
    ."  (use /help; /say TEXT sends a leading slash)" cr
    exit
  then
  cli-reg-execute ;
: cli-banner ( -- )
  cr
  ." FORTHBrain" cr
  ." programmable neural engine" cr
  cr
  ." No Brain loaded. Type /help for commands, or /load NAME to begin." cr
  ." Qwen portable generation costs seconds per token; set /max-tokens 4-8." cr
  cr ;
: (cli-read-line) ( -- n ) cli-line CLI-LINE-CAP cli-edit-line ;
: cli-read-line ( -- n )
  cli-interactive @ if
    ['] (cli-read-line) catch ?dup if
      cli-menu-clear
      throw
    then
  else
    cli-line CLI-LINE-CAP accept
  then ;
: cli-main ( -- )
  cli-init
  cli-banner
  begin
    ." fb> "
    cli-line CLI-LINE-CAP ['] cli-read-line catch ?dup if
      drop 2drop cli-unload bye
    else
      dup 0= if drop else
        cli-line swap ['] cli-dispatch catch ?dup if
          >r 2drop r> ." error: " cli-error cr
        then
      then
    then
  again ;
