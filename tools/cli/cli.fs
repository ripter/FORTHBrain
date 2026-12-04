\ FORTHBrain standalone interactive CLI (Experiment 009B).
\ Optional application layer. It consumes forthbrain.fs and contains no neural
\ inference logic of its own.

require ../../forthbrain.fs
\ Model-independent conversation state and on-demand chat serializers.
require ../../src/chat-session.fs

4096 constant CLI-LINE-CAP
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

: cli-trim ( a n -- a n )
  begin dup 0> while
    2dup + 1- c@ cli-trim-ch !
    cli-trim-ch @ bl = cli-trim-ch @ 9 = or cli-trim-ch @ 10 = or cli-trim-ch @ 13 = or if 1- else exit then
  repeat ;
: cli-prefix? ( a1 u1 a2 u2 -- flag )
  { a1 u1 a2 u2 } u1 u2 < if false else a1 a2 u2 compare 0= then ;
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
: cli-ansi ( -- ) stdout isatty 0= if 0 else 1 then ;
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
: cli-init ( -- )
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
: cli-load-with ( a n open-xt -- )
  { a n opener }
  n 512 > if s" model path too long" exception throw then
  fb-loaded? if cli-unload then
  a n cli-load-context @ opener catch ?dup if
    >r 2drop drop r>
    ." load failed: " cli-error cr
    exit
  then
  ['] cli-chat-select catch ?dup if
    fb-close
    ." load failed: " cli-error cr
    exit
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
: cli-load ( a n -- ) cli-resolve-path ['] fb-open cli-load-with ;
: cli-load-experimental-27b ( a n -- )
  dup 0= if 2drop s" /load-experimental-27b requires a GGUF path" exception throw then
  ['] fb-open-experimental-27b cli-load-with ;
: cli-generate-turn ( -- )
  cli-msg 32768 chat-build cli-msg-len !
  cli-msg cli-msg-len @ cli-ids 4096 fb-tokenize cli-np !
  cli-ids cli-last-prompt cli-np @ cells move
  cli-np @ cli-last-np !
  cli-np @ cli-max-tokens @ 1- + fb-context-capacity > if
    s" context exhausted: /new or /max-tokens lower" exception throw
  then
  cr
  cli-assistant-reset
  ['] cli-emit fb-set-emit
  1 fb-set-stream
  cli-ids cli-np @ cli-max-tokens @ fb-generate-tokens drop
  cr
  1 cli-asst cli-asst-len @ chat-add ;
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
: cli-help ( -- )
  cr
  ." Chat" cr
  ."   /new               start a new conversation" cr
  ."   /system TEXT       set system prompt" cr
  ."   /thinking [on|off] show or set serializer-supported thinking mode" cr
  ."   /say TEXT          send text beginning with a slash" cr
  cr
  ." Brain" cr
  ."   /load [NAME|PATH]  load a Brain: smollm2, qwen35-0.8b, or a GGUF path" cr
  ."   /load-experimental-27b PATH  opt in for the exact Qwen3.8-27B Brain" cr
  ."   /brains            list named reference models and local presence" cr
  ."   /unload            release Brain and generation state" cr
  ."   /info              model/execution information" cr
  ."   /context [N]       show usage or set context capacity for the next load" cr
  ."   /profile [precision|reference]  Qwen numerical profile (reference is portable)" cr
  ."   /ops               active numerical operations" cr
  ."   /portable          select portable execution" cr
  ."   /native            select compatible native execution" cr
  cr
  ." Sampling (defaults: temperature=0.8 top-k=40 top-p=0.95 seed=12345)" cr
  ."   /temperature N     sampling temperature (0 = greedy)" cr
  ."   /top-k N           probabilistic top-k" cr
  ."   /top-p N           probabilistic top-p" cr
  ."   /seed N            RNG seed" cr
  ."   /max-tokens N      response limit (default 32; use 4-8 with qwen35)" cr
  ."   (omit N on any sampling command to show current values)" cr
  cr
  ." Session" cr
  ."   /forth             enter the live Forth REPL; chat-resume returns" cr
  ."   /help              show this help" cr
  ."   /quit, /bye        clean shutdown" cr
  cr ;
: cli-command-id ( -- id )
  cli-cmd-n @ 0= if 0 exit then
  cli-cmd-a @ c@ [char] / <> if 0 exit then
  cli-cmd$ s" /help" str= if 1 exit then
  cli-cmd$ s" /load" str= if 2 exit then
  cli-cmd$ s" /unload" str= if 3 exit then
  cli-cmd$ s" /info" str= if 4 exit then
  cli-cmd$ s" /new" str= if 5 exit then
  cli-cmd$ s" /system" str= if 6 exit then
  cli-cmd$ s" /temperature" str= if 7 exit then
  cli-cmd$ s" /top-k" str= if 8 exit then
  cli-cmd$ s" /top-p" str= if 9 exit then
  cli-cmd$ s" /seed" str= if 10 exit then
  cli-cmd$ s" /max-tokens" str= if 11 exit then
  cli-cmd$ s" /context" str= if 12 exit then
  cli-cmd$ s" /ops" str= if 13 exit then
  cli-cmd$ s" /portable" str= if 14 exit then
  cli-cmd$ s" /native" str= if 15 exit then
  cli-cmd$ s" /forth" str= if 16 exit then
  cli-cmd$ s" /say" str= if 17 exit then
  cli-cmd$ s" /quit" str= if 18 exit then
  cli-cmd$ s" /bye" str= if 18 exit then
  cli-cmd$ s" /thinking" str= if 19 exit then
  cli-cmd$ s" /brains" str= if 20 exit then
  cli-cmd$ s" /load-experimental-27b" str= if 21 exit then
  cli-cmd$ s" /profile" str= if 22 exit then
  -1 ;
: cli-dispatch ( a n -- )
  cli-dispatch-n ! cli-dispatch-a !
  cli-dispatch-a @ cli-dispatch-n @ cli-parse
  cli-command-id
  case
    0 of cli-dispatch-a @ cli-dispatch-n @ cli-ask endof
    1 of cli-help endof
    2 of cli-arg-n @ 0= if cli-path cli-path-len @ cli-load else cli-arg$ cli-load then endof
    3 of cli-unload endof
    4 of cli-info endof
    5 of chat-clear fb-reset cli-assistant-reset ." new conversation" cr endof
    6 of cli-arg-n @ 0= if ." system=[" chat-system$ type ." ]" cr else cli-arg$ chat-system! fb-reset ." system prompt updated" cr then endof
    7 of cli-arg-n @ 0= if .sampling else cli-arg-f temperature! .sampling then endof
    8 of cli-arg-n @ 0= if .sampling else cli-arg-u top-k! .sampling then endof
    9 of cli-arg-n @ 0= if .sampling else cli-arg-f top-p! .sampling then endof
    10 of cli-arg-n @ 0= if .sampling else cli-arg-u sampling-seed! .sampling then endof
    11 of cli-arg-n @ 0= if .sampling else cli-arg-u max-tokens! .sampling then endof
    12 of cli-arg-n @ 0= if cli-context else cli-arg-u cli-context! then endof
    13 of cli-ops endof
    14 of fb-use-portable ." portable execution selected" cr endof
    15 of fb-use-native ." native execution selected" cr endof
    16 of cli-forth endof
    17 of cli-arg$ cli-ask endof
    18 of cli-unload bye endof
    19 of cli-arg-n @ 0= if cli-thinking else cli-thinking-arg cli-thinking! then endof
    20 of cli-brains endof
    21 of cli-arg$ cli-load-experimental-27b endof
    22 of cli-profile-command endof
    ." unknown command: " cli-cmd$ type ."  (use /help; /say TEXT sends a leading slash)" cr
  endcase ;
: cli-banner ( -- )
  cr
  ." FORTHBrain" cr
  ." programmable neural engine" cr
  cr
  ."   /load qwen35-0.8b   load the Qwen3.5-0.8B reference Brain" cr
  ."   /load smollm2       load the SmolLM2 reference Brain" cr
  ."   /load-experimental-27b PATH  opt in to experimental Qwen3.8-27B chat" cr
  ."   /brains             show named reference models" cr
  ."   /help               show every command" cr
  ."   /forth              live Forth; chat-resume returns" cr
  ."   /quit, /bye         exit" cr
  cr
  ." No Brain loaded. Type /load qwen35-0.8b, /load smollm2, or /help." cr
  ." Qwen portable generation costs seconds per token; set /max-tokens 4-8." cr
  cr ;
: cli-main ( -- )
  cli-init
  cli-banner
  begin
    ." fb> "
    cli-line CLI-LINE-CAP ['] accept catch ?dup if
      drop 2drop cli-unload bye
    else
      dup 0= if drop else
        cli-line swap ['] cli-dispatch catch ?dup if
          >r 2drop r> ." error: " cli-error cr
        then
      then
    then
  again ;
