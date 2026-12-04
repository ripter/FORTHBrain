\ FORTHBrain Experiment 009I.3A.1 — centralized CLI terminal theme & capabilities.
\
\ Application-layer presentation only. The core neural engine (`forthbrain.fs`
\ and `src/*`) never loads this file and emits no ANSI sequences.
\
\ Respects:
\   - Non-TTY stdout/stdin (pipes and redirection stay plain text)
\   - TERM=dumb (disables cursor control and colors)
\   - NO_COLOR (https://no-color.org/: non-empty value disables ANSI colors)
\   - 256-color/truecolor vs standard 16-color terminals

4 constant CLI-PROMPT-WIDTH

: cli-substr? ( hay-a hay-u needle-a needle-u -- flag )
  search nip nip ;

: cli-term$ ( -- c-addr u ) s" TERM" getenv ;

: cli-term-dumb? ( -- flag )
  cli-term$ dup 0= if 2drop false else s" dumb" str= then ;

: cli-no-color? ( -- flag )
  s" NO_COLOR" getenv nip 0<> ;

\ Interactive ANSI cursor movement / line clearing requires both stdin and
\ stdout on a real non-dumb terminal.
: cli-tty-ansi? ( -- flag )
  stdin isatty stdout isatty and cli-term-dumb? 0= and ;

\ Color styling requires a non-dumb TTY stdout and no non-empty NO_COLOR.
: cli-color? ( -- flag )
  stdout isatty cli-term-dumb? 0= and cli-no-color? 0= and ;

: cli-256color? ( -- flag )
  s" COLORTERM" getenv { ca cu }
  cu if
    ca cu s" truecolor" cli-substr? if true exit then
    ca cu s" 24bit"     cli-substr? if true exit then
  then
  cli-term$ { ta tu }
  tu 0= if false exit then
  ta tu s" 256color"  cli-substr? if true exit then
  ta tu s" kitty"     cli-substr? if true exit then
  ta tu s" ghostty"   cli-substr? if true exit then
  ta tu s" wezterm"   cli-substr? if true exit then
  ta tu s" alacritty" cli-substr? if true exit then
  ta tu s" foot"      cli-substr? if true exit then
  ta tu s" rio"       cli-substr? if true exit then
  false ;

: cli-term-cols ( -- n )
  cols dup 0<= if drop 80 then ;

: cli-term-rows ( -- n )
  rows dup 0<= if drop 24 then ;

\ Base-independent decimal formatting so `/forth` base changes cannot corrupt CSI.
: cli-dec. ( n -- )
  base @ >r decimal 0 .r r> base ! ;

: cli-csi ( -- )
  27 emit [char] [ emit ;

: cli-sgr ( c-addr u -- )
  cli-color? 0= if 2drop exit then
  cli-csi type [char] m emit ;

: cli-style-reset ( -- )
  cli-color? if cli-csi [char] 0 emit [char] m emit then ;

\ Semantic theme roles:
\   brand / prompt / cmd : mint & cyan
\   select               : crisp white on cobalt blue highlight bar
\   muted                : neutral gray (descriptions, hints, telemetry)
\   ok                   : green
\   warn                 : amber / yellow (experimental & portable notices)
\   err                  : red
: cli-style-brand ( -- )
  cli-256color? if s" 1;38;5;49" else s" 1;36" then cli-sgr ;

: cli-style-prompt ( -- )
  cli-256color? if s" 1;38;5;43" else s" 1;36" then cli-sgr ;

: cli-style-cmd ( -- )
  cli-256color? if s" 38;5;44" else s" 36" then cli-sgr ;

: cli-style-heading ( -- )
  cli-256color? if s" 1;38;5;44" else s" 1;36" then cli-sgr ;

: cli-style-select ( -- )
  cli-256color? if s" 1;97;48;5;25" else s" 1;97;44" then cli-sgr ;

: cli-style-muted ( -- )
  cli-256color? if s" 38;5;245" else s" 2" then cli-sgr ;

: cli-style-ok ( -- )
  cli-256color? if s" 1;38;5;41" else s" 1;32" then cli-sgr ;

: cli-style-warn ( -- )
  cli-256color? if s" 1;38;5;214" else s" 1;33" then cli-sgr ;

: cli-style-err ( -- )
  cli-256color? if s" 1;38;5;203" else s" 1;31" then cli-sgr ;

\ Backwards-compatible short aliases used in cli.fs.
: cli-ansi ( -- flag ) cli-color? ;
: cli-color-on ( c-addr u -- ) cli-sgr ;
: cli-color-off ( -- ) cli-style-reset ;
: cli-green ( -- ) cli-style-ok ;
: cli-yellow ( -- ) cli-style-warn ;
: cli-red ( -- ) cli-style-err ;

\ ANSI cursor movement and line/screen erase primitives (TTY-only).
: cli-cuu ( n -- )
  cli-tty-ansi? 0= if drop exit then
  dup 0> if cli-csi cli-dec. [char] A emit else drop then ;

: cli-cud ( n -- )
  cli-tty-ansi? 0= if drop exit then
  dup 0> if cli-csi cli-dec. [char] B emit else drop then ;

: cli-cuf ( n -- )
  cli-tty-ansi? 0= if drop exit then
  dup 0> if cli-csi cli-dec. [char] C emit else drop then ;

: cli-el0 ( -- )
  cli-tty-ansi? if cli-csi [char] 0 emit [char] K emit then ;

: cli-el2 ( -- )
  cli-tty-ansi? if cli-csi [char] 2 emit [char] K emit then ;

: cli-ed0 ( -- )
  cli-tty-ansi? if cli-csi [char] 0 emit [char] J emit then ;

: cli-clear-screen ( -- )
  cli-tty-ansi? if cli-csi ." 2J" cli-csi [char] H emit then ;

\ UTF-8 / wide-character-aware clipping to at most `maxc` display columns.
\ Never splits a UTF-8 codepoint and returns the exact display width emitted.
: cli-type-clip { a u maxc | p endp w cw }
  maxc 0<= u 0<= or if 0 exit then
  a to p  a u + to endp  0 to w
  begin p endp < while
    p xc@+ { nextp xc }
    xc xc-width 0 max to cw
    w cw + maxc > if w exit then
    p nextp p - endp p - min type
    w cw + to w
    nextp to p
  repeat
  w ;

: cli-prompt ( -- )
  cli-style-prompt ." fb> " cli-style-reset ;

: cli-forth-prompt ( -- )
  cli-style-prompt ." forth> " cli-style-reset ;
