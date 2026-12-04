\ FORTHBrain Experiment 009I.3A — interactive chat line editing and completion.
\
\ Reuses Gforth's existing line-editor kernel (`everyline`, `decode`, `ekey`,
\ history, cursor movement, UTF-8 editing) and adds a small slash-command menu.
\ Ordinary text is still handled entirely by Gforth's editor; the menu only
\ intercepts Tab, Escape and Up/Down while it is visible. Enter always submits
\ the text that is actually in the line buffer; selecting a candidate never
\ executes a command by itself.
\
\ Terminal decorations are emitted only when both stdin and stdout are TTYs and
\ the caller has enabled the menu. Redirected input uses the standard `accept`
\ path in the CLI.

require cli-registry.fs

Variable cli-edit-max  0 cli-edit-max !
Variable cli-edit-span 0 cli-edit-span !
Variable cli-edit-addr 0 cli-edit-addr !
Variable cli-edit-pos  0 cli-edit-pos !

Variable cli-menu-active    0 cli-menu-active !
Variable cli-menu-kind      0 cli-menu-kind !   \ 1=command names, 2=arguments
Variable cli-menu-sel       0 cli-menu-sel !
Variable cli-menu-arg-start 0 cli-menu-arg-start !
Variable cli-menu-drawn     0 cli-menu-drawn !

Create cli-path-entry 1024 allot
Create cli-path-full  2048 allot

: cli-edit-state! ( max span addr pos -- )
  cli-edit-pos ! cli-edit-addr ! cli-edit-span ! cli-edit-max ! ;
: cli-edit-state@ ( -- max span addr pos )
  cli-edit-max @ cli-edit-span @ cli-edit-addr @ cli-edit-pos @ ;

: cli-path-join { dir-a dir-n ent-a ent-n is-dir -- full-a full-n }
  dir-n ent-n + is-dir if 1 else 0 then + { len }
  len 2048 > if 0 0 exit then
  dir-a cli-path-full dir-n move
  ent-a cli-path-full dir-n + ent-n move
  is-dir if [char] / cli-path-full len + c! len 1+ to len then
  cli-path-full len ;

: cli-dir? { a n | wdir wior }
  a n open-dir to wior to wdir
  wior if false else wdir close-dir throw true then ;

: cli-path-complete { arg-a arg-n | slash open-a open-n prefix-a prefix-n
                       base-a base-n handle u2 flag wior }
  -1 to slash
  arg-n 0 ?do
    arg-a i + c@ [char] / = if i to slash then
  loop
  slash 0>= if
    arg-a to prefix-a
    slash 1+ to prefix-n
    arg-a to open-a
    slash 1+ to open-n
    arg-a slash 1+ + to base-a
    arg-n slash 1+ - to base-n
  else
    0 to prefix-a  0 to prefix-n
    s" ." over to open-a to open-n
    arg-a to base-a  arg-n to base-n
  then
  open-a open-n open-dir to wior to handle
  wior if exit then
  begin
    cli-path-entry 1024 handle read-dir to wior to flag to u2
    wior if handle close-dir drop wior throw then
    flag
  while
    u2 0> if
      cli-path-entry u2 s" ." str= 0=
      cli-path-entry u2 s" .." str= 0= and if
        cli-path-entry u2 base-a base-n cli-prefix? if
          cli-path-entry c@ [char] . <>
          base-n 0> base-a c@ [char] . = and or if
            cli-path-entry u2 cli-dir? { is-dir }
            prefix-a prefix-n cli-path-entry u2 is-dir cli-path-join { ca cn }
            cn 0> cn CLI-CAND-CAP <= and if
              ca cn
              is-dir if s" directory" else s" file" then
              is-dir cli-cand+
            then
          then
        then
      then
    then
    cli-cand-count @ CLI-MAX-CAND >= if
      handle close-dir drop exit
    then
  repeat
  handle close-dir throw ;

: cli-menu-clear ( -- )
  cli-menu-active @ cli-menu-drawn @ or if
    stdout isatty if
      save-cursor-position
      cr 0 erase-display
      restore-cursor-position
    then
  then
  0 cli-menu-active !  0 cli-menu-sel !
  0 cli-menu-drawn ! ;

: cli-menu-desc-len ( u -- u' ) cols 34 - 0 max min ;

: cli-menu-draw ( -- )
  cli-menu-active @ 0= if cli-menu-clear exit then
  cli-cand-count @ 0= if cli-menu-clear exit then
  stdout isatty 0= if exit then
  save-cursor-position
  cr
  cli-menu-sel @ 8 - 0 max { start }
  cli-cand-count @ start - 8 min { n }
  n 0 do
    start i + { idx }
    idx cli-menu-sel @ = if ." > " else ."   " then
    idx cli-cand@ { ta tu da du flag }
    ta tu type
    tu 28 < if 28 tu - spaces else 2 spaces then
    da du cli-menu-desc-len type
    cr
  loop
  cli-cand-count @ n > if
    ."   ... " cli-cand-count @ n - . ." more" cr
  then
  0 erase-display
  restore-cursor-position
  n cli-menu-drawn ! ;

: cli-menu-up ( -- )
  cli-menu-sel @ 0> if -1 cli-menu-sel +! then cli-menu-draw ;
: cli-menu-down ( -- )
  cli-menu-sel @ 1+ cli-cand-count @ < if 1 cli-menu-sel +! then cli-menu-draw ;

: cli-menu-build-commands ( a n -- )
  { a n }
  cli-cand-reset
  cli-reg-count @ 0 do
    i cli-reg-hidden? 0= if
      i cli-reg-name a n cli-prefix? if
        i cli-reg-available? if
          i cli-reg-name i cli-reg-desc 0 cli-cand+
        then
      then
    then
  loop
  1 cli-menu-kind ! ;

: cli-menu-build-args ( -- )
  cli-edit-addr @ cli-edit-span @ bl scan nip 0= if
    cli-cand-reset exit
  then
  cli-edit-addr @ cli-edit-span @ bl scan drop 1+
  cli-edit-addr @ - { start }
  start cli-menu-arg-start !
  cli-edit-addr @ start + cli-edit-span @ start - -trailing { a n }
  cli-edit-addr @ start 1- cli-reg-find { idx }
  cli-cand-reset
  idx 0>= if
    a n idx cli-reg-comp execute
    2 cli-menu-kind !
  then ;

: cli-menu-auto? ( -- flag )
  cli-edit-span @ 0>
  cli-edit-addr @ c@ [char] / = and
  cli-edit-addr @ cli-edit-span @ bl scan nip 0= and ;

: cli-menu-refresh ( -- )
  cli-menu-active @ if
    cli-menu-kind @ 2 = if
      cli-menu-build-args
      cli-cand-count @ 0> if cli-menu-draw else cli-menu-clear then
    else
      cli-menu-auto? if
        cli-edit-addr @ cli-edit-span @ cli-menu-build-commands
        cli-cand-count @ 0> if cli-menu-draw else cli-menu-clear then
      else cli-menu-clear then
    then
  else
    cli-menu-auto? if
      cli-edit-addr @ cli-edit-span @ cli-menu-build-commands
      cli-cand-count @ 0> if
        0 cli-menu-sel !
        1 cli-menu-kind !
        1 cli-menu-active !
        cli-menu-draw
      else cli-menu-clear then
    else cli-menu-clear then
  then ;

: cli-menu-complete-command { idx }
  idx cli-cand@ { ta tu da du flag }
  tu CLI-LINE-CAP >= if exit then
  ta cli-edit-addr @ tu move
  tu cli-edit-span !  tu cli-edit-pos !
  tu CLI-LINE-CAP < if
    bl cli-edit-addr @ tu + c!
    tu 1+ cli-edit-span !  tu 1+ cli-edit-pos !
  then
  cli-edit-state@ edit-update cli-edit-state!
  cli-menu-clear ;

: cli-menu-complete-arg { idx }
  idx cli-cand@ { ta tu da du flag }
  cli-menu-arg-start @ { start }
  start tu + CLI-LINE-CAP > if exit then
  ta cli-edit-addr @ start + tu move
  start tu + cli-edit-span !
  start tu + cli-edit-pos !
  flag 0= if
    start tu + CLI-LINE-CAP < if
      bl cli-edit-addr @ start + tu + c!
      start tu + 1+ cli-edit-span !
      start tu + 1+ cli-edit-pos !
    then
  then
  cli-edit-state@ edit-update cli-edit-state!
  cli-menu-clear ;

: cli-menu-tab ( -- )
  cli-menu-active @ if
    cli-menu-kind @ 1 = if
      cli-menu-sel @ cli-menu-complete-command
    else
      cli-menu-sel @ cli-menu-complete-arg
    then
  else
    cli-menu-auto? if
      cli-edit-addr @ cli-edit-span @ cli-menu-build-commands
      cli-cand-count @ 1 = if
        0 cli-menu-complete-command
      else
        cli-cand-count @ 0> if
          0 cli-menu-sel !
          1 cli-menu-kind !
          1 cli-menu-active !
          cli-menu-draw
        else bell then
      then
    else
      cli-menu-build-args
      cli-cand-count @ 1 = if
        0 cli-menu-complete-arg
      else
        cli-cand-count @ 0> if
          0 cli-menu-sel !
          2 cli-menu-kind !
          1 cli-menu-active !
          cli-menu-draw
        else bell then
      then
    then
  then ;

: cli-menu-key? ( key -- handled? )
  { key }
  cli-menu-active @ if
    key k-up = if cli-menu-up true exit then
    key k-down = if cli-menu-down true exit then
    key #tab = key k-tab = or if cli-menu-tab true exit then
    key #esc = if cli-menu-clear true exit then
    key #cr = key #lf = or if cli-menu-clear false exit then
    false
  else
    key #tab = key k-tab = or if cli-menu-tab true exit then
    false
  then ;

: (cli-edit-line) ( c-addr max -- n )
  { buf max | key done }
  max cli-edit-max !  buf cli-edit-addr !
  0 cli-edit-span !  0 cli-edit-pos !
  everyline
  cli-edit-state@ edit-update cli-edit-state!
  cli-menu-clear
  false to done
  begin done 0= while
    ekey to key
    key cli-menu-key? if
      \ handled by the menu
    else
      cli-edit-state@ key decode
      if
        2drop 2drop true to done
      else
        cli-edit-state!
        cli-menu-refresh
      then
    then
  repeat
  cli-menu-clear
  cli-edit-span @ ;

: cli-edit-line ( c-addr max -- n ) (cli-edit-line) ;
