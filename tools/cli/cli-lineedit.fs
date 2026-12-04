\ FORTHBrain Experiment 009I.3A.1 — coordinate-tracked line editor & popup menu.
\
\ Reuses Gforth's line-editing state machine (`everyline`, `decode`, `ekey`,
\ UTF-8 movement, kill/yank, and command history) while assigning 100% of screen
\ rendering and cursor positioning during chat input to a single unified
\ renderer (`cli-ui-render`).
\
\ Why unified rendering is required:
\   1. `ESC 7` / `ESC 8` (DECSC/DECRC) save absolute viewport coordinates that
\      become stale whenever emitting newlines near the bottom of a terminal
\      scrolls the viewport, causing repeated menus to accumulate in scrollback.
\   2. Gforth's default `xedit-update` assumes column 0 has no prompt prefix and
\      knows nothing about an inline popup menu beneath the edited line.
\
\ During `cli-edit-line`, `edit-update` is bound to a no-op and restored via
\ `catch` cleanup on every exit path so `/forth` REPL `accept` remains untouched.
\ All cursor motion uses relative row deltas (`\e[<n>A`) and column 0 + `\e[<n>C`
\ offsets from a tracked `(row, col)` state anchored at Prompt Row 0.

require cli-theme.fs
require cli-registry.fs

Variable cli-edit-max  0 cli-edit-max !
Variable cli-edit-span 0 cli-edit-span !
Variable cli-edit-addr 0 cli-edit-addr !
Variable cli-edit-pos  0 cli-edit-pos !

Variable cli-menu-active    0 cli-menu-active !
Variable cli-menu-dismissed 0 cli-menu-dismissed !
Variable cli-menu-kind      0 cli-menu-kind !   \ 1=command names, 2=arguments
Variable cli-menu-sel       0 cli-menu-sel !
Variable cli-menu-scroll    0 cli-menu-scroll !
Variable cli-menu-arg-start 0 cli-menu-arg-start !

\ Tracked terminal coordinates relative to Prompt Row 0.
Variable cli-cur-row       0 cli-cur-row !
Variable cli-cur-col       0 cli-cur-col !
Variable cli-old-end-row   0 cli-old-end-row !
Variable cli-old-menu-rows 0 cli-old-menu-rows !
Variable cli-prev-cols     0 cli-prev-cols !
Variable cli-prev-rows     0 cli-prev-rows !
Variable cli-saved-update  0 cli-saved-update !
Variable cli-edit-active   0 cli-edit-active !

Create cli-path-entry  1024 allot
Create cli-path-full   2048 allot
Create cli-edit-snap   CLI-LINE-CAP allot
Variable cli-snap-len  0 cli-snap-len !

: cli-noop-update ( span addr pos -- span addr pos ) ;

: cli-edit-state! ( max span addr pos -- )
  cli-edit-pos ! cli-edit-addr ! cli-edit-span ! cli-edit-max ! ;
: cli-edit-state@ ( -- max span addr pos )
  cli-edit-max @ cli-edit-span @ cli-edit-addr @ cli-edit-pos @ ;

: cli-snap-save ( -- )
  cli-edit-span @ 0 max CLI-LINE-CAP min { n }
  cli-edit-addr @ cli-edit-snap n move
  n cli-snap-len ! ;

: cli-snap-changed? ( -- flag )
  cli-edit-span @ cli-snap-len @ <> if true exit then
  cli-edit-addr @ cli-snap-len @ cli-edit-snap cli-snap-len @ compare 0<> ;

\ --- Filesystem path completion --------------------------------------------

: cli-path-join-raw { dir-a dir-n ent-a ent-n -- full-a full-n }
  dir-n ent-n + { len }
  len 2047 > if 0 0 exit then
  dir-a cli-path-full dir-n move
  ent-a cli-path-full dir-n + ent-n move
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
    s" ." to open-n to open-a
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
            prefix-a prefix-n cli-path-entry u2 cli-path-join-raw { ca cn }
            cn 0> if
              ca cn cli-dir? { is-dir }
              is-dir if
                [char] / ca cn + c!
                cn 1+ to cn
              then
              cn CLI-CAND-CAP <= if
                ca cn
                is-dir if s" directory" else s" file" then
                is-dir cli-cand+
              then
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

\ --- Candidate list construction -------------------------------------------

: cli-menu-clamp-sel ( -- )
  cli-cand-count @ 0<= if
    0 cli-menu-sel !  0 cli-menu-scroll !  exit
  then
  cli-menu-sel @ 0 max cli-cand-count @ 1- min cli-menu-sel ! ;

: cli-menu-build-commands ( a n -- )
  { a n }
  cli-cand-reset
  cli-reg-count @ 0 ?do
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

\ --- Unified input + popup menu renderer -----------------------------------

: cli-wrap-coords { len w -- row col exact-wrap }
  0 CLI-PROMPT-WIDTH cli-edit-addr @ len w +x-lines+rest { lines rest }
  rest w = if
    lines 1+ 0 true
  else
    lines rest false
  then ;

: cli-menu-name-col ( maxw -- namew )
  dup 66 >= if drop 26 exit then
  dup 46 >= if drop 24 exit then
  dup 34 >= if drop 16 exit then
  2 - 1 max ;

: cli-menu-draw-row { idx maxw | namew barw nw used pad1 dw }
  maxw 4 < if
    idx cli-menu-sel @ = if s" >" else s"  " then maxw cli-type-clip drop exit
  then
  maxw cli-menu-name-col to namew
  maxw 74 min to barw
  idx cli-cand@ { ta tu da du flag }
  idx cli-menu-sel @ = if
    cli-style-select
    ." > "
    ta tu maxw 2 - cli-type-clip to nw
    2 nw + to used
    nw namew < if
      namew nw - barw used - 0 max min to pad1
      pad1 spaces  used pad1 + to used
    else
      barw used - 4 > if 2 spaces  used 2 + to used then
    then
    barw used - 4 >= du 0> and if
      da du barw used - cli-type-clip to dw
      used dw + to used
    then
    barw used > if barw used - spaces then
    cli-style-reset
  else
    ."   "
    cli-style-cmd
    ta tu maxw 2 - cli-type-clip to nw
    cli-style-reset
    2 nw + to used
    nw namew < if
      namew nw - maxw used - 0 max min to pad1
      pad1 spaces  used pad1 + to used
    else
      maxw used - 4 > if 2 spaces  used 2 + to used then
    then
    maxw used - 4 >= du 0> and if
      cli-style-muted
      da du maxw used - cli-type-clip drop
      cli-style-reset
    then
  then ;

: cli-menu-draw-footer { rem maxw }
  maxw 8 < if exit then
  cli-style-muted
  rem maxw [: { rem maxw }
    ."   ... " rem cli-dec. ."  more"
    maxw 58 >= if ."   (Up/Down select, Tab complete, Esc dismiss)" then
  ;] $tmp maxw cli-type-clip drop
  cli-style-reset ;

: cli-menu-layout { end-row h -- vis has-footer menu-rows }
  cli-menu-active @ 0= cli-cand-count @ 0<= or if
    0 0 0 exit
  then
  h end-row 1+ - { avail }
  avail 3 >= if avail 1- to avail then
  avail 0 max to avail
  avail 0= if 0 0 0 exit then
  0 { vis }
  0 { has-footer }
  cli-cand-count @ 8 <= cli-cand-count @ avail <= and if
    cli-cand-count @ to vis
    0 to has-footer
  else
    avail 2 >= if
      8 avail 1- min cli-cand-count @ min to vis
      cli-cand-count @ vis > if 1 else 0 then to has-footer
    else
      1 to vis
      0 to has-footer
    then
  then
  cli-menu-clamp-sel
  cli-menu-sel @ cli-menu-scroll @ < if
    cli-menu-sel @ cli-menu-scroll !
  then
  cli-menu-sel @ cli-menu-scroll @ vis + >= if
    cli-menu-sel @ vis - 1+ 0 max cli-menu-scroll !
  then
  cli-menu-scroll @ 0 max cli-cand-count @ vis - 0 max min cli-menu-scroll !
  vis has-footer vis has-footer + ;

: cli-ui-render ( -- )
  cli-tty-ansi? 0= cli-edit-active @ 0= or if exit then
  cli-term-cols { w }
  cli-term-rows { h }
  w 1- 1 max { maxw }
  \ If terminal geometry changed since the previous draw, clear from Prompt Row 0
  \ downward before re-laying out so wrapped rows and menu fit the new viewport.
  w cli-prev-cols @ <> h cli-prev-rows @ <> or if
    cli-cur-row @ cli-cuu  13 emit  cli-ed0
    0 cli-cur-row !  0 cli-old-end-row !  0 cli-old-menu-rows !
    w cli-prev-cols !  h cli-prev-rows !
  then
  cli-edit-span @ w cli-wrap-coords { end-row end-col exact-wrap }
  cli-edit-pos @  w cli-wrap-coords drop { pos-row pos-col }
  end-row h cli-menu-layout { vis has-footer new-menu-rows }

  \ 1. Move to Prompt Row 0, Column 0.
  cli-cur-row @ cli-cuu  13 emit
  cli-old-end-row @ 0> if cli-el2 then

  \ 2. Redraw prompt and active input buffer.
  cli-prompt
  cli-edit-addr @ cli-edit-span @ type
  exact-wrap if 13 emit 10 emit then
  cli-el0

  \ 3. Draw visible menu items + optional overflow footer beneath input.
  vis 0 ?do
    13 emit 10 emit cli-el2
    cli-menu-scroll @ i + maxw cli-menu-draw-row
  loop
  has-footer if
    13 emit 10 emit cli-el2
    cli-cand-count @ vis - maxw cli-menu-draw-footer
  then

  \ 4. Erase any stale rows left over from a longer input or taller menu.
  cli-old-end-row @ cli-old-menu-rows @ + { old-bottom }
  end-row new-menu-rows + { new-bottom }
  old-bottom new-bottom > if
    old-bottom new-bottom - 0 ?do
      13 emit 10 emit cli-el2
    loop
  then
  old-bottom new-bottom max { drawn-bottom }

  \ 5. Return cursor to exact editing position `(pos-row, pos-col)`.
  drawn-bottom pos-row - cli-cuu
  13 emit
  pos-col cli-cuf
  outfile-id flush-file drop

  pos-row cli-cur-row !
  pos-col cli-cur-col !
  end-row cli-old-end-row !
  new-menu-rows cli-old-menu-rows !
  w cli-prev-cols !
  h cli-prev-rows ! ;

: cli-menu-clear ( -- )
  0 cli-menu-active !
  0 cli-menu-sel !
  0 cli-menu-scroll !
  cli-edit-active @ if
    cli-ui-render
  else
    cli-old-menu-rows @ 0> cli-tty-ansi? and if
      cli-old-menu-rows @ 0 ?do 13 emit 10 emit cli-el2 loop
      cli-old-menu-rows @ cli-cuu  13 emit
      0 cli-old-menu-rows !
      outfile-id flush-file drop
    then
  then ;

\ --- Menu navigation & completion actions ----------------------------------

: cli-menu-up ( -- )
  cli-menu-sel @ 0> if -1 cli-menu-sel +! then
  cli-ui-render ;

: cli-menu-down ( -- )
  cli-menu-sel @ 1+ cli-cand-count @ < if 1 cli-menu-sel +! then
  cli-ui-render ;

: cli-menu-dismiss ( -- )
  0 cli-menu-active !
  1 cli-menu-dismissed !
  0 cli-menu-sel !
  0 cli-menu-scroll !
  cli-ui-render ;

: cli-menu-refresh-args ( -- )
  cli-menu-build-args
  cli-cand-count @ 0> if
    0 cli-menu-sel !  0 cli-menu-scroll !
    2 cli-menu-kind !
    1 cli-menu-active !
  else
    0 cli-menu-active !
  then ;

: cli-menu-refresh { changed? -- }
  cli-edit-span @ 0= if
    0 cli-menu-dismissed !
    0 cli-menu-active !
    0 cli-menu-sel !
    0 cli-menu-scroll !
    cli-cand-reset
    exit
  then
  cli-menu-auto? if
    cli-menu-dismissed @ if
      0 cli-menu-active !
      exit
    then
    cli-edit-addr @ cli-edit-span @ cli-menu-build-commands
    cli-cand-count @ 0> if
      changed? cli-menu-active @ 0= or if
        0 cli-menu-sel !  0 cli-menu-scroll !
      then
      cli-menu-clamp-sel
      1 cli-menu-active !
    else
      0 cli-menu-active !
    then
  else
    cli-menu-active @ cli-menu-kind @ 2 = and if
      cli-menu-build-args
      cli-cand-count @ 0> if
        changed? if 0 cli-menu-sel !  0 cli-menu-scroll ! then
        cli-menu-clamp-sel
        1 cli-menu-active !
      else
        0 cli-menu-active !
      then
    else
      0 cli-menu-active !
    then
  then ;

: cli-menu-complete-command { idx }
  cli-cand-count @ 0<= if exit then
  idx 0 max cli-cand-count @ 1- min to idx
  idx cli-cand@ { ta tu da du flag }
  tu CLI-LINE-CAP >= if exit then
  ta cli-edit-addr @ tu move
  tu cli-edit-span !  tu cli-edit-pos !
  tu CLI-LINE-CAP < if
    bl cli-edit-addr @ tu + c!
    tu 1+ cli-edit-span !  tu 1+ cli-edit-pos !
  then
  0 cli-menu-dismissed !
  0 cli-menu-sel !
  0 cli-menu-scroll !
  cli-snap-save
  cli-menu-refresh-args
  cli-ui-render ;

: cli-menu-complete-arg { idx }
  cli-cand-count @ 0<= if exit then
  idx 0 max cli-cand-count @ 1- min to idx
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
    0 cli-menu-active !
  else
    \ Directory completed (trailing `/`): refresh nested path candidates if user
    \ keeps tabbing, or hide cleanly if empty.
    cli-menu-refresh-args
  then
  0 cli-menu-dismissed !
  cli-snap-save
  cli-ui-render ;

: cli-menu-accept ( -- )
  cli-menu-active @ 0= if exit then
  cli-menu-clamp-sel
  cli-menu-kind @ 1 = if
    cli-menu-sel @ cli-menu-complete-command
  else
    cli-menu-sel @ cli-menu-complete-arg
  then ;

\ True when accepting the selected candidate would not change the input. Enter
\ then submits instead of re-accepting an already-complete suggestion.
: cli-menu-selected-eq-buffer? ( -- flag )
  cli-menu-sel @ cli-cand@ { ta tu da du flag }
  cli-menu-kind @ 1 = if
    ta tu cli-edit-addr @ cli-edit-span @ compare 0=
  else
    flag 0= if
      cli-edit-addr @ cli-menu-arg-start @ +
      cli-edit-span @ cli-menu-arg-start @ - -trailing
      ta tu 2swap compare 0=
    else
      false
    then
  then ;

: cli-menu-tab ( -- )
  0 cli-menu-dismissed !
  cli-menu-active @ if
    cli-menu-accept
  else
    cli-menu-auto? if
      cli-edit-addr @ cli-edit-span @ cli-menu-build-commands
      cli-cand-count @ 1 = if
        0 cli-menu-complete-command
      else
        cli-cand-count @ 0> if
          0 cli-menu-sel !  0 cli-menu-scroll !
          1 cli-menu-kind !  1 cli-menu-active !
          cli-ui-render
        else cli-ui-render bell then
      then
    else
      cli-menu-build-args
      cli-cand-count @ 1 = if
        0 cli-menu-complete-arg
      else
        cli-cand-count @ 0> if
          0 cli-menu-sel !  0 cli-menu-scroll !
          2 cli-menu-kind !  1 cli-menu-active !
          cli-ui-render
        else cli-ui-render bell then
      then
    then
  then ;

: cli-submit-line ( -- )
  setstring$ $@ nip if
    cli-edit-state@ setstring$ $@ xins-string cli-edit-state!
    setstring$ $free
  then
  0 cli-menu-active !
  0 cli-menu-dismissed !
  cli-edit-span @ cli-edit-pos !
  cli-ui-render
  cli-edit-addr @ cli-edit-span @ -trailing write-history
  edit-curpos-off
  13 emit 10 emit
  outfile-id flush-file drop ;

: cli-handle-winch ( -- )
  cli-cur-row @ cli-cuu  13 emit  cli-ed0
  0 cli-cur-row !  0 cli-old-end-row !  0 cli-old-menu-rows !
  cli-term-cols cli-prev-cols !
  cli-term-rows cli-prev-rows !
  false cli-menu-refresh
  cli-ui-render ;

: cli-handle-ctrl-l ( -- )
  cli-clear-screen
  0 cli-cur-row !  0 cli-old-end-row !  0 cli-old-menu-rows !
  cli-ui-render ;

\ Shared input-change path for typing, deletion, paste and history recall.
: cli-handle-edit-key { k -- done }
  cli-snap-save
  cli-edit-state@ k decode
  if
    cli-edit-state!
    cli-submit-line
    true
  else
    cli-edit-state!
    cli-snap-changed? cli-menu-refresh
    key? 0= if cli-ui-render then
    false
  then ;

\ History replaces the whole buffer, so start completion from a clean context.
\ This also lets a recalled slash command reopen the menu after Escape.
: cli-history-input { k -- done }
  0 cli-menu-active !
  0 cli-menu-dismissed !
  0 cli-menu-kind !
  0 cli-menu-sel !
  0 cli-menu-scroll !
  k cli-handle-edit-key ;

: (cli-edit-loop) ( -- )
  { | key done }
  everyline
  false to done
  begin done 0= while
    ekey to key
    key k-fgcolor = key k-bgcolor = or if
      \ Ignore asynchronous terminal OSC 10/11 replies.
    else key k-winch = if
      cli-handle-winch
    else key 12 = if
      cli-handle-ctrl-l
    else key #cr = key #lf = or key k-enter = or if
      cli-menu-active @ cli-cand-count @ 0> and if
        cli-menu-selected-eq-buffer? if
          cli-submit-line
          true to done
        else
          cli-menu-accept
        then
      else
        cli-submit-line
        true to done
      then
    else key 16 = key 14 = or if
      key cli-history-input to done
    else cli-menu-active @ key k-up = and if
      cli-menu-up
    else cli-menu-active @ key k-down = and if
      cli-menu-down
    else key #tab = key k-tab = or if
      cli-menu-tab
    else cli-menu-active @ key #esc = and if
      cli-menu-dismiss
    else
      key cli-handle-edit-key to done
    then then then then then then then then then
  repeat ;

: (cli-edit-line) ( c-addr max -- n )
  cli-tty-ansi? 0= if accept exit then
  { buf max | err }
  max cli-edit-max !  buf cli-edit-addr !
  0 cli-edit-span !   0 cli-edit-pos !
  0 cli-menu-active ! 0 cli-menu-dismissed !
  0 cli-menu-sel !    0 cli-menu-scroll !
  0 cli-cur-row !     CLI-PROMPT-WIDTH cli-cur-col !
  0 cli-old-end-row ! 0 cli-old-menu-rows !
  cli-term-cols cli-prev-cols !
  cli-term-rows cli-prev-rows !
  cli-snap-save

  action-of edit-update cli-saved-update !
  ['] cli-noop-update is edit-update
  1 cli-edit-active !

  ['] (cli-edit-loop) catch to err

  cli-saved-update @ is edit-update
  err if
    0 cli-menu-active !
    cli-ui-render
    cli-old-end-row @ cli-cur-row @ - cli-cud
    0 cli-edit-active !
    0 cli-old-menu-rows !  0 cli-old-end-row !  0 cli-cur-row !
    cli-style-reset
    err throw
  then
  0 cli-edit-active !
  0 cli-old-menu-rows !  0 cli-old-end-row !  0 cli-cur-row !
  cli-edit-span @ ;

: cli-edit-line ( c-addr max -- n ) (cli-edit-line) ;
