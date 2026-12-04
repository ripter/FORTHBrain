\ FORTHBrain Experiment 009I.3A — shared CLI command and completion registry.
\
\ This file is application-layer infrastructure only. It contains no neural or
\ terminal-rendering code. Commands are registered once and the same metadata is
\ used by help, discovery, completion and dispatch. New commands can be added by
\ calling `cli-register` (or `cli-register-alias`) without editing a second
\ inventory.
\
\ Registration stack effect:
\   cli-register ( name-a name-n desc-a desc-n usage-a usage-n
\                  handler-xt completion-xt availability-xt group hidden -- )
\
\ `completion-xt` is called as ( arg-a arg-n -- ) and appends candidates with
\ `cli-cand+`. `availability-xt` is called as ( -- flag ) and controls discovery
\ and completion; dispatch always calls the registered handler so handlers keep
\ their existing diagnostics.

64 constant CLI-MAX-COMMANDS
64 constant CLI-MAX-CAND
512 constant CLI-CAND-CAP
128 constant CLI-CAND-DESC-CAP

Create cli-reg-names-a CLI-MAX-COMMANDS cells allot
Create cli-reg-names-n CLI-MAX-COMMANDS cells allot
Create cli-reg-desc-a  CLI-MAX-COMMANDS cells allot
Create cli-reg-desc-n  CLI-MAX-COMMANDS cells allot
Create cli-reg-usage-a CLI-MAX-COMMANDS cells allot
Create cli-reg-usage-n CLI-MAX-COMMANDS cells allot
Create cli-reg-handlers CLI-MAX-COMMANDS cells allot
Create cli-reg-comps    CLI-MAX-COMMANDS cells allot
Create cli-reg-avails   CLI-MAX-COMMANDS cells allot
Create cli-reg-groups   CLI-MAX-COMMANDS cells allot
Create cli-reg-hidden   CLI-MAX-COMMANDS cells allot
Variable cli-reg-count 0 cli-reg-count !

Create cli-cand-text CLI-MAX-CAND CLI-CAND-CAP * allot
Create cli-cand-tlen CLI-MAX-CAND cells allot
Create cli-cand-desc CLI-MAX-CAND CLI-CAND-DESC-CAP * allot
Create cli-cand-dlen CLI-MAX-CAND cells allot
Create cli-cand-flags CLI-MAX-CAND cells allot
Variable cli-cand-count 0 cli-cand-count !

: cli-prefix? ( a1 u1 a2 u2 -- flag )
  { a1 u1 a2 u2 }
  u1 u2 < if false else a1 u2 a2 u2 compare 0= then ;

: ?cli-reg ( i -- )
  dup 0< over cli-reg-count @ >= or if
    drop s" cli: command index out of range" exception throw
  then drop ;

: ?cli-cand ( i -- )
  dup 0< over cli-cand-count @ >= or if
    drop s" cli: candidate index out of range" exception throw
  then drop ;

: cli-register ( name-a name-n desc-a desc-n usage-a usage-n
                 handler-xt completion-xt availability-xt group hidden -- )
  { na nu da du ua uu handler comp avail group hidden }
  cli-reg-count @ CLI-MAX-COMMANDS >= if
    s" cli: command registry full" exception throw
  then
  cli-reg-count @ { i }
  na cli-reg-names-a i cells + !
  nu cli-reg-names-n i cells + !
  da cli-reg-desc-a  i cells + !
  du cli-reg-desc-n  i cells + !
  ua cli-reg-usage-a i cells + !
  uu cli-reg-usage-n i cells + !
  handler cli-reg-handlers i cells + !
  comp    cli-reg-comps    i cells + !
  avail   cli-reg-avails   i cells + !
  group   cli-reg-groups   i cells + !
  hidden  cli-reg-hidden   i cells + !
  1 cli-reg-count +! ;

: cli-reg-name { i } i ?cli-reg
  cli-reg-names-a i cells + @ cli-reg-names-n i cells + @ ;
: cli-reg-desc { i } i ?cli-reg
  cli-reg-desc-a i cells + @ cli-reg-desc-n i cells + @ ;
: cli-reg-usage { i } i ?cli-reg
  cli-reg-usage-a i cells + @ cli-reg-usage-n i cells + @ ;
: cli-reg-handler { i } i ?cli-reg cli-reg-handlers i cells + @ ;
: cli-reg-comp { i } i ?cli-reg cli-reg-comps i cells + @ ;
: cli-reg-avail { i } i ?cli-reg cli-reg-avails i cells + @ ;
: cli-reg-group { i } i ?cli-reg cli-reg-groups i cells + @ ;
: cli-reg-hidden? { i } i ?cli-reg cli-reg-hidden i cells + @ ;
: cli-reg-available? { i } i cli-reg-avail execute ;
: cli-reg-execute { i } i cli-reg-handler execute ;
: cli-register-alias ( alias-a alias-n target-idx -- )
  { aa an target }
  target ?cli-reg
  aa an
  target cli-reg-desc
  target cli-reg-usage
  target cli-reg-handler
  target cli-reg-comp
  target cli-reg-avail
  target cli-reg-group
  true cli-register ;

: cli-reg-find ( a u -- idx | -1 )
  { a u }
  cli-reg-count @ 0 do
    i cli-reg-name a u str= if i unloop exit then
  loop
  -1 ;

: cli-cand-reset ( -- ) 0 cli-cand-count ! ;

: cli-cand+ ( text-a text-u desc-a desc-n flag -- )
  { ta tu da du flag }
  cli-cand-count @ CLI-MAX-CAND >= if exit then
  cli-cand-count @ { i }
  tu CLI-CAND-CAP > if CLI-CAND-CAP to tu then
  ta cli-cand-text i CLI-CAND-CAP * + tu move
  tu cli-cand-tlen i cells + !
  du CLI-CAND-DESC-CAP > if CLI-CAND-DESC-CAP to du then
  da cli-cand-desc i CLI-CAND-DESC-CAP * + du move
  du cli-cand-dlen i cells + !
  flag cli-cand-flags i cells + !
  1 cli-cand-count +! ;

: cli-cand@ ( i -- text-a text-u desc-a desc-n flag )
  { i }
  i ?cli-cand
  cli-cand-text i CLI-CAND-CAP * +
  cli-cand-tlen i cells + @
  cli-cand-desc i CLI-CAND-DESC-CAP * +
  cli-cand-dlen i cells + @
  cli-cand-flags i cells + @ ;
