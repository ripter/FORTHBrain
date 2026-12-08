\ 010A.2 — bounded mechanism probe for the Gforth 1.0.2 case/of/endof
\ compiled-string defect reported by 010A.1 (finding F1 root cause 1).
\ Purpose: confirm the reported failure shape and establish which default-
\ branch stack shapes are safe, so the completeness of the 010A.1 fix can be
\ judged for the other engine words that still use `case`.
\
\ Each shape runs in its own gforth process (the failing shape crashes the
\ process); selected by the FB_CASE_SHAPE environment variable:
\   bad    : default branch = compiled string, no drop        (reported defect)
\   drop   : default branch = drop + compiled string
\   rot    : default branch = compiled string + rot
\   empty  : default branch empty
\   match  : an `of` branch matches
: probe ( n -- )
  case
    1 of s" A" endof
    s" B"
  endcase
  ."  len=" . ." addr=" . cr ;
: probe-drop ( n -- )
  case
    1 of s" A" endof
    drop s" B"
  endcase
  ."  len=" . ." addr=" . cr ;
: probe-rot ( n -- )
  case
    1 of s" A" endof
    s" B" rot
  endcase
  ."  len=" . ." addr=" . cr ;
: probe-empty ( n -- )
  case
    1 of s" A" endof
  endcase
  ."  depth=" depth . cr ;

: shape ( -- a u ) s" FB_CASE_SHAPE" getenv dup 0= if 2drop s" " then ;
shape s" bad"   str= [IF] ." SHAPE=bad (default branch = compiled string, no drop)" cr 0 probe bye [THEN]
shape s" drop"  str= [IF] ." SHAPE=drop (default branch = drop + compiled string)" cr 0 probe-drop bye [THEN]
shape s" rot"   str= [IF] ." SHAPE=rot (default branch = compiled string + rot)" cr 0 probe-rot bye [THEN]
shape s" empty" str= [IF] ." SHAPE=empty (no default branch content)" cr 0 probe-empty bye [THEN]
shape s" match" str= [IF] ." SHAPE=match (an of branch matches)" cr 1 probe bye [THEN]
." unknown shape" cr bye
