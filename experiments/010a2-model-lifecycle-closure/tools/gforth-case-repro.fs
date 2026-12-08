\ 010A.2 — independent reproduction of the reported Gforth 1.0.2 defect that
\ 010A.1 cites as the root cause of the fb-support-class$ abort (finding F1).
\
\ Claim under test: Gforth 1.0.2 aborts ("Invalid memory address") when a
\ case/of/endof default branch contains a compiled string and no `of` matches
\ the selector. Minimal repro from the 010A.1 report:
\   case 1 of s" A" endof s" B" endcase  with selector 0.
\
\ This script only reports; it is a diagnostic reproduction, not a test.
\ Run: gforth gforth-case-repro.fs
: sel0 ( -- n ) 0 ;
: sel1 ( -- n ) 1 ;
: probe ( n -- )
  case
    1 of s" A" endof
    s" B"
  endcase
  ."  -> ok, returned [" type ." ]" cr ;

." CASE_DEFAULT_COMPILED_STRING_REPRO" cr
." gforth version: " version-string type cr
." selector 1 (an `of` matches):" cr
1 probe
." selector 0 (default branch, no `of` matches):" cr
0 probe
." CASE_DEFAULT_COMPILED_STRING_REPRO_DONE" cr
bye
