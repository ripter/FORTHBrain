\ FORTHBrain generation-common — shared generation constants and token hook.
\
\ Kept separate from any model architecture so cached generation does not pull in
\ an architecture implementation just to compile.

16384 constant GEN-FMT-CAP

0 constant GEN-STOP-MAX
1 constant GEN-STOP-EOG
2 constant GEN-STOP-USER

\ Optional per-token inspection/stop hook: ( tok-id step -- stop? )
Defer on-gen-token
: gen-hook-noop ( tok-id step -- stop? ) 2drop false ;
' gen-hook-noop is on-gen-token
