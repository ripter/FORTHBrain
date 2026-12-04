\ FORTHBrain Experiment 009I.3A — generic optional execution progress.
\
\ This is a small, application-independent notification interface. The engine
\ never renders terminal output. Applications may install any callback with:
\
\   progress!   ( xt -- )   xt: ( phase done total -- )
\   progress-off ( -- )
\
\ `done` is a completed item count and `total` is the expected item count. A
\ zero total means that no bounded total is available. Phase IDs below are
\ stable integers for this interface; applications may ignore phases they do
\ not understand.
\
\ The default callback is a no-op and `progress` returns immediately when no
\ callback is installed, so disabled progress reporting has no rendering or
\ formatting cost in the engine.

[defined] PROGRESS-LOAD [IF]
  \ Already loaded under another relative path; keep one set of definitions.
[ELSE]
0 constant PROGRESS-LOAD           \ high-level Brain open/select/allocate stages
1 constant PROGRESS-LOAD-METADATA  \ GGUF metadata records parsed
2 constant PROGRESS-LOAD-TENSORS   \ GGUF tensor directory records parsed/validated
3 constant PROGRESS-TOKENIZE       \ input bytes tokenized
4 constant PROGRESS-PREFILL        \ prompt tokens processed
5 constant PROGRESS-DECODE         \ generated tokens sampled

Defer progress-report ( phase done total -- )

: progress-none ( phase done total -- ) 2drop drop ;
' progress-none is progress-report

Variable progress-active 0 progress-active !

: progress-off ( -- )
  ['] progress-none is progress-report
  0 progress-active ! ;

: progress! ( xt -- )
  dup 0= if
    drop progress-off exit
  then
  dup ['] progress-none = if
    drop progress-off
  else
    is progress-report
    1 progress-active !
  then ;

: progress ( phase done total -- )
  progress-active @ if
    progress-report
  else
    2drop drop
  then ;
[THEN]
