\ FORTHBrain standalone interactive CLI entry point (Experiment 009B).
s" sh tools/cli/ensure-gforth-libcc.sh >/dev/null 2>&1" system
require unix/libc.fs
: cli-default-libdir ( -- )
  s" FORTHBRAIN_PORTABLE_CORE" getenv dup 0> if
    s" 1" str= if exit then
  else
    2drop
  then
  s" FORTHBRAIN_CONFIG" getenv dup 0> if
    s" portable" str= if exit then
  else
    2drop
  then
  s" FORTHBRAIN_LIBDIR" getenv nip if exit then
  s" build/libforth_q4q8.dylib" file-status nip 0= if
    s" FORTHBRAIN_LIBDIR" s" build" 1 setenv drop
  then ;
cli-default-libdir
require tools/cli/cli.fs
cli-main
bye
