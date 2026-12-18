\ 010A — qwen35 Qwen3.x-architecture configuration diagnostics (engine level).
\
\ Runs in its own process: including the qwen35 package loads the native
\ backend, which the legacy kv-cache/kv-cache-native include ordering only
\ tolerates when the SmolLM2 package is included first. Keeping the package
\ families in separate processes also matches the one-package-per-process rule.
\
\ Verifies that a qwen35-architecture model that is neither the validated
\ Qwen3.5-0.8B nor the validated Qwen3.8-27B configuration is refused with an
\ understandable diagnostic, and that the refusal is stable across repeats
\ and leaves the engine cleanly unloaded.
require ../forthbrain.fs
require load-catch.fs

\ Ambient-stack hygiene: a cold libcc cache can leave garbage below the
\ script's own data while its ABI modules compile at require time; purge
\ both stacks so argument passing is deterministic.
: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u }
  a u getenv dup 0= if 2drop s" " then ;
: expects-check-fail-msg ( a u needle-a needle-u -- )
  { a u na nu }
  a u ['] fb-load-check catch-load2 { n }
  n 0= if s" expected this pre-flight to fail" exception throw then
  n error$ na nu search nip nip s" diagnostic message missing" check ;

: m-badconfig ( -- a u ) s" FB_ML_BAD_CONFIG" env-path ;
: m-badarch ( -- a u ) s" FB_ML_BAD_ARCH" env-path ;

: run-diag-twice ( -- )
  2 0 ?do
    m-badarch s" unsupported model architecture" expects-check-fail-msg
    m-badconfig s" unsupported configuration" expects-check-fail-msg
  loop ;

run-diag-twice

\ after a failed pre-flight nothing may be open, and a corrective load state
\ must be absent
fb-loaded? 0= s" no Brain loaded after diagnostics" check
brain-open? 0= s" no Brain mapped after diagnostics" check
." MODEL_LOAD_QWEN35_DIAG_010A_OK" cr
bye
