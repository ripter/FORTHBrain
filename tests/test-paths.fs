\ Portable model path resolution for FORTHBrain Forth tests.
\
\ Resolves model GGUF paths via environment overrides before falling back to
\ repository-relative `build/models/<filename>`:
\   FORTHBRAIN_SMOLLM2      -> SmolLM2-135M-Instruct-Q4_0.gguf
\   FORTHBRAIN_QWEN35_08B   -> Qwen3.5-0.8B-UD-Q8_K_XL.gguf
\   FORTHBRAIN_QWEN38_27B   -> Qwen3.8-27B-UD-Q8_K_XL.gguf
\   FORTHBRAIN_MODELS_DIR   -> directory containing the GGUF filenames
\
\ Separate static buffers allow callers to retain multiple resolved paths
\ simultaneously (e.g. via `2constant`).

s" fb-test-qwen08b$" find-name 0= [IF]

Create tp-buf-smol 512 allot
Create tp-buf-08b  512 allot
Create tp-buf-27b  512 allot

\ Copy ( a u ) into dst (max 512 bytes) and return ( dst u' ).
\   Data stack:  ( a u dst -- dst u' )
\   FP stack:    ( -- )
: tp-copy ( a u dst -- dst u' )
  { a u dst }
  u 511 > if 511 to u then
  a dst u move
  dst u ;

\ Format dir/file into dst (max 512 bytes) and return ( dst len ).
\   Data stack:  ( da du fa fu dst -- dst len )
\   FP stack:    ( -- )
: tp-join ( da du fa fu dst -- dst len )
  { da du fa fu dst | len }
  du fu + 1+ 511 min to len
  da dst du 511 min move
  du 511 < if [char] / dst du + c! then
  du 1+ len < if fa dst du 1+ + len du 1+ - move then
  dst len ;

\ Resolve model path from explicit env var, FORTHBRAIN_MODELS_DIR (when present),
\ or build/models/ fallback.
\   Data stack:  ( env-a env-u file-a file-u dst -- c-addr u )
\   FP stack:    ( -- )
: tp-resolve ( env-a env-u file-a file-u dst -- c-addr u )
  { ea eu fa fu dst | va vu da du }
  ea eu getenv to vu to va
  vu 0> if va vu dst tp-copy exit then
  s" FORTHBRAIN_MODELS_DIR" getenv to du to da
  du 0> if
    da du fa fu dst tp-join
    2dup file-status nip 0= if exit then
    2drop
  then
  s" build/models" fa fu dst tp-join
  2dup file-status nip 0= if exit then
  du 0> if 2drop da du fa fu dst tp-join then ;

\ Return the configured path to SmolLM2-135M-Instruct-Q4_0.gguf.
\   Data stack:  ( -- c-addr u )
\   FP stack:    ( -- )
: fb-test-smollm2$ ( -- c-addr u )
  s" FORTHBRAIN_SMOLLM2" s" SmolLM2-135M-Instruct-Q4_0.gguf" tp-buf-smol tp-resolve ;

\ Return the configured path to Qwen3.5-0.8B-UD-Q8_K_XL.gguf.
\   Data stack:  ( -- c-addr u )
\   FP stack:    ( -- )
: fb-test-qwen08b$ ( -- c-addr u )
  s" FORTHBRAIN_QWEN35_08B" s" Qwen3.5-0.8B-UD-Q8_K_XL.gguf" tp-buf-08b tp-resolve ;

\ Return the configured path to Qwen3.8-27B-UD-Q8_K_XL.gguf.
\   Data stack:  ( -- c-addr u )
\   FP stack:    ( -- )
: fb-test-qwen27b$ ( -- c-addr u )
  s" FORTHBRAIN_QWEN38_27B" s" Qwen3.8-27B-UD-Q8_K_XL.gguf" tp-buf-27b tp-resolve ;

[THEN]
