\ FORTHBrain 010B.2 — Clean SIGTERM handling for the standalone server.
\
\ Application dependency (tools/server/), not engine code.
\
\ Public surface:
\   fb-install-signals  ( -- )       installs SIGTERM handler (no SA_RESTART)
\                                    when the libcc signal wrapper is available;
\                                    never throws if an uncached relative
\                                    XDG_CACHE_HOME prevents libcc compilation.
\   fb-term-requested?  ( -- flag )  true once SIGTERM has been delivered.
\
\ Resource ownership & signal safety:
\   - The C handler only sets a `volatile sig_atomic_t` flag (`fb_term_flag`);
\     no Forth VM state, heap allocation, or I/O runs inside signal context.
\   - Stack effects: `fb-install-signals ( -- )`, `fb-term-requested? ( -- flag )`
\     (FP stack untouched; return stack untouched).
\   - Before compiling `fb-server-sig`, `(fb-ensure-abs-libcc-dir)` normalizes a
\     relative (or `~/...`) `c-lib libcc-named-dir` to an absolute path so
\     `libtool --mode=link -rpath` succeeds on both cold and warm relative
\     `XDG_CACHE_HOME` runs.

: (fb-noop) ( -- ) ;
: (fb-false) ( -- flag ) false ;

Defer fb-install-signals ( -- )
' (fb-noop) is fb-install-signals

Defer fb-term-requested? ( -- flag )
' (fb-false) is fb-term-requested?

Create fb-sig-raw-buf  1024 allot
Create fb-sig-dir-buf  1024 allot
Create fb-sig-libs-buf 1024 allot

\ Normalize a relative or ~/ libcc-named-dir to an absolute trailing-slash
\ directory and register its .libs/ path with libcc-path. Static buffers only;
\ no dynamic heap allocations or exceptions on normal paths.
\   Data stack:   ( -- )
\   FP stack:     ( -- )
\   Return stack: ( -- )
also c-lib
: (fb-ensure-abs-libcc-dir) ( -- )
  libcc-named-dir { da du | rn ln }
  du 0= if exit then
  du 1020 > if exit then
  da fb-sig-raw-buf du move
  fb-sig-raw-buf c@ [char] / = if exit then
  fb-sig-raw-buf c@ [char] ~ = du 1 > and if
    fb-sig-raw-buf 1+ c@ [char] / = if
      s" HOME" getenv { ha hn }
      hn 0= if exit then
      hn du 1- + 1016 > if exit then
      ha fb-sig-dir-buf hn move
      fb-sig-raw-buf 1+ fb-sig-dir-buf hn + du 1- move
      hn du 1- + to rn
    else
      exit
    then
  else
    fb-sig-dir-buf 1024 get-dir nip to rn
    rn 0= if exit then
    fb-sig-dir-buf rn + 1- c@ [char] / <> if
      rn 1016 >= if exit then
      [char] / fb-sig-dir-buf rn + c!
      rn 1+ to rn
    then
    rn du + 1016 > if exit then
    fb-sig-raw-buf fb-sig-dir-buf rn + du move
    rn du + to rn
  then
  fb-sig-dir-buf rn + 1- c@ [char] / <> if
    rn 1016 >= if exit then
    [char] / fb-sig-dir-buf rn + c!
    rn 1+ to rn
  then
  fb-sig-dir-buf fb-sig-libs-buf rn move
  s" .libs/" dup to ln  fb-sig-libs-buf rn + swap move
  fb-sig-dir-buf rn >libcc-named-dir
  fb-sig-dir-buf rn $1ff mkdir-parents drop
  fb-sig-libs-buf rn ln + libcc-path also-path ;
previous

: (fb-load-sig-lib) ( -- )
  s" c-library fb-server-sig" evaluate
  s" \c #include <signal.h>" evaluate
  s" \c static volatile sig_atomic_t fb_term_flag = 0;" evaluate
  s" \c static void fb_on_term(int sig) { (void)sig; fb_term_flag = 1; }" evaluate
  s" \c static int fb_install_sigterm(void) {" evaluate
  s" \c   struct sigaction sa;" evaluate
  s" \c   sa.sa_handler = fb_on_term;" evaluate
  s" \c   sigemptyset(&sa.sa_mask);" evaluate
  s" \c   sa.sa_flags = 0;" evaluate
  s" \c   return sigaction(SIGTERM, &sa, 0);" evaluate
  s" \c }" evaluate
  s" \c static int fb_term_req(void) { return fb_term_flag != 0; }" evaluate
  s" c-function fb-c-install-sigterm fb_install_sigterm -- n" evaluate
  s" c-function fb-c-term-req      fb_term_req      -- n" evaluate
  s" end-c-library" evaluate ;

\ Compile/load the C library after ensuring an absolute libcc directory; keep
\ the safe no-op/false defaults if libcc compilation is still unavailable.
\   Data stack:   ( -- )
\   FP stack:     ( -- )
\   Return stack: ( -- )
: (fb-sig-init) ( -- )
  ['] (fb-ensure-abs-libcc-dir) catch if exit then
  ['] (fb-load-sig-lib) catch if exit then
  s" fb-c-install-sigterm" find-name ?dup if
    drop
    s" : (fb-do-install-sig) ( -- ) fb-c-install-sigterm drop ;" evaluate
    s" : (fb-do-term-req?) ( -- flag ) fb-c-term-req 0<> ;" evaluate
    s" ' (fb-do-install-sig) is fb-install-signals" evaluate
    s" ' (fb-do-term-req?) is fb-term-requested?" evaluate
  then ;
(fb-sig-init)
