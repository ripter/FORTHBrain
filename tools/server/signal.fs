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
\   - Requires an absolute `XDG_CACHE_HOME` on first libcc compilation; once
\     cached in `build/gforth-cache-010b`, subsequent runs load cleanly.

: (fb-noop) ( -- ) ;
: (fb-false) ( -- flag ) false ;

Defer fb-install-signals ( -- )
' (fb-noop) is fb-install-signals

Defer fb-term-requested? ( -- flag )
' (fb-false) is fb-term-requested?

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

\ Compile/load the C library cleanly if XDG_CACHE_HOME permits; otherwise keep
\ the safe no-op/false defaults (OS default SIGTERM behavior).
: (fb-sig-init) ( -- )
  ['] (fb-load-sig-lib) catch if exit then
  s" fb-c-install-sigterm" find-name ?dup if
    drop
    s" : (fb-do-install-sig) ( -- ) fb-c-install-sigterm drop ;" evaluate
    s" : (fb-do-term-req?) ( -- flag ) fb-c-term-req 0<> ;" evaluate
    s" ' (fb-do-install-sig) is fb-install-signals" evaluate
    s" ' (fb-do-term-req?) is fb-term-requested?" evaluate
  then ;
(fb-sig-init)
