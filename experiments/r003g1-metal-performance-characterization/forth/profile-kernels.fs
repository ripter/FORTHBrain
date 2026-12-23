\ R003.G.1 — Optional per-kernel dispatch counter bindings.
\ Requires the diagnostic profile bridge (tools/build_profile_bridge.py) in
\ FORTHBRAIN_LIBDIR. Counting is disabled unless kprof-enable is called.
require libcc.fs
c-library fb-r003g1-kprof
\c #include <stdint.h>
\c extern void fbm_kprof_set_enabled(int);
\c extern int fbm_kprof_is_enabled(void);
\c extern void fbm_kprof_reset(void);
\c extern uint64_t fbm_kprof_count(void);
\c extern uint64_t fbm_kprof_get(uint64_t, char *, uint64_t, uint64_t *, uint64_t *);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forthbrain_metal" add-lib
c-function fbm-kprof-set-enabled fbm_kprof_set_enabled n -- void
c-function fbm-kprof-is-enabled  fbm_kprof_is_enabled  -- n
c-function fbm-kprof-reset        fbm_kprof_reset        -- void
c-function fbm-kprof-count        fbm_kprof_count        -- u
c-function fbm-kprof-get          fbm_kprof_get          u a u a a -- u
end-c-library

256 constant KPROF-NAME-CAP
Create kprof-name-buf KPROF-NAME-CAP allot
Variable kprof-disp 0 kprof-disp !
Variable kprof-threads 0 kprof-threads !

: kprof-enable ( flag -- ) fbm-kprof-set-enabled ;
: kprof-reset ( -- ) fbm-kprof-reset ;
: kprof-count ( -- n ) fbm-kprof-count ;
: kprof-dump ( -- )
  kprof-count 0 ?do
    i kprof-name-buf KPROF-NAME-CAP kprof-disp kprof-threads
    fbm-kprof-get drop
    ." KPROF name=" kprof-name-buf cstring>sstring type
    ."  dispatches=" kprof-disp @ 0 .r
    ."  threads=" kprof-threads @ 0 .r cr
  loop ;
