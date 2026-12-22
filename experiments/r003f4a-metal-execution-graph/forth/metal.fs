\ R003.F.4A Forth-owned Metal interface with grouped command buffers,
\ explicit memory barriers, optional zero-copy wrapping of page-aligned
\ read-only mmap storage, and zero-overhead-when-off C-side timeline profiler.
\ All object handles are explicit values; callers must release every non-zero
\ handle exactly once.  Group handles must be released via metal-group-release
\ (which safely ends encoding or drains committed GPU work before releasing).

require libcc.fs
c-library fb-r003f4a-metal
\c #include <stdint.h>
\c extern void *fbm_device_create(char *, uint64_t);
\c extern void *fbm_queue_create(void *, char *, uint64_t);
\c extern void fbm_release(void *);
\c extern int fbm_device_info_json(void *, char *, uint64_t);
\c extern int fbm_device_name(void *, char *, uint64_t);
\c extern void *fbm_buffer_create(void *, uint64_t, char *, uint64_t);
\c extern void *fbm_buffer_wrap_nocopy(void *, void *, uint64_t, char *, uint64_t);
\c extern void fbm_buffer_release(void *);
\c extern uint64_t fbm_live_buffer_count(void);
\c extern void *fbm_buffer_contents(void *);
\c extern uint64_t fbm_buffer_length(void *);
\c extern uint64_t fbm_buffer_allocated_size(void *);
\c extern uint64_t fbm_device_current_allocated_size(void *);
\c extern void *fbm_library_create(void *, const char *, uint64_t, char *, uint64_t);
\c extern void *fbm_pipeline_create(void *, void *, const char *, char *, uint64_t);
\c extern uint64_t fbm_pipeline_max_threads(void *);
\c extern uint64_t fbm_pipeline_execution_width(void *);
\c extern int fbm_dispatch(void *, void *, void *const *, uint64_t, const void *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, double *, char *, uint64_t);
\c extern int fbm_dispatch_offsets(void *, void *, void *const *, const uint64_t *, uint64_t, const void *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, double *, char *, uint64_t);
\c extern uint64_t fbm_live_group_count(void);
\c extern void *fbm_group_begin(void *, char *, uint64_t);
\c extern void fbm_group_set_label(void *, uint32_t);
\c extern int fbm_group_memory_barrier(void *, char *, uint64_t);
\c extern int fbm_group_encode(void *, void *, void *const *, const uint64_t *, uint64_t, const void *, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, char *, uint64_t);
\c extern int fbm_group_commit(void *, char *, uint64_t);
\c extern int fbm_group_wait(void *, double *, char *, uint64_t);
\c extern void fbm_group_release(void *);
\c extern void fbm_prof_set_enabled(int);
\c extern int fbm_prof_is_enabled(void);
\c extern void fbm_prof_reset(void);
\c extern void fbm_prof_free(void);
\c extern void fbm_prof_set_next_label(uint32_t);
\c extern void fbm_prof_record_transfer(int, uint64_t, uint64_t);
\c extern uint64_t fbm_prof_count(void);
\c extern int fbm_prof_get_summary(double *, uint64_t);
\c extern int fbm_prof_dump_csv(const char *, char *, uint64_t);
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forthbrain_metal" add-lib
c-function fbm-device-create       fbm_device_create       a u -- a
c-function fbm-queue-create        fbm_queue_create        a a u -- a
c-function fbm-release             fbm_release             a -- void
c-function fbm-device-info-json    fbm_device_info_json    a a u -- n
c-function fbm-device-name         fbm_device_name         a a u -- n
c-function fbm-buffer-create       fbm_buffer_create       a u a u -- a
c-function fbm-buffer-wrap-nocopy  fbm_buffer_wrap_nocopy  a a u a u -- a
c-function fbm-buffer-release      fbm_buffer_release      a -- void
c-function fbm-live-buffer-count   fbm_live_buffer_count   -- u
c-function fbm-buffer-contents     fbm_buffer_contents     a -- a
c-function fbm-buffer-length       fbm_buffer_length       a -- u
c-function fbm-buffer-allocated-size fbm_buffer_allocated_size a -- u
c-function fbm-device-current-allocated-size fbm_device_current_allocated_size a -- u
c-function fbm-library-create      fbm_library_create      a a u a u -- a
c-function fbm-pipeline-create     fbm_pipeline_create     a a a a u -- a
c-function fbm-pipeline-max-threads fbm_pipeline_max_threads a -- u
c-function fbm-pipeline-execution-width fbm_pipeline_execution_width a -- u
c-function fbm-dispatch-raw        fbm_dispatch            a a a u a u u u u u u u a a u -- n
c-function fbm-dispatch-offsets-raw fbm_dispatch_offsets   a a a a u a u u u u u u u a a u -- n
c-function fbm-live-group-count    fbm_live_group_count    -- u
c-function fbm-group-begin-raw     fbm_group_begin         a a u -- a
c-function fbm-group-set-label     fbm_group_set_label     a n -- void
c-function fbm-group-barrier-raw   fbm_group_memory_barrier a a u -- n
c-function fbm-group-encode-raw    fbm_group_encode        a a a a u a u u u u u u u a u -- n
c-function fbm-group-commit-raw    fbm_group_commit        a a u -- n
c-function fbm-group-wait-raw      fbm_group_wait          a a a u -- n
c-function fbm-group-release       fbm_group_release       a -- void
c-function fbm-prof-set-enabled    fbm_prof_set_enabled    n -- void
c-function fbm-prof-is-enabled     fbm_prof_is_enabled     -- n
c-function fbm-prof-reset          fbm_prof_reset          -- void
c-function fbm-prof-free           fbm_prof_free           -- void
c-function fbm-prof-set-next-label fbm_prof_set_next_label n -- void
c-function fbm-prof-record-transfer fbm_prof_record_transfer n u u -- void
c-function fbm-prof-count          fbm_prof_count          -- u
c-function fbm-prof-get-summary    fbm_prof_get_summary    a u -- n
c-function fbm-prof-dump-csv-raw   fbm_prof_dump_csv       a a u -- n
end-c-library

4096 Constant metal-error-capacity
8192 Constant metal-info-capacity
Create metal-error-buffer metal-error-capacity allot
Create metal-info-buffer metal-info-capacity allot
Create metal-timing-buffer 5 8 * allot
Create metal-prof-summary-buffer 20 8 * allot

: metal-die ( -- )
  metal-error-buffer cstring>sstring dup if type else 2drop ." unknown Metal error" then
  cr -1 throw ;

: metal-check ( status -- )
  0= if exit then metal-die ;

: metal-require ( handle -- handle )
  dup 0= if drop metal-die then ;

\ ( -- device queue )
: metal-open ( -- device queue )
  metal-error-buffer metal-error-capacity fbm-device-create metal-require
  dup metal-error-buffer metal-error-capacity fbm-queue-create
  dup 0= if drop fbm-release metal-die then ;

: metal-close ( device queue -- )
  fbm-release fbm-release ;

: metal-device-info ( device -- address length )
  metal-info-buffer metal-info-capacity fbm-device-info-json metal-check
  metal-info-buffer cstring>sstring ;

: metal-device-name ( device -- address length )
  metal-info-buffer metal-info-capacity fbm-device-name metal-check
  metal-info-buffer cstring>sstring ;

: metal-error$ ( -- address length ) metal-error-buffer cstring>sstring ;

: metal-buffer ( device byte-count -- buffer )
  metal-error-buffer metal-error-capacity fbm-buffer-create metal-require ;

\ Wrap a page-aligned read-only mapping as a shared Metal buffer without
\ copying its backing pages. Caller owns lifetime and must drain GPU work and
\ call fbm-buffer-release strictly before munmap().
\   Data stack:  ( device ptr byte-len -- buffer )
\   FP stack:    ( -- )
: metal-buffer-wrap-nocopy ( device ptr byte-len -- buffer )
  metal-error-buffer metal-error-capacity fbm-buffer-wrap-nocopy metal-require ;

: metal-library ( device source-z compile-flags -- library )
  metal-error-buffer metal-error-capacity fbm-library-create metal-require ;

: metal-pipeline ( device library entry-z -- pipeline )
  metal-error-buffer metal-error-capacity fbm-pipeline-create metal-require ;

\ Synchronous single dispatch (reference/diagnostic path).
: metal-dispatch ( queue pipeline buffer-array buffer-count
                   parameter-address parameter-bytes
                   grid-x grid-y grid-z threads-x threads-y threads-z -- )
  metal-timing-buffer metal-error-buffer metal-error-capacity
  fbm-dispatch-raw metal-check ;

\ Synchronous single dispatch with explicit per-buffer byte offsets.
\   Data stack:  ( queue pipeline buffers offsets count params pbytes gx gy gz tx ty tz -- )
\   FP stack:    ( -- )
: metal-dispatch-offsets ( queue pipeline buffer-array offset-array buffer-count
                           parameter-address parameter-bytes
                           grid-x grid-y grid-z threads-x threads-y threads-z -- )
  metal-timing-buffer metal-error-buffer metal-error-capacity
  fbm-dispatch-offsets-raw metal-check ;

\ Grouped command buffer lifecycle words.
\ ( queue -- group )
: metal-group-begin ( queue -- group )
  metal-error-buffer metal-error-capacity fbm-group-begin-raw metal-require ;

\ Insert a buffer-scope memory barrier inside an open compute command encoder.
\   Data stack:  ( group -- )
\   FP stack:    ( -- )
: metal-group-barrier ( group -- )
  metal-error-buffer metal-error-capacity fbm-group-barrier-raw metal-check ;

\ ( group pipeline buffer-array offset-array buffer-count
\   parameter-address parameter-bytes
\   grid-x grid-y grid-z threads-x threads-y threads-z -- )
: metal-group-encode ( group pipeline buffer-array offset-array buffer-count
                       parameter-address parameter-bytes
                       grid-x grid-y grid-z threads-x threads-y threads-z -- )
  metal-error-buffer metal-error-capacity fbm-group-encode-raw metal-check ;

\ ( group -- ); non-blocking submit after ending compute encoding.
: metal-group-commit ( group -- )
  metal-error-buffer metal-error-capacity fbm-group-commit-raw metal-check ;

\ ( group -- ); blocking wait; populates metal-timing-buffer[0..4].
: metal-group-wait ( group -- )
  metal-timing-buffer metal-error-buffer metal-error-capacity
  fbm-group-wait-raw metal-check ;

\ ( group -- ); safe in any state; drains GPU if committed before releasing.
: metal-group-release ( group -- )
  fbm-group-release ;

: metal-live-groups ( -- u ) fbm-live-group-count ;

\ ( index -- ) ( F: -- milliseconds )
: metal-timing ( index -- ) ( F: -- milliseconds )
  8 * metal-timing-buffer + df@ ;

\ Populate metal-prof-summary-buffer[0..19] (20 binary64 values).
\   Data stack:  ( -- )
\   FP stack:    ( -- )
: metal-prof-summary ( -- )
  metal-prof-summary-buffer 20 fbm-prof-get-summary metal-check ;

\ Read profiling summary slot `index` (0..19).
\   Data stack:  ( index -- )
\   FP stack:    ( -- value )
: metal-prof@ ( index -- ) ( F: -- value )
  8 * metal-prof-summary-buffer + df@ ;

\ Dump per-command-buffer profiling trace to CSV file path `path-z`.
\   Data stack:  ( path-z -- )
\   FP stack:    ( -- )
: metal-prof-dump-csv ( path-z -- )
  metal-error-buffer metal-error-capacity fbm-prof-dump-csv-raw metal-check ;

: >z ( address length -- z-address )
  { address length }
  length 1+ allocate throw { z }
  address z length move  0 z length + c!  z ;

: load-shader ( address length -- z-address )
  slurp-file { address length }
  length 1+ allocate throw { z }
  address z length move  0 z length + c!
  address free throw  z ;
