\ R003.B/C Forth-owned Metal interface. All object handles are explicit values;
\ the caller must release every non-zero handle exactly once with metal-release.
\ No word here changes FORTHBrain production deferred operations.

require libcc.fs
c-library fb-r003-metal
\c #include <stdint.h>
\c extern void *fbm_device_create(char *, uint64_t);
\c extern void *fbm_queue_create(void *, char *, uint64_t);
\c extern void fbm_release(void *);
\c extern int fbm_device_info_json(void *, char *, uint64_t);
\c extern int fbm_device_name(void *, char *, uint64_t);
\c extern void *fbm_buffer_create(void *, uint64_t, char *, uint64_t);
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
s" FORTHBRAIN_LIBDIR" getenv add-libpath
s" forthbrain_metal" add-lib
c-function fbm-device-create       fbm_device_create       a u -- a
c-function fbm-queue-create        fbm_queue_create        a a u -- a
c-function fbm-release             fbm_release             a -- void
c-function fbm-device-info-json    fbm_device_info_json    a a u -- n
c-function fbm-device-name         fbm_device_name         a a u -- n
c-function fbm-buffer-create       fbm_buffer_create       a u a u -- a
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
end-c-library

4096 Constant metal-error-capacity
8192 Constant metal-info-capacity
Create metal-error-buffer metal-error-capacity allot
Create metal-info-buffer metal-info-capacity allot
Create metal-timing-buffer 5 8 * allot

: metal-die ( -- )
  metal-error-buffer cstring>sstring dup if type else 2drop ." unknown Metal error" then
  cr -1 throw ;

: metal-check ( status -- )
  0= if exit then metal-die ;

: metal-require ( handle -- handle )
  dup 0= if drop metal-die then ;

\ Return device and command-queue handles.  If queue creation fails, the
\ device is released before throwing.  Caller owns both on success.
: metal-open ( -- device queue )
  metal-error-buffer metal-error-capacity fbm-device-create metal-require
  dup metal-error-buffer metal-error-capacity fbm-queue-create
  dup 0= if drop fbm-release metal-die then ;

: metal-close ( device queue -- )
  fbm-release fbm-release ;

\ Device JSON is written to a reusable buffer; copy it if it must survive the
\ next query.  Stack effect: ( device -- address length ).
: metal-device-info ( device -- address length )
  metal-info-buffer metal-info-capacity fbm-device-info-json metal-check
  metal-info-buffer cstring>sstring ;

: metal-device-name ( device -- address length )
  metal-info-buffer metal-info-capacity fbm-device-name metal-check
  metal-info-buffer cstring>sstring ;

: metal-error$ ( -- address length ) metal-error-buffer cstring>sstring ;

\ ( device byte-count -- buffer ); the shared allocation is owned by caller.
: metal-buffer ( device byte-count -- buffer )
  metal-error-buffer metal-error-capacity fbm-buffer-create metal-require ;

\ ( device zero-terminated-source compile-flags -- library ).  Flags bit 0
\ opts into fast math; R003.A always passes zero for its measured kernels.
: metal-library ( device source-z compile-flags -- library )
  metal-error-buffer metal-error-capacity fbm-library-create metal-require ;

\ ( device library zero-terminated-entry -- pipeline ); caller owns result.
: metal-pipeline ( device library entry-z -- pipeline )
  metal-error-buffer metal-error-capacity fbm-pipeline-create metal-require ;

\ Encode, commit, and synchronously wait for one Forth-selected compute grid.
\ Buffers are bound at indices 0..n-1 and parameters at index n.  This word
\ does not inspect or transform numerical data.  It leaves both stacks balanced.
: metal-dispatch ( queue pipeline buffer-array buffer-count
                   parameter-address parameter-bytes
                   grid-x grid-y grid-z threads-x threads-y threads-z -- )
  metal-timing-buffer metal-error-buffer metal-error-capacity
  fbm-dispatch-raw metal-check ;

\ ( index -- ) ( F: -- milliseconds ); indices: encode, commit, wait,
\ CPU-total, GPU-execution.  GPU-execution overlaps wait, not an additive phase.
: metal-timing ( index -- ) ( F: -- milliseconds )
  8 * metal-timing-buffer + df@ ;

\ Allocate a zero-terminated copy.  Caller owns the returned address and must
\ free it; input string remains owned by the caller.
: >z ( address length -- z-address )
  { address length }
  length 1+ allocate throw { z }
  address z length move  0 z length + c!  z ;

\ Read a shader file into a new zero-terminated allocation; closes the file via
\ slurp-file and frees its non-terminated buffer before returning.
: load-shader ( address length -- z-address )
  slurp-file { address length }
  length 1+ allocate throw { z }
  address z length move  0 z length + c!
  address free throw  z ;
