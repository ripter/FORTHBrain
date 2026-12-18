\ FORTHBrain 010A — unified model loading, inspection and support classification.
\
\ Engine-level interface, application independent (the future API server and
\ the CLI both call these words; architecture selection logic lives only here
\ and in the architecture packages, never in an application):
\
\   fb-load-check  ( path-a path-u -- )
\       Pre-flight inspection of a candidate model file. Throws on failure and
\       preserves an already-loaded model: path resolution, existence, GGUF
\       structural parse, architecture identification, package compatibility,
\       tokenizer compatibility and configuration classification all run
\       against a scratch mapping that never disturbs the live Brain.
\   fb-load        ( path-a path-u max-seq -- )   (defined in forthbrain.fs)
\       fb-load-check followed by the load/swap; the previous Brain is released
\       only after the pre-flight passes. Failures during the swap leave the
\       engine cleanly unloaded with a diagnostic.
\
\ Support classification is separate from numerical experimentation: a model's
\ support status is looked up from a declarative table of validated
\ configurations; the qualified strict-parity kernels remain an explicit
\ execution-configuration choice.

require brain.fs
require architectures.fs

\ ---------------------------------------------------------------------------
\ Supported-configuration table
\ ---------------------------------------------------------------------------
\ Classification is determined by the (package, configuration) pair resolved by
\ the package's own pure metadata probe. Entries here are the graduated,
\ validated configurations. A validated configuration without a table entry is
\ classified "experimental" (executable but not part of the supported set).

1 constant ML-CLASS-SUPPORTED
2 constant ML-CLASS-EXPERIMENTAL
3 constant ML-CLASS-UNSUPPORTED

\ 010A.1 — complete structural admission. After the configuration probe
\ identifies a validated configuration, the package's arch-tensors-ok
\ predicate (overridden in src/architectures.fs, implemented by the packages
\ from the same shape/type expectations their initialization validation uses)
\ checks the required tensor presence, dimensions and supported formats on
\ the scratch tables. Default: no additional tensor requirements (registered
\ architectures whose configuration probe itself fully validates tensors,
\ e.g. the 27B profile, delegate to it).

8 constant ML-MAX-ENTRIES
Create ml-pkg-a ML-MAX-ENTRIES cells allot
Create ml-pkg-n ML-MAX-ENTRIES cells allot
Create ml-cfg-a ML-MAX-ENTRIES cells allot
Create ml-cfg-n ML-MAX-ENTRIES cells allot
Create ml-class ML-MAX-ENTRIES cells allot
Create ml-lim-a ML-MAX-ENTRIES cells allot
Create ml-lim-n ML-MAX-ENTRIES cells allot
Variable ml-entries 0 ml-entries !

: ml-register ( pkg-a pkg-u cfg-a cfg-u cls lim-a lim-u -- )
  { pa pu ca cu cls la lu | i }
  ml-entries @ ML-MAX-ENTRIES >= if s" ml: support table full" exception throw then
  ml-entries @ to i
  pa i cells ml-pkg-a + !  pu i cells ml-pkg-n + !
  ca i cells ml-cfg-a + !  cu i cells ml-cfg-n + !
  cls i cells ml-class + !
  la i cells ml-lim-a + !  lu i cells ml-lim-n + !
  1 ml-entries +! ;

s" smollm2" s" smollm2-135m" ML-CLASS-SUPPORTED
s" sequential prefill only (requested batched prefill falls back to per-token execution); validated on the recorded SmolLM2-135M-Instruct-Q4_0 reference Brain"
ml-register
s" qwen35-0.8b" s" qwen35-0.8b" ML-CLASS-SUPPORTED
s" validated on the recorded Qwen3.5-0.8B-UD-Q8_K_XL GGUF; the reference profile is portable-only; batched prefill validated to effective batch 8 at 8 workers"
ml-register
s" qwen35-0.8b" s" qwen35-27b" ML-CLASS-SUPPORTED
s" text trunk only (the trailing MTP block and vision tensors are not executed); large footprint (about 27.7 GiB process RSS on the tested host, mostly mmap); engine working set 425,410,560 B at context capacity 2048 (165,324,032 B at capacity 64; capacity-dependent by design); compiled incumbent defaults run slower than opt-in --gemm r002 --elem native (on tested Apple M3 Max CPU: ~18.3-20.4 tok/s prefill, ~4.0 tok/s committed decode); context >4096 not latency-benchmarked; keep workloads bounded"
ml-register

Variable ml-match -1 ml-match !      \ table entry used by the last classification
Variable ml-class-v 0 ml-class-v !   \ class of the last load / inspection
Variable ml-params-v 0 ml-params-v !
Variable ml-bytes-v 0 ml-bytes-v !
Create ml-name-buf 256 allot  Variable ml-name-len 0 ml-name-len !
Create ml-arch-buf 64 allot   Variable ml-arch-len 0 ml-arch-len !
Create ml-cfg-buf 64 allot    Variable ml-cfg-len 0 ml-cfg-len !
Create ml-quant-buf 192 allot Variable ml-quant-len 0 ml-quant-len !
Create ml-lim-buf 512 allot   Variable ml-lim-len 0 ml-lim-len !

: ml-copy ( src-a src-u dst-addr max -- len )
  { src-a src-u dst-addr max }
  src-u max > if max to src-u then
  src-a dst-addr src-u move
  src-u ;

: ml-store-cfg  { ca cu } ca cu ml-cfg-buf  64 ml-copy ml-cfg-len  ! ;
: ml-store-name { na nu } na nu ml-name-buf 256 ml-copy ml-name-len ! ;
: ml-store-arch { aa au } aa au ml-arch-buf 64 ml-copy ml-arch-len ! ;
: ml-store-lim  { la lu } la lu ml-lim-buf  512 ml-copy ml-lim-len  ! ;

\ Set by forthbrain.fs once fb-experimental-27b exists (legacy identity flag:
\ true when the loaded configuration is the Qwen3.8-27B text trunk).
Defer ml-27b-flag! ( flag -- )
: ml-27b-flag-noop ( flag -- ) drop ;
' ml-27b-flag-noop is ml-27b-flag!

\ --- public classification / model information words -----------------------
\ These describe the loaded model (class is published by ml-record-loaded after
\ a successful load and cleared by fb-close); during a pre-flight inspection
\ they keep describing the still-loaded model.
\
\ 010A.1 — documented unloaded-state semantics. fb-close (and therefore every
\ failed-swap path, which runs through (fb-open)'s `fb-loaded? if fb-close
\ then`) publishes a consistent, safe unloaded state:
\
\   fb-loaded?          0
\   brain-open?         0
\   fb-support-class    0
\   fb-support-class$   "none"
\   fb-model-config$    ""     (empty string)
\   fb-model-architecture$ ""  (empty string)
\   fb-model-name$      ""     (empty string)
\   fb-model-quant$     ""     (empty string)
\   fb-model-limitations$ ""   (empty string)
\   fb-model-params     0
\   fb-model-bytes      0
\
\ The identity strings never describe a previously loaded model once the
\ engine is unloaded, and every information word is safe to call in the
\ unloaded state (none terminate the application).

: fb-support-class ( -- n ) ml-class-v @ ;
\ 010A.1: rewritten without case/of/endof: Gforth 1.0.2 aborts ("Invalid
\ memory address") when a case default branch contains a compiled string and
\ no of matches — the unloaded-state path (class 0) hit exactly that.
: fb-support-class$ ( -- c-addr u )
  fb-support-class ML-CLASS-SUPPORTED = if s" supported" exit then
  fb-support-class ML-CLASS-EXPERIMENTAL = if s" experimental" exit then
  fb-support-class ML-CLASS-UNSUPPORTED = if s" unsupported" exit then
  s" none" ;
: fb-model-config$ ( -- c-addr u )
  ml-cfg-buf ml-cfg-len @ ;
: fb-model-name$ ( -- c-addr u )
  ml-name-buf ml-name-len @ ;
: fb-model-architecture$ ( -- c-addr u )
  ml-arch-buf ml-arch-len @ ;
: fb-model-params ( -- n ) ml-params-v @ ;
: fb-model-quant$ ( -- c-addr u )
  ml-quant-buf ml-quant-len @ ;
: fb-model-bytes ( -- n ) ml-bytes-v @ ;
: fb-model-limitations$ ( -- c-addr u )
  ml-lim-buf ml-lim-len @ ;

\ 010A.1 — clear the complete model-information state (everything the
\ information words above publish, plus the support-table match index).
\ Engine-level and application independent: fb-close calls this, and a
\ future API server can call it directly when retiring a model.
: fb-model-info-reset ( -- )
  0 ml-class-v !  0 ml-params-v !  0 ml-bytes-v !
  -1 ml-match !
  0 ml-name-len !  0 ml-arch-len !  0 ml-cfg-len !
  0 ml-quant-len !  0 ml-lim-len ! ;

\ --- path handling ----------------------------------------------------------

Create ml-path-buf 512 allot

: ml-strip-ws ( a u -- a u ) { a u }
  begin u 0> while
    a c@ dup bl <> swap 9 <> and if a u exit then
    a 1+ to a  u 1- to u
  repeat
  a u ;

: ml-home ( -- c-addr u )
  s" HOME" getenv dup 0= if
    2drop s" model loading: cannot expand '~' (HOME unset)" exception throw
  then ;

: ml-expand-path ( a u -- a u )
  { a u | sa su ha hu }
  a u ml-strip-ws to su to sa
  su 0= if s" model loading: empty model path" exception throw then
  sa c@ [char] ~ <> if sa su exit then
  su 1 = if
    \ "~" alone -> HOME
    ml-home to hu to ha
    ha hu ml-path-buf 512 ml-copy drop
    ml-path-buf hu
    exit
  then
  sa 1+ c@ [char] / <> if
    ." model loading: unsupported '~' form (only '~' and '~/path' expand; use an absolute path otherwise): " sa su type cr
    s" model loading: unsupported '~' form" exception throw
  then
  ml-home to hu to ha
  hu su + 512 >= if s" model loading: expanded model path too long" exception throw then
  ha ml-path-buf hu move
  [char] / ml-path-buf hu + c!
  sa 1+ ml-path-buf hu 1+ + su 1- move
  ml-path-buf hu 1+ su 1- + ;

: ml-path-stat ( a u -- ) { a u }
  a u file-status nip 0<> if
    ." model loading: file not found or unreadable: " a u type cr
    s" model loading: file not found or unreadable" exception throw
  then ;

\ --- scratch inspection -----------------------------------------------------
\ The candidate file is mapped into its own read-only region and parsed with
\ the standard GGUF parser; the live Brain's GGUF state is saved and restored
\ around the inspection so a loaded model is never disturbed.

Variable ml-sv-open   0 ml-sv-open !
Variable ml-sv-map    0 ml-sv-map !
Variable ml-sv-size   0 ml-sv-size !
Variable ml-sv-fd     0 ml-sv-fd !
Variable ml-sv-ver    0 ml-sv-ver !
Variable ml-sv-align  0 ml-sv-align !
Variable ml-sv-doff   0 ml-sv-doff !
Variable ml-sv-nkv    0 ml-sv-nkv !
Variable ml-sv-nt     0 ml-sv-nt !
Variable ml-sv-kv     0 ml-sv-kv !
Variable ml-sv-tt     0 ml-sv-tt !
Variable ml-sv-base   0 ml-sv-base !
Variable ml-sv-gsize  0 ml-sv-gsize !

: ml-save-live ( -- )
  brain-is-open @ ml-sv-open !
  brain-map-addr @ ml-sv-map !  brain-map-size @ ml-sv-size !
  brain-fd @ ml-sv-fd !
  g-version @ ml-sv-ver !  g-align @ ml-sv-align !  g-data-off @ ml-sv-doff !
  g-nkv @ ml-sv-nkv !  g-ntensors @ ml-sv-nt !
  g-kv-tab @ ml-sv-kv !  g-t-tab @ ml-sv-tt !
  g-base @ ml-sv-base !  g-size @ ml-sv-gsize ! ;

: ml-restore-live ( -- )
  ml-sv-open @ brain-is-open !
  ml-sv-map @ brain-map-addr !  ml-sv-size @ brain-map-size !
  ml-sv-fd @ brain-fd !
  ml-sv-ver @ g-version !  ml-sv-align @ g-align !  ml-sv-doff @ g-data-off !
  ml-sv-nkv @ g-nkv !  ml-sv-nt @ g-ntensors !
  ml-sv-kv @ g-kv-tab !  ml-sv-tt @ g-t-tab !
  ml-sv-base @ g-base !  ml-sv-gsize @ g-size ! ;

: ml-inspect-map ( a u -- maddr fsize fd )
  { a u | fd fsize maddr }
  a u r/o open-file throw to fd
  fd file-size throw drop to fsize
  fsize 0 <= if
    fd close-file drop
    s" model loading: model file is empty" exception throw
  then
  0 fsize PROT_READ MAP_PRIVATE fd fileno 0 mmap to maddr
  maddr MAP_FAILED = if
    fd close-file drop
    s" model loading: could not map model file" exception throw
  then
  maddr fsize fd ;

: ml-inspect-done ( maddr fsize fd -- )
  { maddr fsize fd }
  \ Free the scratch GGUF tables (they were the inspection parse's own
  \ allocations; the live tables' pointers were saved separately).
  gguf-free-tables
  maddr fsize munmap drop
  fd close-file drop ;

: ml-kv-required ( key-a key-u diag-a diag-u -- c-addr u )
  { ka ku da du }
  ka ku brain-kv-find dup 0< if
    drop da du type cr
    s" model loading: required GGUF metadata missing" exception throw
  then
  dup brain-kv-type GGUF-T-STRING <> if
    drop da du type cr
    s" model loading: required GGUF metadata is not a string" exception throw
  then
  brain-kv-str ;

: ml-package-loaded? ( idx -- flag )
  { idx | ma mu }
  idx arch-package-marker to mu to ma
  ma mu find-name 0<> ;

: ml-package-ok ( idx -- )
  { idx | sid sn pid pn }
  arch-selected? 0= if exit then
  arch-selected-id to sn to sid
  idx arch-package-id to pn to pid
  sid sn pid pn str= if exit then
  \ A selection recorded by a successful pre-flight is not a loaded model:
  \ switching to another package remains possible until something is loaded.
  brain-open? 0= if
    0 arch-sel-set !
    exit
  then
  ." model loading: " sid sn type ." is active; the requested file needs the " pid pn type ." package" cr
  s" arch: one architecture per process; restart to load a different Brain" exception throw ;

\ Run the package's own configuration probe against the currently visible
\ (scratch) tables. The probe words come from the package source; when the
\ package is not yet loaded in this process it is included here (one package
\ per process: a selected different package is already refused by
\ ml-package-ok).
: ml-config-of-inspect ( idx -- c-addr u )
  { idx }
  idx ml-package-loaded? 0= if
    idx arch-package-source arch-source-abs included
  then
  arch-config-id ;

: ml-lookup-class ( pkg-a pkg-u cfg-a cfg-u -- class | -1 )
  { pa pu ca cu | found }
  -1 to found
  ml-entries @ 0 ?do
    i cells ml-pkg-a + @ i cells ml-pkg-n + @ pa pu str=
    i cells ml-cfg-a + @ i cells ml-cfg-n + @ ca cu str= and if
      i to found
      leave
    then
  loop
  found 0< if -1 exit then
  found cells ml-class + @ ;

: ml-publish-class ( pkg-a pkg-u cfg-a cfg-u -- )
  { pa pu ca cu | cls }
  pa pu ca cu ml-lookup-class to cls
  cls 0< if
    ML-CLASS-EXPERIMENTAL to cls
    s" validated configuration not yet listed in the supported set (support status is separate from numerical experimentation)" ml-store-lim
    -1 ml-match !
  else
    ml-entries @ 0 ?do
      i cells ml-class + @ cls =
      i cells ml-pkg-a + @ i cells ml-pkg-n + @ pa pu str= and
      i cells ml-cfg-a + @ i cells ml-cfg-n + @ ca cu str= and if
        i ml-match !
        i cells ml-lim-a + @ i cells ml-lim-n + @ ml-store-lim
        leave
      then
    loop
  then
  cls ml-class-v ! ;

: ml-classify ( -- )
  { | aa au idx ca cu pa pu }
  \ 1. architecture identity from metadata
  s" general.architecture"
  s" model loading: GGUF has no general.architecture metadata" ml-kv-required
  to au to aa
  arch-catalog-load
  aa au arch-find-architecture to idx
  idx 0< if
    ." model loading: unsupported model architecture '" aa au type ." '(registered:" cr
    arch-pkg-count @ 0 ?do
      ." model loading:   " i arch-package-architecture type cr
    loop
    s" model loading: unsupported model architecture" exception throw
  then
  \ 2. in-process package compatibility (loaded model preserved)
  idx ml-package-ok
  \ 3. tokenizer compatibility (scratch metadata)
  idx arch-tokenizer-compatible? 0= if
    ." model loading: tokenizer metadata does not match package " idx arch-package-id type cr
    s" model loading: tokenizer metadata does not match the architecture package" exception throw
  then
  \ 4. validated configuration (the package's own pure probe); the support
  \    classification itself is published by ml-record-loaded after the live
  \    load so the public words keep describing the loaded model.
  idx ml-config-of-inspect to cu to ca
  cu 0= if
    ." model loading: no validated configuration for architecture " aa au type cr
    ." model loading: supported configurations:" cr
    ml-entries @ 0 ?do
      i cells ml-pkg-a + @ i cells ml-pkg-n + @ aa au str= if
        ." model loading:   " i cells ml-cfg-a + @ i cells ml-cfg-n + @ type cr
      then
    loop
    s" model loading: unsupported configuration" exception throw
  then
  \ Record the resolved package as the process selection so the upcoming
  \ swap short-circuits in arch-load-index instead of re-including the
  \ package source (which would emit redefinition noise). arch-load-index
  \ re-binds the defers and clears the selection on validation failure.
  idx arch-package-id to pu to pa
  pa arch-sel-buf pu move
  pu arch-sel-len !
  1 arch-sel-set ! ;

\ 010A.1 — instrumentation: number of complete scratch inspections performed
\ since process start. Each fb-load-check performs exactly one; fb-load calls
\ fb-load-check once; the CLI's /load path calls fb-load-check once and then
\ fb-load-swap, so ordinary /load performs the requested validation exactly
\ once per request.
Variable ml-inspection-count 0 ml-inspection-count !
: fb-load-check-count ( -- n ) ml-inspection-count @ ;

: (fb-load-check) ( a u -- )
  { a u | maddr fsize fd }
  a u ml-inspect-map
  to fd to fsize to maddr
  1 ml-inspection-count +!
  ml-save-live
  1 brain-is-open !
  \ The scratch parse allocates only the tables the file needs: a file with
  \ zero tensors leaves g-t-tab (and a zero-KV file leaves g-kv-tab) stale
  \ from a previous parse, which would make the cleanup free already-freed
  \ memory. Reset the pointers so the cleanup owns exactly this parse's
  \ allocations, then restore the saved live pointers afterwards.
  0 g-kv-tab !  0 g-t-tab !
  maddr fsize ['] gguf-parse-mapped catch ?dup if
    >r maddr fsize fd ml-inspect-done ml-restore-live r> throw
  then
  ['] ml-classify catch ?dup if
    >r maddr fsize fd ml-inspect-done ml-restore-live r> throw
  then
  \ 010A.1 — complete structural tensor admission (presence, dimensions,
  \ supported formats) for the validated configuration, evaluated on the
  \ scratch tables while the live Brain stays untouched. Runtime failures
  \ that cannot be predicted from structure (e.g. resource allocation) are
  \ still reported by the swap phase of fb-load / fb-load-swap.
  arch-tensors-ok 0= if
    maddr fsize fd ml-inspect-done
    ml-restore-live
    s" model loading: the candidate does not satisfy the required tensor layout of its validated configuration"
    exception throw
  then
  maddr fsize fd ml-inspect-done
  ml-restore-live ;

: fb-load-check ( a u -- )
  { a u | ea eu }
  a u ml-expand-path to eu to ea
  eu BRAIN-PATH-MAX > if s" model loading: model path too long (max 255)" exception throw then
  ea eu ml-path-stat
  ea eu (fb-load-check) ;

\ --- post-load recording ----------------------------------------------------
\ Updates classification and model information from the live Brain after a
\ successful load. The quantized-tensor summary and working-set figure can only
\ be computed on the live mapping.

Create ml-qcount 64 cells allot

: ml-qappend ( a u -- ) { a u }
  u 0= if exit then
  ml-quant-len @ u + 192 u> if exit then
  a ml-quant-buf ml-quant-len @ + u move
  u ml-quant-len +! ;
: ml-uappend ( u -- ) 0 <# #s #> ml-qappend ;
: ml-cappend ( c -- ) { c }
  ml-quant-len @ 1+ 192 u> if exit then
  c ml-quant-buf ml-quant-len @ + c!
  1 ml-quant-len +! ;

: ml-quant-record ( -- )
  ml-qcount 64 cells 0 fill
  brain-n-tensors 0 ?do
    i brain-tensor-type dup 0< over 63 >= or if
      ." ml: unexpected tensor type " . cr drop
      s" ml: unexpected tensor type" exception throw
    then
    cells ml-qcount + 1 over +!
    drop
  loop
  0 ml-quant-len !
  44 0 ?do
    ml-qcount i cells + @ ?dup 0= if ( skip ) else
      i ggml-type>name ml-qappend
      [char] = ml-cappend
      ml-uappend
      bl ml-cappend
    then
  loop ;

: ml-record-loaded ( -- )
  { | ca cu pa pu }
  \ configuration identity from the live package
  arch-config-id to cu to ca
  ca cu ml-store-cfg
  cu 0= if
    0 ml-class-v !  0 ml-lim-len !  -1 ml-match !
  else
    arch-selected-id to pu to pa
    pa pu ca cu ml-publish-class
  then
  \ legacy 27B identity flag now reports the loaded configuration
  ca cu s" qwen35-27b" str= ml-27b-flag!
  \ informational metadata from the live mapping
  s" general.name" brain-kv-find dup 0< if drop s" " else brain-kv-str then ml-store-name
  s" general.architecture" brain-kv-find dup 0< if drop s" " else brain-kv-str then ml-store-arch
  s" general.parameter_count" brain-kv-find dup 0< if
    drop 0 ml-params-v !
  else
    brain-kv-u64 ml-params-v !
  then
  \ quantized tensor summary and working-set estimate (live tensors/state)
  ml-quant-record
  arch-context-bytes arch-model-scratch-bytes + arch-batch-scratch-bytes + ml-bytes-v ! ;
