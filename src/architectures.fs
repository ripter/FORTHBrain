\ FORTHBrain Experiment 009C — Minimal model-architecture registry and contract.
\
\ Discovery is declarative: architectures/catalog.txt lists package metadata.
\ Package source is loaded only after an architecture has been selected from the
\ open Brain's GGUF metadata. Discovery never executes package source.
\
\ Catalog fields (pipe-separated):
\   package_id | architecture | source | marker | tokenizer_pre | chat_template | capabilities
\
\ The contract below is intentionally small and focused on persistent neural
\ execution. Tokenizer/chat formatting remain separate reusable capabilities.

require brain.fs
require batch-config.fs

32 constant ARCH-MAX-PKG
7 constant ARCH-FIELDS

Create arch-field-a ARCH-MAX-PKG ARCH-FIELDS * cells allot
Create arch-field-n ARCH-MAX-PKG ARCH-FIELDS * cells allot
Variable arch-field-count 0 arch-field-count !
Variable arch-pkg-count 0 arch-pkg-count !
Variable arch-store-len 0 arch-store-len !
Create arch-store 16384 allot
Create arch-src-buf 16384 allot
Variable arch-fd 0 arch-fd !
Variable arch-ior 0 arch-ior !
Variable arch-line-a
Variable arch-line-n
Variable arch-i
Variable arch-p
Variable arch-e
Variable arch-fs
Variable arch-found
Variable arch-look-a
Variable arch-look-n
Variable arch-sel-set 0 arch-sel-set !
Create arch-sel-buf 128 allot
Variable arch-sel-len 0 arch-sel-len !
Create arch-path-buf 1024 allot
Variable arch-base-depth 0 arch-base-depth !

: arch-cat-slurp ( -- addr len )
  s" architectures/catalog.txt" r/o open-file arch-ior ! arch-fd !
  arch-ior @ if 0 0 exit then
  arch-src-buf 16384 arch-fd @ read-file throw { n }
  arch-fd @ close-file throw
  arch-src-buf n ;

: arch-field-store+ ( a n -- )
  { a n }
  arch-pkg-count @ ARCH-FIELDS * arch-field-count @ + ARCH-MAX-PKG ARCH-FIELDS * >= if
    s" arch: too many catalog fields" exception throw
  then
  arch-store-len @ n + 16384 > if s" arch: catalog store full" exception throw then
  arch-store arch-store-len @ + { dst }
  a dst n move
  arch-pkg-count @ ARCH-FIELDS * arch-field-count @ + { fi }
  dst arch-field-a fi cells + !
  n   arch-field-n fi cells + !
  arch-store-len @ n + arch-store-len !
  arch-field-count @ 1+ arch-field-count ! ;

: arch-catalog-add ( a n -- )
  { a n }
  n 0= if exit then
  a c@ [char] # = if exit then
  0 arch-field-count !
  a n + arch-e !
  a arch-fs !
  a arch-p !
  begin arch-p @ arch-e @ < while
    arch-p @ c@ [char] | = if
      arch-fs @ arch-p @ arch-fs @ - arch-field-store+
      arch-p @ 1+ arch-fs !
    then
    arch-p @ 1+ arch-p !
  repeat
  arch-fs @ arch-e @ arch-fs @ - arch-field-store+
  arch-field-count @ ARCH-FIELDS <> if s" arch: catalog line must have 7 fields" exception throw then
  1 arch-pkg-count +! ;

: arch-catalog-load ( -- )
  0 arch-pkg-count !  0 arch-field-count !  0 arch-store-len !
  s" architectures/catalog.txt" file-status nip if exit then
  arch-cat-slurp { a n }
  0 arch-line-a !  0 arch-line-n !
  0 arch-i !
  n 0 do
    a i + c@ 10 = if
      a arch-line-a @ +  i arch-line-a @ -  arch-catalog-add
      i 1+ arch-line-a !
    then
  loop
  a arch-line-a @ +  n arch-line-a @ -  arch-catalog-add ;

: arch-field ( i field -- c-addr u )
  { i f }
  i 7 * f + cells arch-field-a + @
  i 7 * f + cells arch-field-n + @ ;
: arch-package-id ( i -- c-addr u ) 0 arch-field ;
: arch-package-architecture ( i -- c-addr u ) 1 arch-field ;
: arch-package-source ( i -- c-addr u ) 2 arch-field ;
: arch-package-marker ( i -- c-addr u ) 3 arch-field ;
: arch-package-tokenizer-pre ( i -- c-addr u ) 4 arch-field ;
: arch-package-chat-template ( i -- c-addr u ) 5 arch-field ;
: arch-package-capabilities ( i -- c-addr u ) 6 arch-field ;
: arch-catalog-count ( -- n )
  arch-pkg-count @ 0= if arch-catalog-load then
  arch-pkg-count @ ;

: arch-string-eq? ( a u b v -- flag )
  { a u b v }
  u v = if a u b v compare 0= else false then ;

: arch-find-package ( c-addr u -- idx | -1 )
  { ida idu }
  arch-pkg-count @ 0 do
    i arch-package-id ida idu arch-string-eq? if i unloop exit then
  loop
  -1 ;

: arch-find-architecture ( c-addr u -- idx | -1 )
  { aa au }
  arch-pkg-count @ 0 do
    i arch-package-architecture aa au arch-string-eq? if i unloop exit then
  loop
  -1 ;

: arch-tokenizer-compatible? ( i -- flag )
  { idx }
  idx arch-package-tokenizer-pre { pa pu }
  pa pu s" any" str= pa pu s" none" str= or if true exit then
  s" tokenizer.ggml.pre" brain-kv-find dup 0< if drop false exit then
  brain-kv-str pa pu arch-string-eq? ;

: arch-selected? ( -- flag ) arch-sel-set @ 0<> ;
: arch-selected-id ( -- c-addr u ) arch-sel-set @ if arch-sel-buf arch-sel-len @ else s" none" then ;

\ Contract words, overridden by the selected architecture package.
Defer arch-validate
Defer arch-validate-experimental-27b
Defer arch-alloc
Defer arch-free
Defer arch-model-vocab
Defer arch-model-context
Defer arch-model-layers
Defer arch-model-width
Defer arch-model-scratch-bytes
Defer arch-batch-scratch-bytes
Defer arch-context-used
Defer arch-context-history
Defer arch-context-pos0
Defer arch-context-capacity
Defer arch-context-bytes
Defer arch-cache-valid?
Defer arch-invalidate
Defer arch-reset
Defer arch-rebuild
Defer arch-prefill
Defer arch-forward-last
Defer arch-step
Defer arch-ops-info
Defer arch-ops-summary
Defer arch-execution-kind
Defer arch-use-precision
Defer arch-use-reference
\ 010A: pure metadata probe returning the validated configuration id of the
\ currently visible Brain (live or inspection tables), e.g. "qwen35-27b", or
\ the empty string when no validated configuration matches. Packages override
\ it; the engine uses it for classification without duplicating package
\ selection logic.
Defer arch-config-id ( -- c-addr u )
Defer arch-max-context ( -- n )
: arch-max-context-default ( -- n ) 4096 ;
' arch-max-context-default is arch-max-context

\ 010A.1: pure, allocation-free tensor-admission predicate for the currently
\ visible Brain (live or inspection tables): whether the validated
\ configuration's required tensor presence, dimensions and supported formats
\ are satisfied. Runs during fb-load-check pre-flight (complete structural
\ admission); packages implement it from the same shape/type expectations
\ their initialization validation uses. Default: no additional tensor
\ requirements (configurations whose probe already validates tensors
\ completely, e.g. the 27B profile, delegate to it).
Defer arch-tensors-ok ( -- flag )
: arch-tensors-ok-default ( -- flag ) true ;
' arch-tensors-ok-default is arch-tensors-ok

\ 010A.1 — shared pure tensor-admission helper used by the packages'
\ arch-tensors-ok predicates. Read-only against the currently visible GGUF
\ tables (live Brain or scratch inspection), no allocation, no state writes
\ — safe during a pre-flight that must not disturb a loaded model. On
\ failure a concrete detail line is printed and false is returned; the
\ loader throws the summary diagnostic.
\
\ fb-tensor-req ( na nu type-mask nd ne0 ne1 -- flag )
\   The named tensor must be present, with rank nd, a type bit in
\   type-mask (bit (type) set), ne0 == ne0, and (when nd = 2) ne1 == ne1.
\   nd = 1 ignores ne1.
\ This lives in the contract module (not in model-load.fs) because the
\ architecture packages are also required standalone (without the loader).

: fb-tensor-req ( na nu type-mask nd ne0 ne1 -- flag )
  { na nu mask nd n0 n1 | tid }
  na nu brain-tensor-find to tid
  tid 0< if
    ." model loading: required tensor " na nu type ."  is missing" cr
    false exit
  then
  tid brain-tensor-ndims nd <> if
    ." model loading: required tensor " na nu type
    ."  has rank " tid brain-tensor-ndims . ."  (expected " nd . ." )" cr
    false exit
  then
  tid brain-tensor-type 1 swap lshift mask and 0= if
    ." model loading: required tensor " na nu type
    ."  has unsupported format " tid brain-tensor-type . cr
    false exit
  then
  tid 0 brain-tensor-ne n0 <> if
    ." model loading: required tensor " na nu type
    ."  has dimension " tid 0 brain-tensor-ne . ."  (expected " n0 . ." )" cr
    false exit
  then
  nd 2 = if
    tid 1 brain-tensor-ne n1 <> if
      ." model loading: required tensor " na nu type
      ."  has second dimension " tid 1 brain-tensor-ne . ."  (expected " n1 . ." )" cr
      false exit
    then
  then
  true ;

: arch-none ( -- ) s" arch: no architecture implementation selected" exception throw ;
: arch-none-config ( -- c-addr u ) 0 0 ;
: arch-no-profiles ( -- ) s" numerical profiles are available for Qwen Brains" exception throw ;
: arch-none-history ( -- addr len ) 0 0 ;
: arch-zero-pos0 ( -- n ) 0 ;
: arch-zero-batch-scratch ( -- n ) 0 ;
: arch-none-drop ( n -- ) drop arch-none ;
: arch-none-prefill ( a n l -- ) 2drop drop arch-none ;
' arch-none is arch-validate
' arch-none is arch-validate-experimental-27b
' arch-none-drop is arch-alloc
' arch-none is arch-free
' arch-none is arch-model-vocab
' arch-none is arch-model-context
' arch-none is arch-model-layers
' arch-none is arch-model-width
' arch-none is arch-model-scratch-bytes
' arch-zero-batch-scratch is arch-batch-scratch-bytes
' arch-none is arch-context-used
' arch-none-history is arch-context-history
' arch-zero-pos0 is arch-context-pos0
' arch-none is arch-context-capacity
' arch-none is arch-context-bytes
' arch-none is arch-cache-valid?
' arch-none is arch-invalidate
' arch-none is arch-reset
' arch-none-drop is arch-rebuild
' arch-none-prefill is arch-prefill
' arch-none-prefill is arch-forward-last
' arch-none-drop is arch-step
' arch-none is arch-ops-info
' arch-none is arch-ops-summary
' arch-none is arch-execution-kind
' arch-no-profiles is arch-use-precision
' arch-no-profiles is arch-use-reference
' arch-none-config is arch-config-id

: ?arch-ready ( -- )
  ?brain-open
  arch-selected? 0= if s" arch: select an architecture before execution" exception throw then ;

: ?arch-cache-valid ( -- )
  ?arch-ready
  arch-cache-valid? 0= if
    s" arch: persistent execution state is invalid; reset or rebuild" exception throw
  then ;

: arch-source-abs ( c-addr u -- c-addr u )
  { a u }
  arch-path-buf 1024 get-dir nip { dlen } \ get-dir returns ( buffer length )
  dlen u + 2 + 1024 > if s" arch: source path too long" exception throw then
  [char] / arch-path-buf dlen + c!
  arch-path-buf dlen 1+ + { dst }
  a dst u move
  arch-path-buf dlen 1+ u + ;

: arch-load-index ( idx -- flag )
  { idx }
  depth arch-base-depth !
  \ Validation can reject a Brain without unloading the package's bindings.
  idx arch-package-id arch-sel-buf arch-sel-len @ arch-string-eq? if
    1 arch-sel-set ! true exit
  then
  arch-selected? if
    \ The selected package's Forth definitions cannot be unloaded. Loading a
    \ different architecture in the same process is therefore unsupported.
    s" arch: one architecture per process; restart to load a different Brain"
    exception throw
  then
  0 arch-sel-len !
  ['] arch-none is arch-validate-experimental-27b
  ['] arch-zero-pos0 is arch-context-pos0
  ['] arch-zero-batch-scratch is arch-batch-scratch-bytes
  ['] arch-none is arch-invalidate
  ['] arch-no-profiles is arch-use-precision
  ['] arch-no-profiles is arch-use-reference
  ['] arch-none-config is arch-config-id
  ['] arch-max-context-default is arch-max-context
  ['] arch-tensors-ok-default is arch-tensors-ok
  idx arch-package-source arch-source-abs included
  begin depth arch-base-depth @ > while drop repeat
  idx arch-package-id arch-sel-buf swap move
  idx arch-package-id nip arch-sel-len !
  1 arch-sel-set !
  true ;

: arch-load-package ( c-addr u -- flag )
  { ida idu }
  idu 128 > if s" arch: package id too long" exception throw then
  arch-catalog-load
  ida idu arch-find-package dup 0< if drop false exit then
  arch-load-index ;

: (arch-select) ( experimental-27b? -- )
  { experimental }
  ?brain-open
  s" general.architecture" brain-kv-find dup 0< if
    drop s" arch: GGUF has no general.architecture" exception throw
  then
  brain-kv-str arch-look-n ! arch-look-a !
  experimental if
    arch-look-a @ arch-look-n @ s" qwen35" str= 0= if
      s" arch: experimental 27B load requires the Qwen3.8-27B text trunk" exception throw
    then
  then
  arch-catalog-load
  arch-look-a @ arch-look-n @ arch-find-architecture
  dup 0< if
    drop
    s" arch: no package for architecture " arch-look-a @ arch-look-n @ type cr
    s" arch: unsupported model architecture" exception throw
  then
  dup arch-tokenizer-compatible? 0= if
    drop s" arch: tokenizer metadata does not match the package" exception throw
  then
  arch-load-index 0= if s" arch: package load failed" exception throw then
  \ A package whose own validation rejects the loaded Brain must not remain
  \ selected: report the concrete diagnostic and leave the registry unselected.
  experimental if ['] arch-validate-experimental-27b else ['] arch-validate then
  catch ?dup if
    0 arch-sel-set !
    throw
  then ;

: arch-select ( -- ) false (arch-select) ;
: arch-select-experimental-27b ( -- ) true (arch-select) ;

: arch-info ( -- )
  arch-catalog-load
  ." architecture_packages=" arch-pkg-count @ . cr
  arch-pkg-count @ 0 do
    ."   " i arch-package-id type
    ."  arch=" i arch-package-architecture type
    ."  tokenizer=" i arch-package-tokenizer-pre type
    ."  template=" i arch-package-chat-template type cr
  loop
  ." selected=" arch-selected-id type cr ;
