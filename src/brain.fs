\ FORTHBrain Experiment 005 — Minimal Brain Interface & Real Tensor Execution
\
\ Manages a single open read-only memory-mapped GGUF Brain using Gforth's built-in
\ POSIX mmap/munmap facilities (unix/mmap.fs) and pure-Forth GGUF parser (src/gguf.fs).
\
\ Ownership & Concurrency Policy:
\   - Supports one open Brain at a time (enforced by brain-is-open).
\   - File is mapped read-only (PROT_READ, MAP_PRIVATE); weights are accessed directly
\     in place without copying.
\   - Closing a Brain while a parallel worker operation is active (pool-busy <> 0)
\     is explicitly rejected via ?matvec-quiescent.
\   - All tensor data pointers become invalid immediately upon `brain-close`.

require unix/mmap.fs
require gguf.fs
require interactive-gemv.fs

Variable brain-is-open   0 brain-is-open !
Variable brain-fd        0 brain-fd !
Variable brain-map-addr  0 brain-map-addr !
Variable brain-map-size  0 brain-map-size !
Variable brain-open-us   0 brain-open-us !
Variable brain-gen-id    0 brain-gen-id !
\ Optional cleanup hook invoked strictly before munmap() releases the mapped
\ GGUF region (e.g. so a GPU backend holding a no-copy buffer wrapper over the
\ mapping drains in-flight work and releases its wrapper first). Default: noop.
\   Data stack:  ( -- )
\   FP stack:    ( -- )
Defer brain-before-unmap ( -- )
' noop is brain-before-unmap
256 constant BRAIN-PATH-MAX
Create brain-path-buf BRAIN-PATH-MAX allot
Variable brain-path-len  0 brain-path-len !

: brain-open? ( -- flag )
  brain-is-open @ 0<> ;

: ?brain-open ( -- )
  brain-open? 0= if s" brain: no Brain currently open" exception throw then ;

: brain-unmap-close ( -- )
  ['] brain-before-unmap catch drop
  brain-map-addr @ ?dup if
    brain-map-size @ munmap drop
    0 brain-map-addr !  0 brain-map-size !
  then
  brain-fd @ ?dup if
    close-file drop
    0 brain-fd !
  then
  gguf-free-tables
  0 brain-path-len !
  0 brain-is-open ! ;

\ Open and read-only mmap a GGUF Brain file, then parse header, metadata, and tensors.
\ Stack effect: ( c-addr u -- )
: brain-open ( c-addr u -- )
  ?matvec-quiescent
  brain-open? if 2drop s" brain: a Brain is already open (close first)" exception throw then
  dup 0= over BRAIN-PATH-MAX > or if 2drop s" brain: invalid path length" exception throw then
  2dup brain-path-buf swap move  dup brain-path-len !
  utime drop { t0 }
  r/o open-file throw dup brain-fd !
  file-size throw drop { fsize }
  fsize 0 <= if
    brain-unmap-close
    s" brain: empty file" exception throw
  then
  0 fsize PROT_READ MAP_PRIVATE brain-fd @ fileno 0 mmap { maddr }
  maddr MAP_FAILED = if
    brain-unmap-close
    s" brain: mmap failed" exception throw
  then
  maddr brain-map-addr !
  fsize brain-map-size !
  utime drop t0 - brain-open-us !
  maddr fsize ['] gguf-parse-mapped catch ?dup if
    brain-unmap-close
    throw
  then
  1 brain-gen-id +!
  1 brain-is-open ! ;

\ Safely close the open Brain (rejected if parallel worker pool is busy).
: brain-close ( -- )
  ?matvec-quiescent
  brain-open? 0= if exit then
  brain-unmap-close ;

\ --- Brain identity & timing diagnostics ---
: brain-path       ( -- c-addr u ) ?brain-open brain-path-buf brain-path-len @ ;
: brain-file-size  ( -- u )        ?brain-open brain-map-size @ ;
: brain-version    ( -- u )        ?brain-open g-version @ ;
: brain-alignment  ( -- u )        ?brain-open g-align @ ;
: brain-data-off   ( -- u )        ?brain-open g-data-off @ ;
: brain-n-kv       ( -- u )        ?brain-open g-nkv @ ;
: brain-n-tensors  ( -- u )        ?brain-open g-ntensors @ ;

\ --- Metadata inspection API ---
: ?kv-idx ( idx -- rec )
  ?brain-open
  dup 0< over g-nkv @ >= or if drop s" brain: metadata index out of range" exception throw then
  kv-rec ;

: brain-kv-find ( c-addr u -- idx | -1 )
  ?brain-open gguf-find-kv-internal ;

: brain-kv-key ( idx -- c-addr u )
  ?kv-idx dup KV-KEY-ADDR + @ swap KV-KEY-LEN + @ ;

: brain-kv-type ( idx -- u )
  ?kv-idx KV-VTYPE + @ ;

: brain-kv-str ( idx -- c-addr u )
  ?kv-idx dup KV-VTYPE + @ GGUF-T-STRING <> if drop s" brain: kv is not string" exception throw then
  dup KV-DATA-ADDR + @ swap KV-DATA-BYTES + @ ;

: brain-kv-u8   ( idx -- u ) ?kv-idx dup KV-VTYPE + @ GGUF-T-UINT8  <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ c@ ;
: brain-kv-i8   ( idx -- n ) ?kv-idx dup KV-VTYPE + @ GGUF-T-INT8   <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ g-s8@ ;
: brain-kv-u16  ( idx -- u ) ?kv-idx dup KV-VTYPE + @ GGUF-T-UINT16 <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ w@ ;
: brain-kv-i16  ( idx -- n ) ?kv-idx dup KV-VTYPE + @ GGUF-T-INT16  <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ sw@ ;
: brain-kv-u32  ( idx -- u ) ?kv-idx dup KV-VTYPE + @ GGUF-T-UINT32 <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ l@ ;
: brain-kv-i32  ( idx -- n ) ?kv-idx dup KV-VTYPE + @ GGUF-T-INT32  <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ sl@ ;
: brain-kv-u64  ( idx -- u ) ?kv-idx dup KV-VTYPE + @ GGUF-T-UINT64 <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ @ ;
: brain-kv-i64  ( idx -- n ) ?kv-idx dup KV-VTYPE + @ GGUF-T-INT64  <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ @ ;
: brain-kv-bool ( idx -- f ) ?kv-idx dup KV-VTYPE + @ GGUF-T-BOOL   <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ c@ 0<> ;
: brain-kv-f32  ( idx -- ) ( F: -- r ) ?kv-idx dup KV-VTYPE + @ GGUF-T-FLOAT32 <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ sf@ ;
: brain-kv-f64  ( idx -- ) ( F: -- r ) ?kv-idx dup KV-VTYPE + @ GGUF-T-FLOAT64 <> if drop s" brain: kv type mismatch" exception throw then KV-DATA-ADDR + @ df@ ;

: brain-kv-arr-type ( idx -- u )
  ?kv-idx dup KV-VTYPE + @ GGUF-T-ARRAY <> if drop s" brain: kv is not array" exception throw then
  KV-ATYPE + @ ;

: brain-kv-arr-len ( idx -- u )
  ?kv-idx dup KV-VTYPE + @ GGUF-T-ARRAY <> if drop s" brain: kv is not array" exception throw then
  KV-ALEN + @ ;

\ Access i-th string in a GGUF string array directly inside mmap (zero copy)
: brain-kv-arr-str ( idx elem-i -- c-addr u )
  { idx ei }
  idx ?kv-idx { rec }
  rec KV-VTYPE + @ GGUF-T-ARRAY <> rec KV-ATYPE + @ GGUF-T-STRING <> or if
    s" brain: kv is not a string array" exception throw
  then
  ei 0< ei rec KV-ALEN + @ u>= or if s" brain: array index out of range" exception throw then
  rec KV-DATA-ADDR + @ { ptr }
  ei 0 ?do
    ptr @ 8 + ptr + to ptr
  loop
  ptr 8 +  ptr @ ;

\ Access i-th int32 element of a GGUF int32 array directly inside mmap (zero copy).
: brain-kv-arr-i32 ( idx elem-i -- n )
  { idx ei }
  idx ?kv-idx { rec }
  rec KV-VTYPE + @ GGUF-T-ARRAY <> rec KV-ATYPE + @ GGUF-T-INT32 <> or if
    s" brain: kv is not an int32 array" exception throw
  then
  ei 0< ei rec KV-ALEN + @ u>= or if s" brain: array index out of range" exception throw then
  rec KV-DATA-ADDR + @ ei 4 * + sl@ ;

\ --- Tensor directory inspection API ---
: ?t-idx ( tid -- rec )
  ?brain-open
  dup 0< over g-ntensors @ >= or if drop s" brain: tensor index out of range" exception throw then
  t-rec ;

: brain-tensor-find ( c-addr u -- tid | -1 )
  ?brain-open
  { na nu }
  g-ntensors @ 0 ?do
    i t-rec dup T-NAME-ADDR + @ swap T-NAME-LEN + @
    na nu str= if i unloop exit then
  loop
  -1 ;

: brain-tensor-name      ( tid -- c-addr u ) ?t-idx dup T-NAME-ADDR + @ swap T-NAME-LEN + @ ;
: brain-tensor-ndims     ( tid -- u )        ?t-idx T-NDIMS + @ ;
: brain-tensor-ne        ( tid dim -- n )
  dup 0< over GGUF-MAX-DIMS >= or if 2drop s" brain: dim out of range (0..3)" exception throw then
  swap ?t-idx T-NE0 + swap cells + @ ;
: brain-tensor-type      ( tid -- u )        ?t-idx T-TYPE + @ ;
: brain-tensor-type-name ( tid -- c-addr u ) brain-tensor-type ggml-type>name ;
: brain-tensor-offset    ( tid -- u )        ?t-idx T-ROFF + @ ;
: brain-tensor-file-off  ( tid -- u )        brain-tensor-offset g-data-off @ + ;
: brain-tensor-nelems    ( tid -- u )        ?t-idx T-NELEMS + @ ;
: brain-tensor-nbytes    ( tid -- u )        ?t-idx T-NBYTES + @ ;
: brain-tensor-exec?     ( tid -- flag )     ?t-idx T-EXEC + @ ;

\ Obtain bounded read-only mapped tensor data view ( addr nbytes )
: brain-tensor-data ( tid -- addr nbytes )
  ?t-idx { rec }
  brain-map-addr @ g-data-off @ + rec T-ROFF + @ +
  rec T-NBYTES + @ ;

: brain-tensor-info ( tid -- )
  dup { tid }
  ." tensor[" tid 0 .r ." ] "
  tid brain-tensor-name type
  ."  type=" tid brain-tensor-type-name type
  ."  dims=[" tid brain-tensor-ndims 0 ?do
    tid i brain-tensor-ne 0 .r
    i 1+ tid brain-tensor-ndims < if ." ," then
  loop ." ]"
  ."  nbytes=" tid brain-tensor-nbytes 0 .r
  ."  file_off=" tid brain-tensor-file-off 0 .r
  ."  exec=" tid brain-tensor-exec? if ." yes" else ." no" then cr ;

: brain-list-tensors ( -- )
  ?brain-open
  g-ntensors @ 0 ?do i brain-tensor-info loop ;

\ Smallest row count of any 2-D weight matrix above the pool's unpartitioned
\ inline ceiling (64). The pool GEMV/GEMM wrappers run M <= 64 single-caller;
\ matrices with 65 <= M < 4*workers are the only shapes whose effective worker
\ partition (and therefore odd-tail reduction tree) can change with the worker
\ count. 0 = no such matrix. Requires an open Brain.
: brain-min-partitioned-m ( -- n )
  ?brain-open
  0 { min-m }
  brain-n-tensors 0 ?do
    i brain-tensor-ndims 2 = if
      i 1 brain-tensor-ne { rows }
      rows 64 > if
        min-m 0= rows min-m < or if rows to min-m then
      then
    then
  loop
  min-m ;

: brain-list-kv ( -- )
  ?brain-open
  g-nkv @ 0 ?do
    ." kv[" i 0 .r ." ] " i brain-kv-key type
    ."  (" i brain-kv-type gguf-vtype>name type ." )"
    i brain-kv-type case
      GGUF-T-STRING  of ."  = " i brain-kv-str 48 min type endof
      GGUF-T-UINT32  of ."  = " i brain-kv-u32 0 .r endof
      GGUF-T-INT32   of ."  = " i brain-kv-i32 0 .r endof
      GGUF-T-UINT64  of ."  = " i brain-kv-u64 0 .r endof
      GGUF-T-BOOL    of ."  = " i brain-kv-bool if ." true" else ." false" then endof
      GGUF-T-FLOAT32 of ."  = " i brain-kv-f32 f. endof
      GGUF-T-ARRAY   of ."  len=" i brain-kv-arr-len 0 .r
                        ."  elem=" i brain-kv-arr-type gguf-vtype>name type endof
    endcase
    cr
  loop ;

: brain-info ( -- )
  ?brain-open
  ." Brain: " brain-path type cr
  ."   file_size=" brain-file-size 0 .r ."  B  version=" brain-version 0 .r
  ."  align=" brain-alignment 0 .r ."  data_off=" brain-data-off 0 .r cr
  ."   n_kv=" brain-n-kv 0 .r ."  n_tensors=" brain-n-tensors 0 .r
  ."  (open_us=" brain-open-us @ 0 .r
  ."  meta_us=" g-meta-us @ 0 .r
  ."  tdir_us=" g-tdir-us @ 0 .r ." )" cr
  s" general.architecture" brain-kv-find dup 0>= if
    ."   architecture=" brain-kv-str type cr
  else drop then
  s" general.name" brain-kv-find dup 0>= if
    ."   name=" brain-kv-str type cr
  else drop then ;

\ --- Direct real-tensor execution through replaceable `matvec-q4-q8` ---
\ GGML 2D weight tensor convention: ne[0] = K (contiguous row elements), ne[1] = M (rows).
\ Executes directly against the read-only mapped weight bytes with zero copying.
\ Stack effect: ( tid x y -- )
: brain-matvec-q4-q8 ( tid x y -- )
  { tid x y }
  tid brain-tensor-exec? 0= if
    s" brain: tensor is not an executable 2D Q4_0 matrix" exception throw
  then
  tid brain-tensor-data drop   \ W (mapped read-only address)
  x
  y
  tid 1 brain-tensor-ne        \ M = ne[1] (output rows)
  tid 0 brain-tensor-ne        \ K = ne[0] (contiguous columns per row)
  matvec-q4-q8 ;
