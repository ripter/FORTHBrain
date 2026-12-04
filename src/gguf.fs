\ FORTHBrain Experiment 005 — Pure-Forth GGUF v3 Binary Parser & Validator
\
\ Parses little-endian GGUF version 3 files directly over a read-only mmap buffer
\ using bounded unsigned arithmetic (zero copying of metadata arrays or tensor bytes).
\ Verified against pinned GGML/llama.cpp commit fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3.
\
\ No C/C++/GGML/Python code is called to implement this parser.

require progress.fs

\ --- GGUF format constants ---
3          constant GGUF-SUPPORTED-VERSION
32         constant GGUF-DEFAULT-ALIGN
64         constant GGUF-MAX-TENSOR-NAME    \ GGML_MAX_NAME = 64
4          constant GGUF-MAX-DIMS           \ GGML_MAX_DIMS = 4
1048576    constant GGUF-MAX-KV             \ upper sanity bound on KV count
1048576    constant GGUF-MAX-TENSORS        \ upper sanity bound on tensor count
16777216   constant GGUF-MAX-STR-LEN        \ 16 MiB cap on any single string
16777216   constant GGUF-MAX-ARR-LEN        \ 16M cap on any metadata array
$7fffffffffffffff constant MAX-I64

\ GGUF metadata value type IDs (gguf.h enum gguf_type)
0  constant GGUF-T-UINT8
1  constant GGUF-T-INT8
2  constant GGUF-T-UINT16
3  constant GGUF-T-INT16
4  constant GGUF-T-UINT32
5  constant GGUF-T-INT32
6  constant GGUF-T-FLOAT32
7  constant GGUF-T-BOOL
8  constant GGUF-T-STRING
9  constant GGUF-T-ARRAY
10 constant GGUF-T-UINT64
11 constant GGUF-T-INT64
12 constant GGUF-T-FLOAT64
13 constant GGUF-T-COUNT

\ GGML tensor type count (ggml.h enum ggml_type, pinned commit fe14cad5)
44 constant GGML-TYPE-COUNT
2  constant GGML-TYPE-Q4-0

\ ---------------------------------------------------------------------------
\ GGML tensor type metadata table (44 entries: blck_size, type_size, name)
\ Exact match to pinned libggml-base.dylib (ggml.c type_traits).
\ Removed types have blck_size = 0 and are rejected on load.
\ ---------------------------------------------------------------------------

Create ggml-blck-tab
  1 , 1 , 32 , 32 , 0 , 0 , 32 , 32 , 32 , 32 ,
  256 , 256 , 256 , 256 , 256 , 256 , 256 , 256 , 256 , 256 ,
  32 , 256 , 256 , 256 , 1 , 1 , 1 , 1 , 1 , 256 ,
  1 , 0 , 0 , 0 , 256 , 256 , 0 , 0 , 0 , 32 ,
  64 , 128 , 64 , 1 ,

Create ggml-size-tab
  4 , 2 , 18 , 20 , 0 , 0 , 22 , 24 , 34 , 36 ,
  84 , 110 , 144 , 176 , 210 , 292 , 66 , 74 , 98 , 50 ,
  18 , 110 , 82 , 136 , 1 , 2 , 4 , 8 , 8 , 56 ,
  2 , 0 , 0 , 0 , 54 , 66 , 0 , 0 , 0 , 17 ,
  36 , 18 , 18 , 1 ,

: ggml-type-blck ( type -- u )
  dup 0< over GGML-TYPE-COUNT >= or if drop 0 exit then
  cells ggml-blck-tab + @ ;

: ggml-type-bsize ( type -- u )
  dup 0< over GGML-TYPE-COUNT >= or if drop 0 exit then
  cells ggml-size-tab + @ ;

: ggml-type>name ( type -- c-addr u )
  case
    0  of s" f32"     endof  1  of s" f16"     endof
    2  of s" q4_0"    endof  3  of s" q4_1"    endof
    6  of s" q5_0"    endof  7  of s" q5_1"    endof
    8  of s" q8_0"    endof  9  of s" q8_1"    endof
    10 of s" q2_K"    endof  11 of s" q3_K"    endof
    12 of s" q4_K"    endof  13 of s" q5_K"    endof
    14 of s" q6_K"    endof  15 of s" q8_K"    endof
    16 of s" iq2_xxs" endof  17 of s" iq2_xs"  endof
    18 of s" iq3_xxs" endof  19 of s" iq1_s"   endof
    20 of s" iq4_nl"  endof  21 of s" iq3_s"   endof
    22 of s" iq2_s"   endof  23 of s" iq4_xs"  endof
    24 of s" i8"      endof  25 of s" i16"     endof
    26 of s" i32"     endof  27 of s" i64"     endof
    28 of s" f64"     endof  29 of s" iq1_m"   endof
    30 of s" bf16"    endof  34 of s" tq1_0"   endof
    35 of s" tq2_0"   endof  39 of s" mxfp4"   endof
    40 of s" nvfp4"   endof  41 of s" q1_0"    endof
    42 of s" q2_0"    endof  43 of s" f8_e4m3" endof
    s" unknown" rot
  endcase ;

: gguf-vtype>name ( vtype -- c-addr u )
  case
    0  of s" uint8"   endof  1  of s" int8"    endof
    2  of s" uint16"  endof  3  of s" int16"   endof
    4  of s" uint32"  endof  5  of s" int32"   endof
    6  of s" float32" endof  7  of s" bool"    endof
    8  of s" string"  endof  9  of s" array"   endof
    10 of s" uint64"  endof  11 of s" int64"   endof
    12 of s" float64" endof
    s" invalid" rot
  endcase ;

\ Byte size of fixed-width GGUF scalar type; 0 if string/array/invalid
: gguf-scalar-bytes ( vtype -- u )
  case
    0  of 1 endof  1  of 1 endof  7  of 1 endof
    2  of 2 endof  3  of 2 endof
    4  of 4 endof  5  of 4 endof  6  of 4 endof
    10 of 8 endof  11 of 8 endof  12 of 8 endof
    0 swap
  endcase ;

\ ---------------------------------------------------------------------------
\ Parser state & bounded binary reader (all reads checked against mapped size)
\ ---------------------------------------------------------------------------

Variable g-base         0 g-base !
Variable g-size         0 g-size !
Variable g-pos          0 g-pos !
Variable g-version      0 g-version !
Variable g-align        GGUF-DEFAULT-ALIGN g-align !
Variable g-data-off     0 g-data-off !
Variable g-nkv          0 g-nkv !
Variable g-ntensors     0 g-ntensors !
Variable g-kv-tab       0 g-kv-tab !
Variable g-t-tab        0 g-t-tab !
Variable g-meta-us      0 g-meta-us !
Variable g-tdir-us      0 g-tdir-us !

7 cells constant KV-REC-SIZE
12 cells constant T-REC-SIZE

\ Field offsets in KV record (56 bytes)
0 cells constant KV-KEY-ADDR
1 cells constant KV-KEY-LEN
2 cells constant KV-VTYPE
3 cells constant KV-ATYPE
4 cells constant KV-ALEN
5 cells constant KV-DATA-ADDR
6 cells constant KV-DATA-BYTES

\ Field offsets in Tensor record (96 bytes)
0 cells  constant T-NAME-ADDR
1 cells  constant T-NAME-LEN
2 cells  constant T-NDIMS
3 cells  constant T-NE0
4 cells  constant T-NE1
5 cells  constant T-NE2
6 cells  constant T-NE3
7 cells  constant T-TYPE
8 cells  constant T-ROFF
9 cells  constant T-NELEMS
10 cells constant T-NBYTES
11 cells constant T-EXEC

: g-rem ( -- u )
  g-size @ g-pos @ - ;

\ Advance cursor by u bytes, returning pointer to start; throws on OOB or wrap.
: g-take ( u -- addr )
  dup g-rem u> if drop s" gguf: truncated or out-of-bounds read" exception throw then
  g-base @ g-pos @ +
  swap g-pos +! ;

: g-u8@  ( -- u ) 1 g-take c@ ;
: g-u32@ ( -- u ) 4 g-take l@ ;
: g-i32@ ( -- n ) 4 g-take sl@ ;
: g-u64@ ( -- u ) 8 g-take @ ;
: g-i64@ ( -- n ) 8 g-take @ ;

: g-str@ ( -- addr u )
  g-u64@
  dup GGUF-MAX-STR-LEN u> if drop s" gguf: string length exceeds limit" exception throw then
  dup g-take swap ;

: kv-rec ( idx -- rec )
  KV-REC-SIZE * g-kv-tab @ + ;

: t-rec ( idx -- rec )
  T-REC-SIZE * g-t-tab @ + ;

\ Helper: signed 8-bit load
: g-s8@ ( addr -- n )
  c@ 128 xor 128 - ;

\ Helper: power-of-two test ( u -- flag )
: power-of-2? ( u -- flag )
  dup 0> swap dup 1- and 0= and ;

\ Helper: unsigned overflow-safe alignment padding: align_up(pos, align)
: align-up-checked ( pos align -- pos' )
  1- { pos mask }
  pos mask + dup pos u< if s" gguf: alignment overflow" exception throw then
  mask invert and ;

\ Helper: safe positive int64 multiply ( a b -- prod )
: safe-mul-i64 ( a b -- prod )
  2dup 0= swap 0= or if 2drop 0 exit then
  2dup 0< swap 0< or if s" gguf: negative dimension in product" exception throw then
  MAX-I64 over / 2 pick u< if s" gguf: integer overflow in element count" exception throw then
  * ;

\ Helper: safe unsigned multiply ( a b -- prod )
: safe-mul-u64 ( a b -- prod )
  2dup 0= swap 0= or if 2drop 0 exit then
  -1 over u/ 2 pick u< if s" gguf: unsigned overflow in byte size" exception throw then
  * ;

\ ---------------------------------------------------------------------------
\ Header, Metadata KV, and Tensor Directory Parsing
\ ---------------------------------------------------------------------------

: gguf-free-tables ( -- )
  g-kv-tab @ ?dup if free throw 0 g-kv-tab ! then
  g-t-tab  @ ?dup if free throw 0 g-t-tab  ! then
  0 g-nkv !  0 g-ntensors !  0 g-version !
  GGUF-DEFAULT-ALIGN g-align !  0 g-data-off ! ;

: gguf-parse-header ( -- )
  g-size @ 24 u< if s" gguf: file smaller than 24-byte header" exception throw then
  4 g-take 4 s" GGUF" str= 0= if s" gguf: invalid magic (expected GGUF)" exception throw then
  g-u32@
  dup $03000000 = if drop s" gguf: unsupported big-endian GGUF file" exception throw then
  dup GGUF-SUPPORTED-VERSION <> if drop s" gguf: unsupported GGUF version (only v3 supported)" exception throw then
  g-version !
  g-i64@
  dup 0< over GGUF-MAX-TENSORS > or if drop s" gguf: invalid tensor count" exception throw then
  g-ntensors !
  g-i64@
  dup 0< over GGUF-MAX-KV > or if drop s" gguf: invalid metadata KV count" exception throw then
  g-nkv !
  \ Bound allocation before calling allocate: each KV >= 12B, each tensor >= 24B
  g-nkv @ 12 safe-mul-u64 g-ntensors @ 24 safe-mul-u64 + g-rem u> if
    s" gguf: header counts exceed file size" exception throw
  then ;

: gguf-dup-kv? ( addr u count -- flag )
  { ka ku cnt }
  cnt 0 ?do
    i kv-rec dup KV-KEY-ADDR + @ swap KV-KEY-LEN + @
    ka ku str= if true unloop exit then
  loop
  false ;

: gguf-parse-kv-array ( rec -- )
  { rec }
  g-u32@ { atype }
  atype GGUF-T-COUNT u>= atype GGUF-T-ARRAY = or if
    s" gguf: invalid or nested array element type" exception throw
  then
  g-u64@ { alen }
  alen GGUF-MAX-ARR-LEN u> if s" gguf: array length exceeds limit" exception throw then
  atype rec KV-ATYPE + !
  alen  rec KV-ALEN  + !
  g-base @ g-pos @ + rec KV-DATA-ADDR + !
  g-pos @ { start-pos }
  atype GGUF-T-STRING = if
    \ Each string element needs at least 8 bytes for length prefix
    alen 8 safe-mul-u64 g-rem u> if s" gguf: string array count exceeds remaining bytes" exception throw then
    alen 0 ?do g-str@ 2drop loop
    g-pos @ start-pos - rec KV-DATA-BYTES + !
  else
    atype gguf-scalar-bytes { esz }
    esz 0= if s" gguf: invalid array scalar type" exception throw then
    alen esz safe-mul-u64 { total }
    total g-take drop
    total rec KV-DATA-BYTES + !
  then ;

: gguf-parse-kv-section ( -- )
  utime drop { t0 }
  g-nkv @ 0= if 0 g-meta-us ! exit then
  g-nkv @ KV-REC-SIZE * allocate throw g-kv-tab !
  g-nkv @ 0 do
    i kv-rec { rec }
    g-str@ { ka ku }
    ku 0= if s" gguf: empty metadata key" exception throw then
    ka ku i gguf-dup-kv? if s" gguf: duplicate metadata key" exception throw then
    ka rec KV-KEY-ADDR + !
    ku rec KV-KEY-LEN  + !
    0  rec KV-ATYPE + !
    1  rec KV-ALEN  + !
    g-u32@ { vt }
    vt GGUF-T-COUNT u>= if s" gguf: invalid metadata value type" exception throw then
    vt rec KV-VTYPE + !
    vt GGUF-T-STRING = if
      g-str@ rec KV-DATA-BYTES + ! rec KV-DATA-ADDR + !
    else
      vt GGUF-T-ARRAY = if
        rec gguf-parse-kv-array
      else
        vt gguf-scalar-bytes { sz }
        sz 0= if s" gguf: unsupported metadata scalar type" exception throw then
        sz g-take rec KV-DATA-ADDR + !
        sz        rec KV-DATA-BYTES + !
      then
    then
    PROGRESS-LOAD-METADATA i 1+ g-nkv @ progress
  loop
  utime drop t0 - g-meta-us ! ;

: gguf-find-kv-internal ( c-addr u -- idx | -1 )
  { ka ku }
  g-nkv @ 0 ?do
    i kv-rec dup KV-KEY-ADDR + @ swap KV-KEY-LEN + @
    ka ku str= if i unloop exit then
  loop
  -1 ;

: gguf-resolve-alignment ( -- )
  s" general.alignment" gguf-find-kv-internal { idx }
  idx 0< if
    GGUF-DEFAULT-ALIGN g-align ! exit
  then
  idx kv-rec { rec }
  rec KV-VTYPE + @ GGUF-T-UINT32 <> if
    s" gguf: general.alignment must be uint32" exception throw
  then
  rec KV-DATA-ADDR + @ l@ { al }
  al power-of-2? 0= if
    s" gguf: general.alignment must be a power of 2" exception throw
  then
  al g-align ! ;

: gguf-dup-tensor? ( addr u count -- flag )
  { na nu cnt }
  cnt 0 ?do
    i t-rec dup T-NAME-ADDR + @ swap T-NAME-LEN + @
    na nu str= if true unloop exit then
  loop
  false ;

: gguf-parse-tensor-dir ( -- )
  utime drop { t0 }
  g-ntensors @ 0= if
    g-pos @ g-data-off !
    0 g-tdir-us !
    exit
  then
  g-ntensors @ T-REC-SIZE * allocate throw g-t-tab !
  g-ntensors @ 0 do
    i t-rec { trec }
    g-str@ { na nu }
    nu 0= nu GGUF-MAX-TENSOR-NAME >= or if
      s" gguf: invalid tensor name length" exception throw
    then
    na nu i gguf-dup-tensor? if s" gguf: duplicate tensor name" exception throw then
    na trec T-NAME-ADDR + !
    nu trec T-NAME-LEN  + !
    g-u32@ { nd }
    nd 1 < nd GGUF-MAX-DIMS > or if
      s" gguf: invalid tensor n_dims (must be 1..4)" exception throw
    then
    nd trec T-NDIMS + !
    1 trec T-NE0 + !  1 trec T-NE1 + !  1 trec T-NE2 + !  1 trec T-NE3 + !
    1 { nelems }
    nd 0 do
      g-i64@ { dimv }
      dimv 0 <= if s" gguf: tensor dimension must be positive" exception throw then
      dimv trec T-NE0 + i cells + !
      nelems dimv safe-mul-i64 to nelems
    loop
    nelems trec T-NELEMS + !
    g-i32@ { tt }
    tt ggml-type-blck { bs }
    tt ggml-type-bsize { ts }
    bs 0= ts 0= or if s" gguf: unsupported or removed ggml tensor type" exception throw then
    trec T-NE0 + @ bs mod 0<> if
      s" gguf: tensor ne[0] not divisible by quantized block size" exception throw
    then
    tt trec T-TYPE + !
    nelems bs / ts safe-mul-u64 trec T-NBYTES + !
    \ Executable by matvec-q4-q8 iff 2D Q4_0 (ne[0] already validated % 32 == 0)
    tt GGML-TYPE-Q4-0 = nd 2 = and trec T-EXEC + !
    g-u64@ trec T-ROFF + !
    PROGRESS-LOAD-TENSORS i 1+ g-ntensors @ 2* progress
  loop
  \ Align data section start when n_tensors > 0
  g-pos @ g-align @ align-up-checked { doff }
  doff g-size @ u> if s" gguf: aligned data_offset exceeds file size" exception throw then
  doff g-data-off !
  \ Validate every tensor's relative offset, alignment, and byte extent against file size
  g-size @ doff - { data-avail }
  g-ntensors @ 0 do
    i t-rec { te }
    te T-ROFF + @ { roff }
    te T-NBYTES + @ { nb }
    roff g-align @ 1- and 0<> if s" gguf: tensor offset not aligned" exception throw then
    roff data-avail u> if s" gguf: tensor offset beyond EOF" exception throw then
    nb data-avail roff - u> if s" gguf: tensor bytes extend beyond EOF" exception throw then
    PROGRESS-LOAD-TENSORS g-ntensors @ i + 1+ g-ntensors @ 2* progress
  loop
  utime drop t0 - g-tdir-us ! ;

\ Top-level parse entry over a mapped read-only region ( base size -- )
\ Cleans up allocated tables on any parse error before re-throwing.
: gguf-parse-mapped ( base size -- )
  g-size !  g-base !  0 g-pos !
  ['] gguf-parse-header catch ?dup if gguf-free-tables throw then
  ['] gguf-parse-kv-section catch ?dup if gguf-free-tables throw then
  ['] gguf-resolve-alignment catch ?dup if gguf-free-tables throw then
  ['] gguf-parse-tensor-dir catch ?dup if gguf-free-tables throw then ;
