s" backend-register" find-name 0= [IF]
\ FORTHBrain Experiment 009A — Minimal modular backend catalog and registry.
\
\ This file is intentionally lightweight and platform-independent where possible.
\ It does NOT require model-forward.fs, autotune.fs, libcc, or any native library.
\ It discovers non-executable package metadata, checks compatibility, optionally
\ loads a package's executable Forth source, and records candidate contracts in a
\ small registry. It never applies a candidate to an active operation.
\
\ Public interface:
\   backend-catalog-load          ( -- )
\   backend-catalog-count         ( -- n )
\   backend-catalog-dir           ( i -- c-addr u )
\   backend-package-id             ( i -- c-addr u )
\   backend-package-arch           ( i -- c-addr u )
\   backend-package-os             ( i -- c-addr u )
\   backend-package-compatible?    ( i -- flag )
\   backend-load                   ( c-addr u -- flag )   explicit by id
\   backend-load-first-compatible  ( -- flag )
\   backend-ensure-default         ( -- )                 one compatible built-in
\   bk-last-missing-lib$           ( -- c-addr u )        diagnostic for missing native dylib
\   backend-count                  ( -- n )
\   backend-candidate-id           ( i -- c-addr u )
\   backend-candidate-op           ( i -- c-addr u )
\   backend-candidate-xt           ( i -- xt )
\   backend-candidate-rank         ( i -- n )
\   backend-candidate-version      ( i -- n )
\   backend-candidate-compatible?  ( i -- flag )
\   backend-register               ( xt id-a id-u op-a op-u arch-a arch-u rank -- )
\
\ Package metadata is `key=value`, one field per line. It is never executed.
\ Executable package source is loaded only after metadata compatibility passes.

\ ---------------------------------------------------------------------------
\ Tiny file/string helpers
\ ---------------------------------------------------------------------------
1024 constant BK-BUF-MAX
Create bk-file-buf 8192 allot
Variable bk-file-len
Create bk-meta-buf 4096 allot
Variable bk-meta-len
Create bk-path-buf 512 allot
Variable bk-path-len
Create bk-tmp-buf 512 allot
Variable bk-tmp-len

: bk-slurp ( c-addr u -- addr len )
  r/o open-file throw { fd }
  bk-file-buf 8192 fd read-file throw { n }
  fd close-file throw
  bk-file-buf n + 0 swap c!
  bk-file-buf n ;
Variable bk-trim-ch
: bk-trim ( c-addr u -- c-addr u )
  begin dup 0> while
    2dup + 1- c@ bk-trim-ch !
    bk-trim-ch @ bl = bk-trim-ch @ 9 = or
    bk-trim-ch @ 10 = or bk-trim-ch @ 13 = or if 1- else exit then
  repeat ;
: bk-path-reset ( -- ) 0 bk-path-len ! ;
: bk-path+ ( c-addr u -- )
  dup bk-path-len @ + BK-BUF-MAX > if s" backends: path overflow" exception throw then
  dup >r bk-path-buf bk-path-len @ + swap move r> bk-path-len +! ;
: bk-path+char ( ch -- )
  bk-path-len @ BK-BUF-MAX >= if s" backends: path overflow" exception throw then
  bk-path-buf bk-path-len @ + c! 1 bk-path-len +! ;
: bk-path$ ( -- c-addr u ) bk-path-buf bk-path-len @ ;
: bk-path ( dir-a dir-u file-a file-u -- addr len )
  bk-path-reset
  2swap bk-path+ [char] / bk-path+char bk-path+ bk-path$ ;

\ ---------------------------------------------------------------------------
\ Target identity (runtime adapter; no hardware claim beyond measured values)
\ ---------------------------------------------------------------------------
Create bk-os-buf 64 allot
Create bk-arch-buf 64 allot
Variable bk-os-len 0 bk-os-len !
Variable bk-arch-len 0 bk-arch-len !
Variable bk-target-ready 0 bk-target-ready !
: bk-copy-line ( src n dst dstmax -- len ) { src n dst dstmax }
  n dstmax > if dstmax to n then src dst n move n ;
Variable bk-tsrc-a
Variable bk-tsrc-n
Variable bk-ti
Variable bk-tstart
: bk-advance-newline ( -- )
  begin bk-ti @ bk-tsrc-n @ < while
    bk-tsrc-a @ bk-ti @ + c@ 10 = if exit then
    bk-ti @ 1+ bk-ti !
  repeat ;
: bk-target-build ( -- )
  bk-target-ready @ if exit then
  s" mkdir -p build/backends" system
  s" { uname -s; uname -m; } > build/backends/target.raw" system
  s" build/backends/target.raw" bk-slurp bk-tsrc-n ! bk-tsrc-a !
  0 bk-ti !  0 bk-tstart !
  bk-advance-newline
  bk-tsrc-a @ bk-tstart @ +  bk-ti @ bk-tstart @ -  bk-os-buf 64 bk-copy-line bk-os-len !
  bk-ti @ 1+ bk-ti !  bk-ti @ bk-tstart !
  bk-advance-newline
  bk-tsrc-a @ bk-tstart @ +  bk-ti @ bk-tstart @ -  bk-arch-buf 64 bk-copy-line bk-arch-len !
  1 bk-target-ready ! ;
: bk-target-os$ ( -- c-addr u ) bk-target-build bk-os-buf bk-os-len @ bk-trim ;
: bk-target-arch$ ( -- c-addr u ) bk-target-build bk-arch-buf bk-arch-len @ bk-trim ;
: bk-target-runtime$ ( -- c-addr u ) s" gforth" ;
: bk-target-cells ( -- n ) 1 cells 8 * ;

\ ---------------------------------------------------------------------------
\ Non-executable catalog (a data index, not executable source)
\ ---------------------------------------------------------------------------
32 constant BK-MAX-PKG
Create bk-dir-a BK-MAX-PKG cells allot
Create bk-dir-n BK-MAX-PKG cells allot
Create bk-cat-store 8192 allot
Variable bk-cat-store-len 0 bk-cat-store-len !
Variable bk-cat-count 0 bk-cat-count !
Variable bk-cat-src
Variable bk-cat-src-len
Variable bk-cat-i
Variable bk-line-start
Variable bk-ch
: bk-catalog-add ( a n -- )
  { a n }
  a n bk-trim to n to a
  bk-cat-count @ BK-MAX-PKG <
  n 0> and
  a c@ [char] # <> and if
    bk-cat-store-len @ n + 8192 > if s" backends: catalog store full" exception throw then
    a bk-cat-store bk-cat-store-len @ + n move
    bk-cat-store bk-cat-store-len @ + bk-dir-a bk-cat-count @ cells + !
    n bk-dir-n bk-cat-count @ cells + !
    bk-cat-store-len @ n + bk-cat-store-len !
    bk-cat-count @ 1+ bk-cat-count !
  then ;
: bk-catalog-load ( -- )
  0 bk-cat-count !
  s" backends/catalog.txt" bk-slurp bk-cat-src-len ! bk-cat-src !
  0 bk-cat-store-len !
  0 bk-line-start !
  0 bk-cat-i !
  bk-cat-src-len @ 0 do
    bk-cat-src @ i + c@ bk-ch !
    bk-ch @ 10 = if
      bk-cat-src @ bk-line-start @ +  i bk-line-start @ - bk-catalog-add
      i 1+ bk-line-start !
    then
  loop
  bk-cat-src @ bk-line-start @ + bk-cat-src-len @ bk-line-start @ - bk-catalog-add ;
: bk-catalog-count ( -- n ) bk-cat-count @ ;
: bk-catalog-dir ( i -- c-addr u )
  dup 0< over bk-cat-count @ >= or if drop s" " exit then
  dup bk-dir-a swap cells + @ swap bk-dir-n swap cells + @ ;

\ ---------------------------------------------------------------------------
\ Metadata access (non-executable)
\ ---------------------------------------------------------------------------
Variable bk-meta-key-len
Variable bk-meta-val-a
Variable bk-meta-val-n
Variable bk-meta-found
: bk-value-len ( a -- n ) 0 begin 2dup + c@ 10 <> while 1+ repeat nip ;
: bk-meta-value ( key-a key-u -- va vu )
  { ka ku }
  ku bk-meta-key-len !
  bk-meta-buf bk-meta-len @ ka ku search
  0= if s" backends: metadata key missing" exception throw then
  bk-meta-val-n ! bk-meta-val-a !
  bk-meta-val-a @ bk-meta-key-len @ + 1+ bk-meta-val-a !
  bk-meta-val-a @ bk-value-len
  bk-meta-val-a @ swap ;
\ Non-throwing optional metadata lookup against the currently loaded bk-meta-buf.
\   Data stack:  ( key-a key-u -- va vu true | false )
\   FP stack:    ( -- )
: bk-meta-value? ( key-a key-u -- va vu true | false )
  { ka ku | ma mr va maxn vlen }
  bk-meta-buf bk-meta-len @ ka ku search 0= if 2drop false exit then
  to mr to ma
  ma bk-meta-buf > if
    ma 1- c@ 10 <> if false exit then
  then
  mr ku 1+ < if false exit then
  ma ku + c@ [char] = <> if false exit then
  ma ku + 1+ to va
  mr ku - 1- to maxn
  0 to vlen
  begin vlen maxn < while
    va vlen + c@ 10 = va vlen + c@ 13 = or if va vlen true exit then
    vlen 1+ to vlen
  repeat
  va vlen true ;
Create bk-missing-buf 256 allot
Variable bk-missing-len 0 bk-missing-len !
Create bk-libpath-buf 1024 allot
\ Return the filename of the last missing native library observed by bk-check-native-libs.
\   Data stack:  ( -- c-addr u )
\   FP stack:    ( -- )
: bk-last-missing-lib$ ( -- c-addr u ) bk-missing-buf bk-missing-len @ ;
: bk-record-missing ( a u -- )
  256 min dup bk-missing-len !
  bk-missing-buf swap move ;
\ Check whether <FORTHBRAIN_LIBDIR>/<name> (default: build/<name>) exists on disk.
\   Data stack:  ( name-a name-u -- flag )
\   FP stack:    ( -- )
: bk-libdir-file-ok? ( name-a name-u -- flag )
  { na nu | la lu }
  s" FORTHBRAIN_LIBDIR" getenv to lu to la
  lu 0= if s" build" to lu to la then
  lu nu + 2 + 1024 > if na nu bk-record-missing false exit then
  la bk-libpath-buf lu move
  [char] / bk-libpath-buf lu + c!
  na bk-libpath-buf lu 1+ + nu move
  bk-libpath-buf lu 1+ nu + file-status nip 0= dup 0= if
    na nu bk-record-missing
  then ;
\ Verify all comma-separated native library filenames exist under FORTHBRAIN_LIBDIR.
\   Data stack:  ( a n -- flag )
\   FP stack:    ( -- )
: bk-check-native-libs ( a n -- flag )
  { a n | start seg-a seg-n }
  0 bk-missing-len !
  0 to start
  n 0 ?do
    a i + c@ [char] , = if
      a start +  i start -  bk-trim to seg-n to seg-a
      seg-n 0> if
        seg-a seg-n bk-libdir-file-ok? 0= if false unloop exit then
      then
      i 1+ to start
    then
  loop
  a start +  n start -  bk-trim to seg-n to seg-a
  seg-n 0> if
    seg-a seg-n bk-libdir-file-ok? 0= if false exit then
  then
  true ;
: bk-meta-load ( dir-a dir-u -- )
  s" backend.meta" bk-path bk-slurp { a n }
  n 4096 > if s" backends: metadata too large" exception throw then
  a bk-meta-buf n move
  n bk-meta-len ! ;
: bk-package-load-meta ( i -- ) bk-catalog-dir bk-meta-load ;
: bk-package-id        ( i -- c-addr u ) { i } i bk-package-load-meta s" package_id" bk-meta-value ;
: bk-package-arch      ( i -- c-addr u ) { i } i bk-package-load-meta s" arch" bk-meta-value ;
: bk-package-os        ( i -- c-addr u ) { i } i bk-package-load-meta s" os" bk-meta-value ;
: bk-package-runtime   ( i -- c-addr u ) { i } i bk-package-load-meta s" runtime" bk-meta-value ;
: bk-package-cells     ( i -- c-addr u ) { i } i bk-package-load-meta s" cell_bits" bk-meta-value ;
: bk-package-source    ( i -- c-addr u ) { i } i bk-package-load-meta s" source" bk-meta-value ;
: bk-package-license   ( i -- c-addr u ) { i } i bk-package-load-meta s" license" bk-meta-value ;
: bk-compatible-value? ( required actual -- flag )
  { ra ru aa au }
  ra ru s" any" str= if true else ra ru aa au compare 0= then ;
: bk-package-compatible? ( i -- flag )
  { idx }
  idx bk-catalog-dir bk-meta-load
  idx bk-package-arch    bk-target-arch$    bk-compatible-value?
  idx bk-package-os      bk-target-os$      bk-compatible-value? and
  idx bk-package-runtime bk-target-runtime$ bk-compatible-value? and
  idx bk-package-cells   s" 64"              bk-compatible-value? and
  idx bk-package-cells   bk-target-cells 0 <# #s #> bk-compatible-value? and ;

\ ---------------------------------------------------------------------------
\ Candidate registry
\ ---------------------------------------------------------------------------
128 constant BK-MAX-CAND
Create bk-c-id-a BK-MAX-CAND cells allot
Create bk-c-id-n BK-MAX-CAND cells allot
Create bk-c-op-a BK-MAX-CAND cells allot
Create bk-c-op-n BK-MAX-CAND cells allot
Create bk-c-xt   BK-MAX-CAND cells allot
Create bk-c-ver  BK-MAX-CAND cells allot
Create bk-c-arch-a BK-MAX-CAND cells allot
Create bk-c-arch-n BK-MAX-CAND cells allot
Create bk-c-rank BK-MAX-CAND cells allot
Create bk-c-fmt-a BK-MAX-CAND cells allot
Create bk-c-fmt-n BK-MAX-CAND cells allot
Create bk-c-align BK-MAX-CAND cells allot
Create bk-c-scratch BK-MAX-CAND cells allot
Create bk-c-val-a BK-MAX-CAND cells allot
Create bk-c-val-n BK-MAX-CAND cells allot
Create bk-c-pkg-a BK-MAX-CAND cells allot
Create bk-c-pkg-n BK-MAX-CAND cells allot
Variable bk-count 0 bk-count !
Variable bk-last -1 bk-last !
Variable bk-cur-pkg-a
Variable bk-cur-pkg-n
Create bk-pkg-store 4096 allot
Variable bk-pkg-store-len 0 bk-pkg-store-len !
: bk-c! ( addr idx -- ) cells + ! ;
: bk-c@ ( addr idx -- n ) cells + @ ;
: bk-cand-id$ ( i -- c-addr u ) { i } bk-c-id-a i bk-c@ bk-c-id-n i bk-c@ ;
: bk-cand-op$ ( i -- c-addr u ) { i } bk-c-op-a i bk-c@ bk-c-op-n i bk-c@ ;
: backend-candidate-id ( i -- c-addr u ) bk-cand-id$ ;
: backend-candidate-op ( i -- c-addr u ) bk-cand-op$ ;
: backend-candidate-xt ( i -- xt ) { i } bk-c-xt i bk-c@ ;
: backend-candidate-rank ( i -- n ) { i } bk-c-rank i bk-c@ ;
: backend-candidate-version ( i -- n ) { i } bk-c-ver i bk-c@ ;
: backend-candidate-compatible? ( i -- flag )
  { i } bk-c-arch-a i bk-c@ bk-c-arch-n i bk-c@ bk-target-arch$ bk-compatible-value? ;
: backend-candidate-arch ( i -- c-addr u ) { i } bk-c-arch-a i bk-c@ bk-c-arch-n i bk-c@ ;
: backend-candidate-formats ( i -- c-addr u ) { i } bk-c-fmt-a i bk-c@ bk-c-fmt-n i bk-c@ ;
: backend-candidate-alignment ( i -- n ) { i } bk-c-align i bk-c@ ;
: backend-candidate-scratch ( i -- n ) { i } bk-c-scratch i bk-c@ ;
: backend-candidate-validation ( i -- c-addr u ) { i } bk-c-val-a i bk-c@ bk-c-val-n i bk-c@ ;
: backend-candidate-package ( i -- c-addr u ) { i } bk-c-pkg-a i bk-c@ bk-c-pkg-n i bk-c@ ;
: backend-count ( -- n ) bk-count @ ;
: backend-reset ( -- ) 0 bk-count ! ;
: backend-register ( xt id-a id-u op-a op-u arch-a arch-u rank -- )
  { xt ida idu opa opu archa archu rank }
  bk-count @ BK-MAX-CAND >= if s" backends: candidate registry full" exception throw then
  bk-count @ { idx }
  ida   bk-c-id-a idx bk-c!
  idu   bk-c-id-n idx bk-c!
  opa   bk-c-op-a idx bk-c!
  opu   bk-c-op-n idx bk-c!
  xt    bk-c-xt   idx bk-c!
  1     bk-c-ver  idx bk-c!
  archa bk-c-arch-a idx bk-c!
  archu bk-c-arch-n idx bk-c!
  rank  bk-c-rank idx bk-c!
  s" operation-native-format" drop  bk-c-fmt-a idx bk-c!
  23 bk-c-fmt-n idx bk-c!
  1 bk-c-align idx bk-c!
  0 bk-c-scratch idx bk-c!
  s" portable-reference" drop  bk-c-val-a idx bk-c!
  18 bk-c-val-n idx bk-c!
  bk-pkg-store-len @ bk-cur-pkg-n @ + 4096 > if s" backends: package store full" exception throw then
  bk-cur-pkg-a @ bk-pkg-store bk-pkg-store-len @ + bk-cur-pkg-n @ move
  bk-pkg-store bk-pkg-store-len @ + bk-c-pkg-a idx bk-c!
  bk-cur-pkg-n @ bk-c-pkg-n idx bk-c!
  bk-pkg-store-len @ bk-cur-pkg-n @ + bk-pkg-store-len !
  idx bk-last !
  1 bk-count +!
  idx ;

\ Minimal optional descriptor setters for contributors (defaults are valid).
: backend-set-version ( n -- ) bk-last @ dup 0< if drop s" backends: no candidate" exception throw then bk-c-ver swap bk-c! ;
: backend-set-alignment ( n -- ) bk-last @ dup 0< if drop s" backends: no candidate" exception throw then bk-c-align swap bk-c! ;
: backend-set-scratch ( n -- ) bk-last @ dup 0< if drop s" backends: no candidate" exception throw then bk-c-scratch swap bk-c! ;
: backend-set-formats ( c-addr u -- ) bk-last @ dup 0< if drop 2drop s" backends: no candidate" exception throw then { a n idx } a bk-c-fmt-a idx bk-c! n bk-c-fmt-n idx bk-c! ;
: backend-set-validation ( c-addr u -- ) bk-last @ dup 0< if drop 2drop s" backends: no candidate" exception throw then { a n idx } a bk-c-val-a idx bk-c! n bk-c-val-n idx bk-c! ;

\ ---------------------------------------------------------------------------
\ Explicit package loading
\ ---------------------------------------------------------------------------
Variable bk-load-idx -1 bk-load-idx !
Variable bk-pa
Variable bk-pu
Variable bk-find-i
: bk-find-package ( id-a id-u -- idx | -1 )
  { ida idu }
  -1 bk-load-idx !
  0 bk-find-i !
  begin bk-find-i @ bk-catalog-count < while
    bk-find-i @ bk-package-id bk-pu ! bk-pa !
    bk-pu @ idu = if
      ida idu bk-pa @ bk-pu @ compare 0= if
        bk-find-i @ bk-load-idx !
        bk-catalog-count bk-find-i !
      then
    then
    bk-find-i @ 1+ bk-find-i !
  repeat
  bk-load-idx @ ;
Create bk-old-dir 1024 allot
Variable bk-old-dir-len
Create bk-src-buf 1024 allot
Variable bk-src-len
: bk-abs-source ( dir-a dir-u -- addr len )
  { da du }
  bk-src-buf 1024 get-dir bk-src-len ! drop
  bk-path-reset
  bk-src-buf bk-src-len @ bk-path+
  [char] / bk-path+char
  da du bk-path+
  [char] / bk-path+char
  s" backend.fs" bk-path+
  bk-path$ ;
Variable bk-req-start
: bk-include-dep ( a n -- )
  { a n }
  a n bk-trim to n to a
  n 0> if
    bk-path-reset
    bk-src-buf 1024 get-dir bk-src-len ! drop
    bk-src-buf bk-src-len @ bk-path+
    [char] / bk-path+char
    a n bk-path+
    bk-path$ included
  then ;
: bk-load-requires ( a n -- )
  { a n }
  0 bk-req-start !
  n 0 do
    a i + c@ [char] , = if
      a bk-req-start @ +  i bk-req-start @ -  bk-include-dep
      i 1+ bk-req-start !
    then
  loop
  a bk-req-start @ +  n bk-req-start @ -  bk-include-dep ;
: bk-word? ( c-addr u -- flag ) find-name 0<> ;
: bk-load-dir ( dir-a dir-u -- flag )
  { da du }
  da du bk-meta-load
  s" native_libs" bk-meta-value? if
    bk-check-native-libs 0= if false exit then
    s" FORTHBRAIN_LIBDIR" getenv nip 0= if
      s" setenv" find-name ?dup if
        >r s" FORTHBRAIN_LIBDIR" s" build" 1 r> name>interpret execute drop
      then
    then
  then
  s" package_id" bk-meta-value bk-cur-pkg-n ! bk-cur-pkg-a !
  s" marker" bk-meta-value bk-word? if
    \ Dependency already present under its canonical name; avoid re-initializing it.
  else
    s" requires" bk-meta-value bk-load-requires
  then
  da du bk-abs-source included
  true ;
: backend-load ( id-a id-u -- flag )
  bk-catalog-load
  bk-find-package dup 0< if drop false exit then
  bk-load-idx @ bk-package-compatible? if
    bk-catalog-dir bk-load-dir
  else
    drop false
  then ;
: backend-load-first-compatible ( -- flag )
  bk-catalog-load
  bk-catalog-count 0 ?do
    i bk-package-compatible? if
      i bk-catalog-dir bk-load-dir if
        true unloop exit
      then
    then
  loop
  false ;
Variable bk-has-res
Variable bk-ho-opa
Variable bk-ho-opn
Variable bk-ho-i
: backend-has-op? ( c-addr u -- flag )
  bk-ho-opn ! bk-ho-opa !
  false bk-has-res !
  0 bk-ho-i !
  begin bk-ho-i @ bk-count @ < while
    bk-ho-i @ bk-cand-op$ nip bk-ho-opn @ = if
      bk-ho-opa @ bk-ho-opn @ bk-ho-i @ bk-cand-op$ compare 0= if
        true bk-has-res !
        bk-count @ bk-ho-i !
      then
    then
    bk-ho-i @ 1+ bk-ho-i !
  repeat
  bk-has-res @ ;
: backend-ensure-default ( -- )
  s" gemv.q4_0.q8_0" backend-has-op? 0= if
    s" apple-arm64" backend-load 0= if s" portable" backend-load drop then
  then ;
Variable bk-best-xt
Variable bk-best-rank
Variable bk-bo-opa
Variable bk-bo-opn
Variable bk-bo-i
: backend-best-xt ( op-a op-u -- xt | 0 )
  bk-bo-opn ! bk-bo-opa !
  0 bk-best-xt !
  999999 bk-best-rank !
  0 bk-bo-i !
  begin bk-bo-i @ bk-count @ < while
    bk-bo-i @ backend-candidate-compatible? if
      bk-bo-i @ bk-cand-op$ nip bk-bo-opn @ = if
        bk-bo-opa @ bk-bo-opn @ bk-bo-i @ bk-cand-op$ compare 0= if
          bk-bo-i @ backend-candidate-rank bk-best-rank @ < if
            bk-bo-i @ backend-candidate-rank bk-best-rank !
            bk-bo-i @ backend-candidate-xt bk-best-xt !
          then
        then
      then
    then
    bk-bo-i @ 1+ bk-bo-i !
  repeat
  bk-best-xt @ ;
: backend-activate-op ( op-a op-u defer-a defer-u -- flag )
  { opa opu da du }
  opa opu backend-best-xt { xt }
  xt 0= if false exit then
  da du find-name { nt }
  nt 0= if false exit then
  xt nt name>interpret defer!
  true ;

\ Public aliases (stable names for contributors and tests)
: backend-catalog-load ( -- ) bk-catalog-load ;
: backend-catalog-count ( -- n ) bk-catalog-count ;
: backend-catalog-dir ( i -- c-addr u ) bk-catalog-dir ;
: backend-package-id ( i -- c-addr u ) bk-package-id ;
: backend-package-arch ( i -- c-addr u ) bk-package-arch ;
: backend-package-os ( i -- c-addr u ) bk-package-os ;
: backend-package-runtime ( i -- c-addr u ) bk-package-runtime ;
: backend-package-cells ( i -- c-addr u ) bk-package-cells ;
: backend-package-source ( i -- c-addr u ) bk-package-source ;
: backend-package-license ( i -- c-addr u ) bk-package-license ;
: backend-package-compatible? ( i -- flag ) bk-package-compatible? ;
: backend-find-package ( c-addr u -- idx ) bk-find-package ;
: backend-catalog-show ( -- )
  bk-catalog-load
  ." packages=" bk-catalog-count . cr
  bk-catalog-count 0 do
    ." [" i . ." ] " i bk-package-id type
    ."  arch=" i bk-package-arch type
    ."  os=" i bk-package-os type
    ."  compatible=" i bk-package-compatible? 0= if 0 else 1 then . cr
  loop ;
: bk-xt-name ( xt -- ) >name ?dup if name>string type else ." <unnamed>" then ;
: backend-show ( -- )
  ." candidates=" bk-count @ . cr
  bk-count @ 0 do
    ." " i bk-cand-id$ type ."  op=" i bk-cand-op$ type
    ."  xt=" i backend-candidate-xt bk-xt-name
    ."  rank=" i backend-candidate-rank . ."  v=" i backend-candidate-version . cr
  loop ;

[THEN]
