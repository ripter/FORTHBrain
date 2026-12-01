\ FORTHBrain Experiment 009 — Hardware/Model-Specific Autotuning (Forth-authored)
\
\ This module discovers, validates, benchmarks, selects, applies, and persists a
\ bounded configuration of EXISTING numerical implementations. It does not add
\ numerical kernels. All selection and profile policy is implemented here in
\ Forth; Python use is limited to independent verification and orchestration.
\
\ Public interface (after `require autotune.fs` and a model-alloc'd Brain):
\   at-init                     ( -- )      capture identity + prepare real workloads
\   at-tune                     ( -- )      bounded staged tuning; stores selection
\   at-selected-info            ( -- )      print selected configuration
\   at-apply-selected           ( -- )      apply selection through existing DEFERs
\   at-config-save              ( -- )      snapshot current bindings in memory
\   at-config-restore           ( -- )      restore last in-memory snapshot
\   at-profile-save             ( c-addr u -- )
\   at-profile-load             ( c-addr u -- )  validate; does not apply
\   at-profile-apply            ( -- )      apply validated loaded profile
\   at-profile-show             ( -- )
\   at-default-profile-path     ( -- c-addr u )
\   at-out-dir                  ( -- c-addr u )
\   at-raw-results-path         ( -- c-addr u )
\   at-tuning-us                ( -- u )
\   at-profile-load-us          ( -- u )
\   at-set-reps                 ( n -- )
\
\ Correctness policy: every candidate is validated against the established portable
\ scalar reference on identical buffers before its timing samples are eligible for
\ selection. Candidates that fail are benchmarked (for evidence) but never selected.

require model-forward.fs
require kv-cache.fs

\ ---------------------------------------------------------------------------
\ Small string / command / file helpers
\ ---------------------------------------------------------------------------
512 constant AT-ID-MAX
Create at-id-buf AT-ID-MAX allot
Variable at-id-len
: at-id-reset ( -- ) 0 at-id-len ! ;
: at-id+char ( ch -- )
  at-id-len @ AT-ID-MAX >= if s" autotune: identity buffer overflow" exception throw then
  at-id-buf at-id-len @ + c! 1 at-id-len +! ;
: at-id+ ( c-addr u -- )
  dup at-id-len @ + AT-ID-MAX > if s" autotune: identity buffer overflow" exception throw then
  dup >r at-id-buf at-id-len @ + swap move r> at-id-len +! ;
: at-id+u ( u -- ) 0 <# #s #> at-id+ ;
Variable at-trim-ch
: at-trim ( c-addr u -- c-addr u )
  begin dup 0> while
    2dup + 1- c@ at-trim-ch !
    at-trim-ch @ 32 = at-trim-ch @ 9 = or
    at-trim-ch @ 10 = or at-trim-ch @ 13 = or if
      1-
    else
      exit
    then
  repeat ;
: at-str>u ( c-addr u -- u )
  { a n }
  0 0 a n >number
  dup 0<> if s" autotune: invalid integer" exception throw then drop
  a - n <> if s" autotune: trailing integer characters" exception throw then
  d>s ;
: at-id$ ( -- c-addr u ) at-id-buf at-id-len @ ;

1024 constant AT-CMD-MAX
Create at-cmd-buf AT-CMD-MAX allot
Variable at-cmd-len
: at-cmd-reset ( -- ) 0 at-cmd-len ! ;
: at-cmd+ ( c-addr u -- )
  dup at-cmd-len @ + AT-CMD-MAX > if s" autotune: command buffer overflow" exception throw then
  dup >r at-cmd-buf at-cmd-len @ + swap move r> at-cmd-len +! ;
: at-cmd$ ( -- c-addr u ) at-cmd-buf at-cmd-len @ ;
: at-run-cmd ( -- ) at-cmd$ system ;

8192 constant AT-FILE-MAX
Create at-file-buf AT-FILE-MAX allot
: at-slurp ( c-addr u -- addr len )
  r/o open-file throw { fd }
  at-file-buf AT-FILE-MAX fd read-file throw { n }
  fd close-file throw
  n AT-FILE-MAX >= if s" autotune: file too large" exception throw then
  at-file-buf n + 0 swap c!
  at-file-buf n ;

\ ---------------------------------------------------------------------------
\ Output policy (same env opt-in as bench/output_paths.py)
\ ---------------------------------------------------------------------------
: at-archive-opt? ( -- flag )
  s" FORTHBRAIN_UPDATE_ARCHIVES" getenv dup 0= if 2drop false exit then
  s" 1" str= ;
: at-out-dir ( -- c-addr u )
  at-archive-opt? if s" experiments/009-autotuning" else s" build/autotune" then ;
: at-mkdir-out ( -- )
  at-cmd-reset s" mkdir -p " at-cmd+ at-out-dir at-cmd+ at-run-cmd ;
: at-path ( c-addr u -- c-addr u )
  at-cmd-reset at-out-dir at-cmd+ s" /" at-cmd+ at-cmd+ at-cmd$ ;
: at-default-profile-path ( -- c-addr u ) s" selected-profile.json" at-path ;
: at-raw-results-path     ( -- c-addr u ) s" raw-results.csv" at-path ;

\ ---------------------------------------------------------------------------
\ Hardware identity (measured through OS facilities; no untested hardware claim)
\ ---------------------------------------------------------------------------
512 constant AT-HW-MAX
Create at-hw-buf AT-HW-MAX allot
Variable at-hw-len
: at-hw+char ( ch -- )
  at-hw-len @ AT-HW-MAX >= if s" autotune: hardware id overflow" exception throw then
  at-hw-buf at-hw-len @ + c! 1 at-hw-len +! ;
: at-hw-build ( -- )
  s" mkdir -p build/autotune" system
  s" { uname -sm; sysctl -n machdep.cpu.brand_string; sysctl -n hw.ncpu; gforth --version 2>&1; } > build/autotune/hw.raw" system
  s" build/autotune/hw.raw" at-slurp { a n }
  0 at-hw-len !
  n 0 do
    a i + c@ { ch }
    ch 32 = ch 9 = or ch 10 = or ch 13 = or if
      at-hw-len @ 0> if
        at-hw-buf at-hw-len @ 1- + c@ [char] _ <> if [char] _ at-hw+char then
      then
    else
      ch at-hw+char
    then
  loop
  0 { trim-done }
  begin at-hw-len @ 0> trim-done 0= and while
    at-hw-buf at-hw-len @ 1- + c@ [char] _ = if
      -1 at-hw-len +!
    else
      1 to trim-done
    then
  repeat ;
: at-hw-id ( -- c-addr u ) at-hw-buf at-hw-len @ ;
Variable at-hw-cores 1 at-hw-cores !
: at-hw-cores-read ( -- )
  s" sysctl -n hw.ncpu > build/autotune/cores.raw" system
  s" build/autotune/cores.raw" at-slurp
  dup 0> if
    at-trim at-str>u at-hw-cores !
  else
    2drop
  then ;

\ ---------------------------------------------------------------------------
\ Brain identity + checksum
\ ---------------------------------------------------------------------------
: at-brain-id-build ( -- )
  at-id-reset
  s" llama|L" at-id+ tb-n-layer @ at-id+u
  s" |d" at-id+ tb-d-model @ at-id+u
  s" |ff" at-id+ tb-d-ff @ at-id+u
  s" |nh" at-id+ tb-n-head @ at-id+u
  s" |nkv" at-id+ tb-n-head-kv @ at-id+u
  s" |hd" at-id+ tb-head-dim @ at-id+u
  s" |vocab" at-id+ model-vocab-size at-id+u
  s" |ctx" at-id+ model-ctx-len at-id+u
  s" |nt" at-id+ brain-n-tensors at-id+u
  s" |bytes" at-id+ brain-file-size at-id+u
  s" |mapgen" at-id+ brain-gen-id @ at-id+u ;
: at-brain-id ( -- c-addr u ) at-id$ ;

64 constant AT-SHA-LEN
Create at-brain-sha-buf AT-SHA-LEN allot
Variable at-brain-sha-len 0 at-brain-sha-len !
: at-brain-sha-build ( -- )
  s" mkdir -p build/autotune" system
  at-cmd-reset
  s" shasum -a 256 " at-cmd+
  brain-path at-cmd+
  s"  > build/autotune/brain.sha256" at-cmd+
  at-run-cmd
  s" build/autotune/brain.sha256" at-slurp
  dup AT-SHA-LEN < if 2drop 0 at-brain-sha-len ! exit then
  drop at-brain-sha-buf AT-SHA-LEN move
  AT-SHA-LEN at-brain-sha-len ! ;
: at-brain-sha ( -- c-addr u )
  at-brain-sha-len @ 0= if s" unknown" exit then
  at-brain-sha-buf at-brain-sha-len @ ;

\ ---------------------------------------------------------------------------
\ Candidate registry
\ ---------------------------------------------------------------------------
32 constant AT-MAX-CAND
31 constant AT-MAX-SAMPLES
Create at-cand-xt    AT-MAX-CAND cells allot
Create at-cand-name  AT-MAX-CAND cells allot
Create at-cand-nlen  AT-MAX-CAND cells allot
Create at-cand-kind  AT-MAX-CAND cells allot   \ 0=q4 1=q8_0 2=q4_1 3=attn 4=workers
Create at-cand-pref  AT-MAX-CAND cells allot
Create at-cand-nw    AT-MAX-CAND cells allot
Create at-cand-spin  AT-MAX-CAND cells allot
Create at-cand-valid AT-MAX-CAND cells allot
Create at-cand-med   AT-MAX-CAND floats allot
Create at-cand-err   AT-MAX-CAND floats allot
Create at-cand-samples AT-MAX-CAND AT-MAX-SAMPLES * floats allot
Create at-cand-ns    AT-MAX-CAND cells allot
Variable at-ncand 0 at-ncand !

: at-cand-add ( xt c-addr u kind pref -- idx )
  { xt ca n kind pref }
  at-ncand @ AT-MAX-CAND >= if s" autotune: candidate table full" exception throw then
  at-ncand @ { idx }
  xt            at-cand-xt   idx cells + !
  ca            at-cand-name idx cells + !
  n             at-cand-nlen idx cells + !
  kind          at-cand-kind idx cells + !
  pref          at-cand-pref idx cells + !
  0             at-cand-nw   idx cells + !
  0             at-cand-spin idx cells + !
  0             at-cand-valid idx cells + !
  0             at-cand-ns   idx cells + !
  0e            at-cand-med  idx floats + f!
  0e            at-cand-err  idx floats + f!
  idx 1+ at-ncand !
  idx ;
: at-cand-name$ ( idx -- c-addr u )
  { idx } at-cand-name idx cells + @ at-cand-nlen idx cells + @ ;
: at-cand-kind@ ( idx -- kind ) at-cand-kind swap cells + @ ;
: at-cand-xt@   ( idx -- xt )   at-cand-xt   swap cells + @ ;
: at-cand-med@  ( idx -- ) ( F: -- med ) { idx } at-cand-med idx floats + f@ ;
: at-cand-err@  ( idx -- ) ( F: -- err ) { idx } at-cand-err idx floats + f@ ;
: at-cand-slot ( idx sample -- addr ) { i s } at-cand-samples i AT-MAX-SAMPLES * s + floats + ;
: at-cand-find ( c-addr u -- idx | -1 )
  2dup s" gemv-q4-q8-scalar" str= if 2drop 0 exit then
  2dup s" gemv-q4-q8-forth-rowloop" str= if 2drop 1 exit then
  2dup s" gemv-q4-q8-forth-fused2" str= if 2drop 2 exit then
  2dup s" gemv-q4-q8-forth-fused4" str= if 2drop 3 exit then
  2dup s" gemv-q8_0-q8_0-scalar" str= if 2drop 4 exit then
  2dup s" gemv-q8_0-q8_0-forth-rowloop" str= if 2drop 5 exit then
  2dup s" gemv-q8_0-q8_0-forth-fused2" str= if 2drop 6 exit then
  2dup s" gemv-q8_0-q8_0-forth-fused4" str= if 2drop 7 exit then
  2dup s" gemv-q4_1-q8_1-scalar" str= if 2drop 8 exit then
  2dup s" gemv-q4_1-q8_1-forth-rowloop" str= if 2drop 9 exit then
  2dup s" gemv-q4_1-q8_1-forth-fused2" str= if 2drop 10 exit then
  2dup s" gemv-q4_1-q8_1-forth-fused4" str= if 2drop 11 exit then
  2dup s" causal-gqa-attn-cached-f32" str= if 2drop 12 exit then
  2dup s" causal-gqa-attn-cached-dotnative" str= if 2drop 13 exit then
  2dup s" causal-gqa-attn-cached-neon-stages" str= if 2drop 14 exit then
  2dup s" causal-gqa-attn-cached-neon-gqa3" str= if 2drop 15 exit then
  2dup s" workers-1" str= if 2drop 16 exit then
  2dup s" workers-2" str= if 2drop 17 exit then
  2dup s" workers-4" str= if 2drop 18 exit then
  2dup s" workers-8" str= if 2drop 19 exit then
  2dup s" workers-12" str= if 2drop 20 exit then
  2drop -1 ;

: at-cand-worker? ( idx -- flag ) at-cand-kind@ 4 = ;
: at-cand-add-worker ( nw c-addr u -- idx )
  { nw ca n }
  0 ca n 4 nw at-cand-add { idx }
  nw at-cand-nw idx cells + !
  5000 at-cand-spin idx cells + !
  idx ;

\ Named candidate lookup used by profile validation
: at-cand-xt-by-name ( c-addr u -- xt | 0 )
  at-cand-find dup 0< if drop 0 else at-cand-xt@ then ;

\ Register the bounded default inventory (no Cartesian explosion)
: at-register-defaults ( -- )
  0 at-ncand !
  \ Q4_0 x Q8_0 GEMV candidates
  ['] gemv-q4-q8-scalar        s" gemv-q4-q8-scalar"        0 3 at-cand-add drop
  ['] gemv-q4-q8-forth-rowloop s" gemv-q4-q8-forth-rowloop" 0 2 at-cand-add drop
  ['] gemv-q4-q8-forth-fused2  s" gemv-q4-q8-forth-fused2"  0 1 at-cand-add drop
  ['] gemv-q4-q8-forth-fused4  s" gemv-q4-q8-forth-fused4"  0 0 at-cand-add drop
  \ Q8_0 x Q8_0 GEMV candidates (established default fused2)
  ['] gemv-q8_0-q8_0-scalar        s" gemv-q8_0-q8_0-scalar"        1 3 at-cand-add drop
  ['] gemv-q8_0-q8_0-forth-rowloop s" gemv-q8_0-q8_0-forth-rowloop" 1 2 at-cand-add drop
  ['] gemv-q8_0-q8_0-forth-fused2  s" gemv-q8_0-q8_0-forth-fused2"  1 0 at-cand-add drop
  ['] gemv-q8_0-q8_0-forth-fused4  s" gemv-q8_0-q8_0-forth-fused4"  1 1 at-cand-add drop
  \ Q4_1 x Q8_1 GEMV candidates (established default fused2)
  ['] gemv-q4_1-q8_1-scalar        s" gemv-q4_1-q8_1-scalar"        2 3 at-cand-add drop
  ['] gemv-q4_1-q8_1-forth-rowloop s" gemv-q4_1-q8_1-forth-rowloop" 2 2 at-cand-add drop
  ['] gemv-q4_1-q8_1-forth-fused2  s" gemv-q4_1-q8_1-forth-fused2"  2 0 at-cand-add drop
  ['] gemv-q4_1-q8_1-forth-fused4  s" gemv-q4_1-q8_1-forth-fused4"  2 1 at-cand-add drop
  \ Cached attention candidates (established default neon-stages)
  ['] causal-gqa-attn-cached-f32          s" causal-gqa-attn-cached-f32"          3 3 at-cand-add drop
  ['] causal-gqa-attn-cached-dotnative    s" causal-gqa-attn-cached-dotnative"    3 2 at-cand-add drop
  ['] causal-gqa-attn-cached-neon-stages  s" causal-gqa-attn-cached-neon-stages"  3 0 at-cand-add drop
  ['] causal-gqa-attn-cached-neon-gqa3    s" causal-gqa-attn-cached-neon-gqa3"    3 1 at-cand-add drop
  \ Existing persistent worker-pool counts (synchronization spin fixed at existing 5000 default)
  1  s" workers-1"  at-cand-add-worker drop
  2  s" workers-2"  at-cand-add-worker drop
  4  s" workers-4"  at-cand-add-worker drop
  8  s" workers-8"  at-cand-add-worker drop
  12 s" workers-12" at-cand-add-worker drop ;

\ ---------------------------------------------------------------------------
\ Representative workloads (actual Brain tensors + real captured activations)
\ ---------------------------------------------------------------------------
Variable at-tid-q4a -1 at-tid-q4a !
Variable at-tid-q4b -1 at-tid-q4b !
Variable at-tid-q8  -1 at-tid-q8 !
Variable at-tid-q41 -1 at-tid-q41 !
Variable at-ready 0 at-ready !
0 Value at-q8x
0 Value at-q81x
0 Value at-y-ref
0 Value at-y-out
0 Value at-ref-q4a
0 Value at-ref-q4b
0 Value at-ref-q8
0 Value at-ref-q41
0 Value at-attn-q
0 Value at-attn-k
0 Value at-attn-v
0 Value at-attn-out
0 Value at-attn-sbuf
0 Value at-attn-ref
Variable at-rng 12345 at-rng !
Create at-tune-toks 504 , 3575 , 282 , 4649 , 314 ,
Create at-attn-ctxs 8 , 64 , 256 , 512 , 1023 ,
5 constant AT-ATTN-NCTX
Variable at-attn-qwidth 0 at-attn-qwidth !

: at-rand ( -- u )
  at-rng @ 1664525 * 1013904223 + $ffffffff and dup at-rng ! ;
: at-fill-rand ( addr n -- )
  { a n } n 0 do
    at-rand 16 rshift s>f 65535e f/ 1e f- 2e f*
    a i 4 * + sf!
  loop ;
: at-free-one ( addr -- ) ?dup if free throw then ;

: at-alloc ( -- )
  at-ready @ if exit then
  2048 allocate throw to at-q8x
  2048 allocate throw to at-q81x
  model-vocab-size 4 * allocate throw to at-y-ref
  model-vocab-size 4 * allocate throw to at-y-out
  49152 4 * allocate throw to at-ref-q4a
  49152 4 * allocate throw to at-ref-q4b
  49152 4 * allocate throw to at-ref-q8
  49152 4 * allocate throw to at-ref-q41
  tb-n-head @ tb-head-dim @ * 4 * allocate throw to at-attn-q
  1023 tb-n-head-kv @ * tb-head-dim @ * 4 * allocate throw to at-attn-k
  1023 tb-n-head-kv @ * tb-head-dim @ * 4 * allocate throw to at-attn-v
  tb-n-head @ tb-head-dim @ * 4 * allocate throw to at-attn-out
  3 1023 * 4 * allocate throw to at-attn-sbuf
  AT-ATTN-NCTX tb-n-head @ * tb-head-dim @ * 4 * allocate throw to at-attn-ref
  tb-n-head @ tb-head-dim @ * at-attn-qwidth !
  1 at-ready ! ;

: at-free ( -- )
  at-ready @ 0= if exit then
  at-q8x at-free-one 0 to at-q8x
  at-q81x at-free-one 0 to at-q81x
  at-y-ref at-free-one 0 to at-y-ref
  at-y-out at-free-one 0 to at-y-out
  at-ref-q4a at-free-one 0 to at-ref-q4a
  at-ref-q4b at-free-one 0 to at-ref-q4b
  at-ref-q8 at-free-one 0 to at-ref-q8
  at-ref-q41 at-free-one 0 to at-ref-q41
  at-attn-q at-free-one 0 to at-attn-q
  at-attn-k at-free-one 0 to at-attn-k
  at-attn-v at-free-one 0 to at-attn-v
  at-attn-out at-free-one 0 to at-attn-out
  at-attn-sbuf at-free-one 0 to at-attn-sbuf
  at-attn-ref at-free-one 0 to at-attn-ref
  0 at-ready ! ;

: at-m ( tid -- M ) 1 brain-tensor-ne ;
: at-k ( tid -- K ) 0 brain-tensor-ne ;
: at-q4a-m ( -- M ) at-tid-q4a @ at-m ;
: at-q4a-k ( -- K ) at-tid-q4a @ at-k ;
: at-q4b-m ( -- M ) at-tid-q4b @ at-m ;
: at-q4b-k ( -- K ) at-tid-q4b @ at-k ;
: at-q8-m  ( -- M ) at-tid-q8 @ at-m ;
: at-q8-k  ( -- K ) at-tid-q8 @ at-k ;
: at-q41-m ( -- M ) at-tid-q41 @ at-m ;
: at-q41-k ( -- K ) at-tid-q41 @ at-k ;

: at-prepare-gemv ( -- )
  s" blk.0.attn_q.weight"   brain-tensor-find dup 0< if drop s" autotune: missing attn_q" exception throw then at-tid-q4a !
  s" blk.0.ffn_gate.weight" brain-tensor-find dup 0< if drop s" autotune: missing ffn_gate" exception throw then at-tid-q4b !
  s" token_embd.weight"    brain-tensor-find dup 0< if drop s" autotune: missing token_embd" exception throw then at-tid-q8 !
  s" blk.0.ffn_down.weight" brain-tensor-find dup 0< if drop s" autotune: missing ffn_down" exception throw then at-tid-q41 !
  \ One real forward pass captures representative activations (no history mutation)
  at-tune-toks at-y-ref 0 5 model-forward-last
  \ Q/K/V projection activation: row 4 of real attn_norm -> Q8_0
  tb-attn-norm 4 tb-d-model @ * 4 * +  at-q8x  tb-d-model @  op-quant-q8_0
  \ Gate/up activation uses the same d_model row; down uses real ffn_mid -> Q8_1
  tb-ffn-mid 4 tb-d-ff @ * 4 * +  at-q81x  tb-d-ff @  op-quant-q8_1
  \ LM head activation: real final norm row 4 -> Q8_0
  m-final-norm 4 tb-d-model @ * 4 * +  at-q8x  tb-d-model @  op-quant-q8_0
  \ Portable reference outputs, on identical buffers
  at-tid-q4a @ brain-tensor-data drop  at-q8x at-ref-q4a at-q4a-m at-q4a-k  gemv-q4-q8-scalar
  at-tid-q4b @ brain-tensor-data drop  at-q8x at-ref-q4b at-q4b-m at-q4b-k  gemv-q4-q8-scalar
  at-tid-q8  @ brain-tensor-data drop  at-q8x at-ref-q8  at-q8-m  at-q8-k   gemv-q8_0-q8_0-scalar
  at-tid-q41 @ brain-tensor-data drop  at-q81x at-ref-q41 at-q41-m at-q41-k gemv-q4_1-q8_1-scalar ;

: at-prepare-attn ( -- )
  at-attn-q at-attn-qwidth @ at-fill-rand
  at-attn-k 1023 tb-n-head-kv @ * tb-head-dim @ * at-fill-rand
  at-attn-v 1023 tb-n-head-kv @ * tb-head-dim @ * at-fill-rand
  AT-ATTN-NCTX 0 do
    i at-attn-ctxs swap cells + @ { ctx }
    at-attn-q at-attn-k at-attn-v at-attn-out
    ctx 1- tb-n-head @ tb-n-head-kv @ tb-head-dim @ at-attn-sbuf
    causal-gqa-attn-cached-f32
    at-attn-out
    at-attn-ref i at-attn-qwidth @ * 4 * +
    at-attn-qwidth @ 4 * move
  loop ;

: at-prepare-workloads ( -- )
  at-prepare-gemv
  at-prepare-attn ;

\ ---------------------------------------------------------------------------
\ Workload dispatch, validation, and timing
\ ---------------------------------------------------------------------------
: at-work-rows ( work -- n )
  { work }
  work 0 = if at-q4a-m
  else work 1 = if at-q4b-m
  else work 2 = if at-q8-m
  else work 3 = if at-q41-m
  else at-attn-qwidth @ then then then then ;
: at-work-ref ( work -- addr )
  { work }
  work 0 = if at-ref-q4a
  else work 1 = if at-ref-q4b
  else work 2 = if at-ref-q8
  else work 3 = if at-ref-q41
  else work 4 - at-attn-qwidth @ * 4 * at-attn-ref + then then then then ;
: at-kind-work-count ( kind -- n )
  { kind }
  kind 0 = if 2
  else kind 1 = if 1
  else kind 2 = if 1
  else kind 3 = if AT-ATTN-NCTX
  else 1 then then then then ;
: at-kind-work ( kind i -- work )
  { kind i }
  kind 0 = if i 0= if 0 else 1 then
  else kind 1 = if 2
  else kind 2 = if 3
  else kind 3 = if 4 i +
  else 0 then then then then ;
: at-invoke-work ( work xt -- )
  { work xt }
  work 0 = if
    at-tid-q4a @ brain-tensor-data drop at-q8x at-y-out at-q4a-m at-q4a-k xt execute
  else work 1 = if
    at-tid-q4b @ brain-tensor-data drop at-q8x at-y-out at-q4b-m at-q4b-k xt execute
  else work 2 = if
    at-tid-q8 @ brain-tensor-data drop at-q8x at-y-out at-q8-m at-q8-k xt execute
  else work 3 = if
    at-tid-q41 @ brain-tensor-data drop at-q81x at-y-out at-q41-m at-q41-k xt execute
  else
    work 4 - at-attn-ctxs swap cells + @ { ctx }
    at-attn-q at-attn-k at-attn-v at-attn-out
    ctx 1- tb-n-head @ tb-n-head-kv @ tb-head-dim @ at-attn-sbuf xt execute
  then then then then ;

: at-maxabs ( addr n -- ) ( F: -- max )
  { a n } 0e n 0 do a i 4 * + sf@ fabs fmax loop ;
: at-maxabs-diff ( a b n -- ) ( F: -- max )
  { a b n } 0e n 0 do a i 4 * + sf@ b i 4 * + sf@ f- fabs fmax loop ;
: at-gemv-pass? ( F: err refmax -- flag )
  1e-5 f* 1e-4 fmax f<= ;
: at-attn-pass? ( F: err refmax -- flag )
  2e-5 f* 1e-5 fmax f<= ;

: at-cand-valid? ( idx -- flag ) at-cand-valid swap cells + @ ;
: at-cand-pref@  ( idx -- pref ) at-cand-pref swap cells + @ ;
: at-cand-nw@    ( idx -- nw )   at-cand-nw   swap cells + @ ;
: at-cand-spin@  ( idx -- n )    at-cand-spin swap cells + @ ;
: at-cand-ns@    ( idx -- n )    at-cand-ns   swap cells + @ ;

: at-cand-applicable? ( idx -- flag )
  { idx }
  idx at-cand-kind@ 3 = if
    idx at-cand-name$ s" causal-gqa-attn-cached-neon-gqa3" str= if
      tb-n-head @ tb-n-head-kv @ / 3 =  tb-head-dim @ 64 =  and
    else true then
  else
    idx at-cand-kind@ 4 = if
      idx at-cand-nw@ dup 1 >= swap at-hw-cores @ <= and
    else true then
  then ;

: at-check-gemv-cand ( idx work -- flag )
  { idx work }
  work idx at-cand-xt@ at-invoke-work
  at-y-out work at-work-ref work at-work-rows at-maxabs-diff { F: err }
  err at-cand-err idx floats + f!
  err work at-work-ref work at-work-rows at-maxabs at-gemv-pass? ;

: at-check-attn-cand ( idx -- flag )
  { idx }
  0e { F: maxe }
  AT-ATTN-NCTX 0 do
    at-attn-q at-attn-k at-attn-v at-attn-out
    i at-attn-ctxs swap cells + @ { ctx }
    ctx 1- tb-n-head @ tb-n-head-kv @ tb-head-dim @ at-attn-sbuf
    idx at-cand-xt@ execute
    at-attn-out at-attn-ref i at-attn-qwidth @ * 4 * + at-attn-qwidth @ at-maxabs-diff
    maxe fmax to maxe
  loop
  maxe at-cand-err idx floats + f!
  maxe at-attn-ref AT-ATTN-NCTX at-attn-qwidth @ * at-maxabs at-attn-pass? ;

: at-validate-candidate ( idx kind -- flag )
  { idx kind }
  idx at-cand-applicable? 0= if false
  else
    kind 0 = if idx 0 at-check-gemv-cand idx 1 at-check-gemv-cand and
    else kind 1 = if idx 2 at-check-gemv-cand
    else kind 2 = if idx 3 at-check-gemv-cand
    else kind 3 = if idx at-check-attn-cand
    else true then then then then
  then ;

Create at-sort-buf AT-MAX-SAMPLES floats allot
: at-median ( addr n -- ) ( F: -- med )
  { a n }
  n 0= if 0e
  else
  n 0 do a i floats + f@ at-sort-buf i floats + f! loop
  n 1 ?do
    at-sort-buf i floats + f@ { F: key }
    i 1- { j }
    begin
      j 0>= if key at-sort-buf j floats + f@ f< else false then
    while
      at-sort-buf j floats + f@ at-sort-buf j 1+ floats + f!
      j 1- to j
    repeat
    key at-sort-buf j 1+ floats + f!
  loop
  at-sort-buf n 2/ floats + f@
  then ;

: at-store-sample ( us idx -- )
  { us idx }
  idx at-cand-ns@ AT-MAX-SAMPLES < if
    us s>f idx idx at-cand-ns@ at-cand-slot f!
    1 idx cells at-cand-ns + +!
  then ;
: at-cand-median! ( idx -- )
  { idx }
  idx at-cand-ns@ 0= if
    0e at-cand-med idx floats + f!
  else
    idx 0 at-cand-slot idx at-cand-ns@ at-median
    at-cand-med idx floats + f!
  then ;

: at-time-combined ( idx kind -- us )
  { idx kind }
  utime drop { t0 }
  kind at-kind-work-count 0 do
    kind i at-kind-work idx at-cand-xt@ at-invoke-work
  loop
  utime drop t0 - ;
: at-warm-cand ( idx kind -- )
  { idx kind }
  kind at-kind-work-count 0 do
    kind i at-kind-work idx at-cand-xt@ at-invoke-work
  loop ;

Variable at-reps 15 at-reps !
: at-set-reps ( n -- ) 5 max 31 min at-reps ! ;

: at-bench-kind ( kind -- )
  { kind }
  at-ncand @ 0 do
    i at-cand-kind@ kind = if
      i kind at-validate-candidate { flag }
      flag at-cand-valid i cells + !
      0 at-cand-ns i cells + !
    then
  loop
  at-ncand @ 0 do
    i at-cand-kind@ kind = if
      i at-cand-valid? if i kind at-warm-cand then
    then
  loop
  at-reps @ 0 do
    i 1 and 0= if
      at-ncand @ 0 do
        i at-cand-kind@ kind = if
          i at-cand-valid? if i kind at-time-combined i at-store-sample then
        then
      loop
    else
      at-ncand @ 0 do
        at-ncand @ 1- i - { ci }
        ci at-cand-kind@ kind = if
          ci at-cand-valid? if ci kind at-time-combined ci at-store-sample then
        then
      loop
    then
  loop
  at-ncand @ 0 do
    i at-cand-kind@ kind = i at-cand-valid? and if i at-cand-median! then
  loop ;

\ --- Writer selection with uncertainty preference for established defaults ---
Variable at-best
FVariable at-bestmed
Variable at-bestpref
: at-consider ( idx -- )
  { idx }
  idx at-cand-med@ { F: m }
  at-best @ 0< if
    idx at-best !  m at-bestmed f!  idx at-cand-pref@ at-bestpref !
  else
    m at-bestmed f@ 0.98e f* f< if
      idx at-best !  m at-bestmed f!  idx at-cand-pref@ at-bestpref !
    else
      m at-bestmed f@ 1.02e f* f<= if
        idx at-cand-pref@ at-bestpref @ < if
          idx at-best !  m at-bestmed f!  idx at-cand-pref@ at-bestpref !
        then
      then
    then
  then ;
: at-select-kind ( kind -- idx )
  { kind }
  -1 at-best !  0e at-bestmed f!  999 at-bestpref !
  at-ncand @ 0 do
    i at-cand-kind@ kind = i at-cand-valid? and if i at-consider then
  loop
  at-best @ ;

\ --- Worker-pool stage (pool output is validated before timing) ---
Variable at-tuning-us 0 at-tuning-us !
Variable at-sel-q4 -1 at-sel-q4 !
Variable at-sel-q8 -1 at-sel-q8 !
Variable at-sel-q41 -1 at-sel-q41 !
Variable at-sel-attn -1 at-sel-attn !
Variable at-sel-workers -1 at-sel-workers !
Variable at-sel-spin 5000 at-sel-spin !
Variable at-worker-idx -1 at-worker-idx !
Variable at-sel-q80-xt
Variable at-sel-q81-xt

: at-bench-workers ( -- )
  at-ncand @ 0 do
    i at-cand-worker? if
      i { ci }
      ci at-cand-nw@ { nw }
      pool-active @ if pool-destroy then
      nw pool-init
      ci at-cand-spin@ pool-set-spin
      at-sel-q4 @ at-cand-xt@ pool-set-kernel
      at-sel-q8 @ at-cand-xt@ pool-q8-kernel !
      at-sel-q41 @ at-cand-xt@ pool-q41-kernel !
      at-tid-q4b @ brain-tensor-data drop at-q8x at-y-out at-q4b-m at-q4b-k pool-gemv
      at-y-out at-ref-q4b at-q4b-m at-maxabs-diff { F: e1 }
      at-tid-q8 @ brain-tensor-data drop at-q8x at-y-out at-q8-m at-q8-k pool-gemv-q8_0
      at-y-out at-ref-q8 at-q8-m at-maxabs-diff { F: e2 }
      e1 e2 fmax { F: e }
      e at-cand-err ci floats + f!
      e at-ref-q4b at-q4b-m at-maxabs at-ref-q8 at-q8-m at-maxabs fmax at-gemv-pass?
      at-cand-valid ci cells + !
      0 at-cand-ns ci cells + !
      ci at-cand-valid? if
        at-tid-q4b @ brain-tensor-data drop at-q8x at-y-out at-q4b-m at-q4b-k pool-gemv
        at-tid-q8 @ brain-tensor-data drop at-q8x at-y-out at-q8-m at-q8-k pool-gemv-q8_0
        at-reps @ 0 do
          utime drop { t0 }
          at-tid-q4b @ brain-tensor-data drop at-q8x at-y-out at-q4b-m at-q4b-k pool-gemv
          at-tid-q8 @ brain-tensor-data drop at-q8x at-y-out at-q8-m at-q8-k pool-gemv-q8_0
          utime drop t0 - ci at-store-sample
        loop
        ci at-cand-median!
      then
      pool-destroy
    then
  loop ;

: at-selected-info ( -- )
  ." autotune: hardware=" at-hw-id type cr
  ." autotune: brain=" at-brain-id type cr
  ." autotune: q4_gemv=" at-sel-q4 @ at-cand-name$ type
  ."  q8_gemv=" at-sel-q8 @ at-cand-name$ type
  ."  q41_gemv=" at-sel-q41 @ at-cand-name$ type cr
  ." autotune: attn=" at-sel-attn @ at-cand-name$ type
  ."  workers=" at-sel-workers @ 0 .r
  ."  spin=" at-sel-spin @ 0 .r
  ."  tuning_us=" at-tuning-us @ 0 .r cr ;

: at-tuning-us@ ( -- u ) at-tuning-us @ ;

\ ---------------------------------------------------------------------------
\ Inspect / apply selected configuration
\ ---------------------------------------------------------------------------
Variable at-sv-q4-xt
Variable at-sv-q8-xt
Variable at-sv-q41-xt
Variable at-sv-q80-xt
Variable at-sv-q81-xt
Variable at-sv-attn-xt
Variable at-sv-pool-active
Variable at-sv-nw
Variable at-sv-spin
Variable at-sv-q4k
Variable at-sv-q8k
Variable at-sv-q41k
: at-config-save ( -- )
  action-of matvec-q4-q8   at-sv-q4-xt !
  action-of op-matvec-q8_0 at-sv-q8-xt !
  action-of op-matvec-q4_1 at-sv-q41-xt !
  action-of op-quant-q8_0  at-sv-q80-xt !
  action-of op-quant-q8_1  at-sv-q81-xt !
  action-of op-attn-cached at-sv-attn-xt !
  pool-active @ at-sv-pool-active !
  pool-nw @ at-sv-nw !
  pool-spin-limit @ at-sv-spin !
  job-kernel-xt @ at-sv-q4k !
  pool-q8-kernel @ at-sv-q8k !
  pool-q41-kernel @ at-sv-q41k ! ;

: (at-config-restore) ( -- )
  ?matvec-quiescent
  pool-active @ if pool-destroy then
  at-sv-q4-xt @  is matvec-q4-q8
  at-sv-q8-xt @  is op-matvec-q8_0
  at-sv-q41-xt @ is op-matvec-q4_1
  at-sv-q80-xt @ is op-quant-q8_0
  at-sv-q81-xt @ is op-quant-q8_1
  at-sv-attn-xt @ is op-attn-cached
  at-sv-pool-active @ if
    at-sv-nw @ pool-init
    at-sv-spin @ pool-set-spin
    at-sv-q4k @ pool-set-kernel
    at-sv-q8k @ pool-q8-kernel !
    at-sv-q41k @ pool-q41-kernel !
  then
  kv-ready @ if kv-invalidate then ;
: at-config-restore ( -- )
  ['] (at-config-restore) catch ?dup if throw then ;

\ Loaded-profile state (also used to apply the in-memory tuning selection)
Variable at-ld-version -1 at-ld-version !
Variable at-ld-q4 -1 at-ld-q4 !
Variable at-ld-q8 -1 at-ld-q8 !
Variable at-ld-q41 -1 at-ld-q41 !
Variable at-ld-attn -1 at-ld-attn !
Variable at-ld-workers -1 at-ld-workers !
Variable at-ld-spin -1 at-ld-spin !
Variable at-ld-q80 -1 at-ld-q80 !
Variable at-ld-q81 -1 at-ld-q81 !
Variable at-ld-tuning-us 0 at-ld-tuning-us !
Variable at-profile-load-us 0 at-profile-load-us !

: at-sel->loaded ( -- )
  1 at-ld-version !
  at-sel-q4 @ at-ld-q4 !
  at-sel-q8 @ at-ld-q8 !
  at-sel-q41 @ at-ld-q41 !
  at-sel-attn @ at-ld-attn !
  at-sel-workers @ at-ld-workers !
  at-sel-spin @ at-ld-spin !
  at-tuning-us @ at-ld-tuning-us !
  at-sel-q80-xt @ at-ld-q80 !
  at-sel-q81-xt @ at-ld-q81 ! ;

: (at-apply-loaded) ( -- )
  ?matvec-quiescent
  at-config-save
  pool-active @ if pool-destroy then
  at-ld-workers @ 1 > if
    at-ld-workers @ pool-init
    at-ld-spin @ pool-set-spin
    at-ld-q4 @ at-cand-xt@ pool-set-kernel
    at-ld-q8 @ at-cand-xt@ pool-q8-kernel !
    at-ld-q41 @ at-cand-xt@ pool-q41-kernel !
    ['] pool-gemv      is matvec-q4-q8
    ['] pool-gemv-q8_0 is op-matvec-q8_0
    ['] pool-gemv-q4_1 is op-matvec-q4_1
  else
    at-ld-q4 @ at-cand-xt@  is matvec-q4-q8
    at-ld-q8 @ at-cand-xt@  is op-matvec-q8_0
    at-ld-q41 @ at-cand-xt@ is op-matvec-q4_1
  then
  at-ld-attn @ at-cand-xt@ is op-attn-cached
  at-ld-q80 @ is op-quant-q8_0
  at-ld-q81 @ is op-quant-q8_1
  kv-ready @ if kv-invalidate then ;
: at-apply-loaded ( -- )
  ['] (at-apply-loaded) catch ?dup if at-config-restore throw then ;
: at-apply-selected ( -- )
  at-sel-q4 @ 0< if s" autotune: no selected configuration (run at-tune)" exception throw then
  at-sel->loaded
  at-apply-loaded ;

\ ---------------------------------------------------------------------------
\ Versioned, non-executable profile persistence
\ ---------------------------------------------------------------------------
1024 constant AT-LINE-MAX
Create at-line-buf AT-LINE-MAX allot
Variable at-line-len
: at-line-reset ( -- ) 0 at-line-len ! ;
: at-line+char ( ch -- )
  at-line-len @ AT-LINE-MAX >= if s" autotune: line buffer overflow" exception throw then
  at-line-buf at-line-len @ + c! 1 at-line-len +! ;
: at-line+ ( c-addr u -- )
  dup at-line-len @ + AT-LINE-MAX > if s" autotune: line buffer overflow" exception throw then
  dup >r at-line-buf at-line-len @ + swap move r> at-line-len +! ;
: at-line+u ( u -- ) 0 <# #s #> at-line+ ;
: at-line$ ( -- c-addr u ) at-line-buf at-line-len @ ;
: at-write-line ( fd -- )
  at-line$ rot write-line throw ;
: at-write-kv ( c-addr u c-addr u fd -- )
  { ka ku va vu fd }
  at-line-reset
  [char] " at-line+char ka ku at-line+ [char] " at-line+char
  [char] : at-line+char bl at-line+char
  [char] " at-line+char va vu at-line+ [char] " at-line+char
  [char] , at-line+char fd at-write-line ;
: at-write-kv-last ( c-addr u c-addr u fd -- )
  { ka ku va vu fd }
  at-line-reset
  [char] " at-line+char ka ku at-line+ [char] " at-line+char
  [char] : at-line+char bl at-line+char
  [char] " at-line+char va vu at-line+ [char] " at-line+char
  fd at-write-line ;
: at-write-kv-u ( c-addr u u fd -- )
  { ka ku v fd }
  at-line-reset
  [char] " at-line+char ka ku at-line+ [char] " at-line+char
  [char] : at-line+char bl at-line+char
  v at-line+u [char] , at-line+char fd at-write-line ;
: at-write-kv-u-last ( c-addr u u fd -- )
  { ka ku v fd }
  at-line-reset
  [char] " at-line+char ka ku at-line+ [char] " at-line+char
  [char] : at-line+char bl at-line+char
  v at-line+u fd at-write-line ;
: at-quant-q80-name$ ( -- c-addr u ) action-of op-quant-q8_0 >name name>string ;
: at-quant-q81-name$ ( -- c-addr u ) action-of op-quant-q8_1 >name name>string ;

256 constant AT-PATH2-MAX
Create at-path2-buf AT-PATH2-MAX allot
Variable at-path2-len
: at-path2! ( c-addr u -- )
  dup AT-PATH2-MAX > if s" autotune: profile path too long" exception throw then
  dup at-path2-len !  at-path2-buf swap move ;
: at-path2$ ( -- c-addr u ) at-path2-buf at-path2-len @ ;

: at-profile-save ( c-addr u -- )
  at-path2!
  at-mkdir-out
  at-path2$ w/o create-file throw { fd }
  at-line-reset [char] { at-line+char fd at-write-line
  s" profile_format" s" forthbrain-autotune-v1" fd at-write-kv
  s" profile_version" 1 fd at-write-kv-u
  s" hardware_id" at-hw-id fd at-write-kv
  s" brain_id" at-brain-id fd at-write-kv
  s" brain_sha256" at-brain-sha fd at-write-kv
  s" q4_gemv" at-sel-q4 @ at-cand-name$ fd at-write-kv
  s" q8_gemv" at-sel-q8 @ at-cand-name$ fd at-write-kv
  s" q41_gemv" at-sel-q41 @ at-cand-name$ fd at-write-kv
  s" attn_cached" at-sel-attn @ at-cand-name$ fd at-write-kv
  s" workers" at-sel-workers @ fd at-write-kv-u
  s" spin" at-sel-spin @ fd at-write-kv-u
  s" quant_q8_0" at-quant-q80-name$ fd at-write-kv
  s" quant_q8_1" at-quant-q81-name$ fd at-write-kv
  s" validation_status" s" pass" fd at-write-kv
  s" tuning_us" at-tuning-us @ fd at-write-kv-u
  s" tuning_reps" at-reps @ fd at-write-kv-u
  s" tuning_contexts" s" 8,64,256,512,1023" fd at-write-kv
  s" tuning_shapes" s" attn_q:576x576,ffn_gate:1536x576,token_embd:49152x576,ffn_down:576x1536" fd at-write-kv-last
  at-line-reset [char] } at-line+char fd at-write-line
  fd close-file throw ;

: at-quant-xt ( c-addr u q8_1? -- xt | 0 )
  { ca n q81 }
  q81 if
    ca n s" quantize-f32>q8_1-scalar" str= if ['] quantize-f32>q8_1-scalar
    else ca n s" quantize-f32>q8_1-forth-neon" str= if ['] quantize-f32>q8_1-forth-neon
    else 0 then then
  else
    ca n s" quantize-f32>q8_0-scalar" str= if ['] quantize-f32>q8_0-scalar
    else ca n s" quantize-f32>q8_0-forth-neon" str= if ['] quantize-f32>q8_0-forth-neon
    else 0 then then
  then ;
: at-ld-reset ( -- )
  -1 at-ld-version !
  -1 at-ld-q4 !  -1 at-ld-q8 !  -1 at-ld-q41 !  -1 at-ld-attn !
  -1 at-ld-workers !  -1 at-ld-spin !  0 at-ld-q80 !  0 at-ld-q81 !
  0 at-ld-tuning-us ! ;

: at-worker-valid? ( n -- flag )
  { n } n 1 = n 2 = or n 4 = or n 8 = or n 12 = or ;
: at-ensure-ready ( -- )
  ?brain-open
  at-ready @ 0= if
    at-alloc at-prepare-workloads
  then
  at-ncand @ 0= if at-register-defaults then ;
: at-ld-validate ( -- )
  at-ld-version @ 1 <> if s" autotune: unsupported profile version" exception throw then
  at-ld-q4 @ 0< if s" autotune: profile missing q4 selection" exception throw then
  at-ld-q8 @ 0< if s" autotune: profile missing q8 selection" exception throw then
  at-ld-q41 @ 0< if s" autotune: profile missing q41 selection" exception throw then
  at-ld-attn @ 0< if s" autotune: profile missing attention selection" exception throw then
  at-ld-workers @ at-worker-valid? 0= if s" autotune: invalid worker count" exception throw then
  at-ld-workers @ at-hw-cores @ > if s" autotune: worker count exceeds hardware cores" exception throw then
  at-ld-spin @ 0< if s" autotune: invalid spin value" exception throw then
  at-ld-q80 @ 0= if s" autotune: profile missing q8_0 quantizer" exception throw then
  at-ld-q81 @ 0= if s" autotune: profile missing q8_1 quantizer" exception throw then
  at-ld-q4 @ at-cand-kind@ 0 <> if s" autotune: q4 selection has wrong kind" exception throw then
  at-ld-q8 @ at-cand-kind@ 1 <> if s" autotune: q8 selection has wrong kind" exception throw then
  at-ld-q41 @ at-cand-kind@ 2 <> if s" autotune: q41 selection has wrong kind" exception throw then
  at-ld-attn @ at-cand-kind@ 3 <> if s" autotune: attention selection has wrong kind" exception throw then
  at-ld-q4 @ 0 at-validate-candidate 0= if s" autotune: q4 selection failed correctness gate" exception throw then
  at-ld-q8 @ 1 at-validate-candidate 0= if s" autotune: q8 selection failed correctness gate" exception throw then
  at-ld-q41 @ 2 at-validate-candidate 0= if s" autotune: q41 selection failed correctness gate" exception throw then
  at-ld-attn @ 3 at-validate-candidate 0= if s" autotune: attention selection failed correctness gate" exception throw then ;

Variable at-file-len
Variable at-fv-a
Variable at-fv-u
Variable at-key-len
Variable at-vs
: at-value-len ( va -- len )
  0 begin 2dup + c@ 10 <> while 1+ repeat nip ;
: at-find-value ( ka ku -- va vu )
  dup at-key-len !
  at-file-buf at-file-len @ 2swap search
  0= if s" autotune: missing profile key" exception throw then
  at-fv-u ! at-fv-a !
  at-fv-a @ at-key-len @ + at-vs !
  at-vs @ at-value-len
  at-vs @ swap ;

Variable at-json-j
Variable at-json-ch
: at-json-normalize ( addr len -- addr len )
  { a n }
  0 at-json-j !
  n 0 do
    a i + c@ at-json-ch !
    at-json-ch @ [char] " = at-json-ch @ [char] , = or
    at-json-ch @ [char] { = or at-json-ch @ [char] } = or
    at-json-ch @ bl = or at-json-ch @ 9 = or at-json-ch @ 13 = or if
    else
      at-json-ch @ [char] : = if [char] = else at-json-ch @ then
      a at-json-j @ + c!
      1 at-json-j +!
    then
  loop
  a at-json-j @ ;
: at-profile-load ( c-addr u -- )
  utime drop { t0 }
  at-path2!
  at-ld-reset
  at-path2$ at-slurp at-json-normalize at-file-len !
  s" profile_format=" at-find-value s" forthbrain-autotune-v1" str= 0= if s" autotune: unsupported profile format" exception throw then
  s" profile_version=" at-find-value at-str>u at-ld-version !
  s" hardware_id=" at-find-value at-hw-id compare 0<> if s" autotune: hardware identity mismatch" exception throw then
  s" brain_id=" at-find-value at-brain-id compare 0<> if s" autotune: Brain identity mismatch" exception throw then
  s" brain_sha256=" at-find-value s" unknown" str= 0= if
    s" brain_sha256=" at-find-value at-brain-sha compare 0<> if s" autotune: Brain checksum mismatch" exception throw then
  then
  s" q4_gemv=" at-find-value at-cand-find dup 0< if drop s" autotune: unknown q4 candidate" exception throw then at-ld-q4 !
  s" q8_gemv=" at-find-value at-cand-find dup 0< if drop s" autotune: unknown q8 candidate" exception throw then at-ld-q8 !
  s" q41_gemv=" at-find-value at-cand-find dup 0< if drop s" autotune: unknown q41 candidate" exception throw then at-ld-q41 !
  s" attn_cached=" at-find-value at-cand-find dup 0< if drop s" autotune: unknown attention candidate" exception throw then at-ld-attn !
  s" workers=" at-find-value at-str>u at-ld-workers !
  s" spin=" at-find-value at-str>u at-ld-spin !
  s" quant_q8_0=" at-find-value 0 at-quant-xt dup 0= if drop s" autotune: invalid q8_0 quantizer" exception throw then at-ld-q80 !
  s" quant_q8_1=" at-find-value 1 at-quant-xt dup 0= if drop s" autotune: invalid q8_1 quantizer" exception throw then at-ld-q81 !
  s" validation_status=" at-find-value s" pass" str= 0= if s" autotune: profile validation status is not pass" exception throw then
  s" tuning_us=" at-find-value at-str>u at-ld-tuning-us !
  at-ensure-ready
  at-ld-validate
  utime drop t0 - at-profile-load-us ! ;

: at-profile-show ( -- )
  ." profile_version=" at-ld-version @ 0 .r cr
  ." q4_gemv=" at-ld-q4 @ at-cand-name$ type cr
  ." q8_gemv=" at-ld-q8 @ at-cand-name$ type cr
  ." q41_gemv=" at-ld-q41 @ at-cand-name$ type cr
  ." attn_cached=" at-ld-attn @ at-cand-name$ type cr
  ." workers=" at-ld-workers @ 0 .r ."  spin=" at-ld-spin @ 0 .r
  ."  tuning_us=" at-ld-tuning-us @ 0 .r cr ;

\ ---------------------------------------------------------------------------
\ Raw benchmark evidence CSV (shared output policy)
\ ---------------------------------------------------------------------------
: at-sel-idx ( kind -- idx )
  { kind }
  kind 0 = if at-sel-q4 @
  else kind 1 = if at-sel-q8 @
  else kind 2 = if at-sel-q41 @
  else kind 3 = if at-sel-attn @
  else at-worker-idx @ then then then then ;
64 constant AT-LABEL-MAX
Create at-label-buf AT-LABEL-MAX allot
Variable at-label-len
: at-label-reset ( -- ) 0 at-label-len ! ;
: at-label+u ( u -- ) 0 <# #s #> { a n } n at-label-len @ + AT-LABEL-MAX > if s" autotune: label overflow" exception throw then a at-label-buf at-label-len @ + n move n at-label-len +! ;
: at-work-label$ ( work -- c-addr u )
  { work }
  work 9 = if s" q4_attn_q_plus_ffn_gate"
  else work 10 = if s" q8_token_embd_49152x576"
  else work 11 = if s" q41_ffn_down_576x1536"
  else work 12 = if s" cached_ctx_8_64_256_512_1023"
  else work 13 = if s" workers_q4b_plus_q8"
  else work 0 = if s" attn_q_576x576"
  else work 1 = if s" ffn_gate_1536x576"
  else work 2 = if s" token_embd_49152x576"
  else work 3 = if s" ffn_down_576x1536"
  else
    work 4 - at-attn-ctxs swap cells + @ { ctx }
    at-label-reset
    s" attn_ctx_" { a n } a at-label-buf n move n at-label-len !
    ctx at-label+u
    at-label-buf at-label-len @
  then then then then then then then then then ;
: at-time-work-once ( idx work -- us )
  { idx work }
  utime drop { t0 }
  work idx at-cand-xt@ at-invoke-work
  utime drop t0 - ;
: at-report-one ( idx work -- ) ( F: -- med )
  { idx work }
  at-reps @ 0 do
    work idx at-time-work-once s>f at-sort-buf i floats + f!
  loop
  at-sort-buf at-reps @ at-median ;
Variable at-row-med
Variable at-ci
: at-row-data ( fd idx kind work med-us -- )
  { fd idx kind work med-us }
  at-line-reset
  kind at-line+u [char] , at-line+char
  idx at-cand-name$ at-line+ [char] , at-line+char
  kind at-line+u [char] , at-line+char
  work at-work-label$ at-line+ [char] , at-line+char
  med-us at-line+u [char] , at-line+char
  idx at-cand-valid? 0= if 0 else 1 then at-line+u [char] , at-line+char
  idx at-cand-err@ 1e6 f* f>s at-line+u [char] , at-line+char
  idx kind at-sel-idx = if 1 else 0 then at-line+u
  fd at-write-line ;
: at-write-worker-row ( fd idx -- )
  { fd idx }
  at-line-reset
  s" 4," at-line+ idx at-cand-name$ at-line+ s" ,4,workers_combined," at-line+
  idx at-cand-med@ f>s at-line+u [char] , at-line+char
  idx at-cand-valid? 0= if 0 else 1 then at-line+u [char] , at-line+char
  idx at-cand-err@ 1e6 f* f>s at-line+u [char] , at-line+char
  idx 4 at-sel-idx = if 1 else 0 then at-line+u
  fd at-write-line ;
: at-write-raw ( -- )
  at-mkdir-out
  at-raw-results-path w/o create-file throw { fd }
  at-line-reset
  s" stage,candidate,kind,workload,median_us,valid,err_ppm,selected" at-line+
  at-line$ fd write-line throw
  at-ncand @ 0 do
    i at-cand-kind@ 0 = if
      fd i 0 9  i at-cand-med@ f>s at-row-data
    then
    i at-cand-kind@ 1 = if
      fd i 1 10 i at-cand-med@ f>s at-row-data
    then
    i at-cand-kind@ 2 = if
      fd i 2 11 i at-cand-med@ f>s at-row-data
    then
    i at-cand-kind@ 3 = if
      fd i 3 12 i at-cand-med@ f>s at-row-data
    then
    i at-cand-kind@ 4 = if
      fd i at-write-worker-row
    then
  loop
  fd close-file throw ;

: at-profile-apply ( -- ) at-apply-loaded ;

\ Tuning driver (defined after all helpers to keep the dependency order explicit).
Variable at-t0
: at-tune-init ( -- )
  at-hw-build at-hw-cores-read
  at-brain-id-build at-brain-sha-build
  at-alloc at-prepare-workloads at-register-defaults
  action-of op-quant-q8_0 at-sel-q80-xt !
  action-of op-quant-q8_1 at-sel-q81-xt ! ;
: at-tune-stages ( -- )
  0 at-bench-kind 0 at-select-kind at-sel-q4 !
  1 at-bench-kind 1 at-select-kind at-sel-q8 !
  2 at-bench-kind 2 at-select-kind at-sel-q41 !
  3 at-bench-kind 3 at-select-kind at-sel-attn ! ;
: at-tune-workers ( -- )
  at-bench-workers 4 at-select-kind dup at-worker-idx ! at-sel-workers !
  at-worker-idx @ 0>= if
    at-worker-idx @ at-cand-nw@ at-sel-workers !
    at-worker-idx @ at-cand-spin@ at-sel-spin !
  then ;
: at-tune ( -- )
  ?brain-open ?matvec-quiescent
  utime drop at-t0 !
  at-tune-init at-tune-stages at-tune-workers
  utime drop at-t0 @ - at-tuning-us !
  at-selected-info ;
: at-run ( -- ) at-tune at-write-raw ;
