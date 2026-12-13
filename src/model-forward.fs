\ FORTHBrain Experiment 007 — Complete Llama Model Forward Pass in Forth
\
\ Executes the complete SmolLM2-135M Llama-architecture Brain from valid integer
\ token IDs to independently validated FP32 vocabulary logits:
\   token IDs -> brain-embed-tokens (Q8_0)
\             -> blk.0 .. blk.29 via op-transformer-block (chained)
\             -> final RMSNorm (output_norm.weight, F32)
\             -> tied Q8_0 x Q8_0 vocabulary projection via op-lm-head
\
\ Interface:
\   model-alloc        ( max-seq -- )
\   model-free         ( -- )
\   model-forward-last ( tok-ids logits-f32 pos0 seq -- )   \ final position only [vocab]
\   model-forward-all  ( tok-ids logits-f32 pos0 seq -- )   \ all positions [seq, vocab]
\   op-lm-head         ( norm-f32 logits-f32 -- )           \ Defer replaceable LM head
\   on-layer-done      ( hidden-addr seq blk-idx -- )       \ Defer per-layer hook (noop default)
\   logits-argmax      ( logits-f32 n -- best-idx )
\   logits-print-topk  ( logits-f32 vocab k -- )
\   model-token-piece  ( tok-id -- c-addr u )

[defined] tb-alloc [IF] [ELSE] require transformer-block.fs [THEN]
[defined] model-use-portable [IF] [ELSE] require model-portable.fs [THEN]

Variable m-ready          0 m-ready !
Variable m-busy           0 m-busy !
Variable m-bound-map      0 m-bound-map !
Variable m-bound-gen      0 m-bound-gen !
Variable m-vocab-size     0 m-vocab-size !
Variable m-ctx-len        0 m-ctx-len !
Variable m-tied-output    0 m-tied-output !
Variable m-tid-embd      -1 m-tid-embd !
Variable m-tid-outnorm   -1 m-tid-outnorm !
Variable m-tid-output    -1 m-tid-output !
Variable m-kv-tokens     -1 m-kv-tokens !
Variable m-extra-sz       0 m-extra-sz !

0 Value m-hidden-a      \ [max_seq, d_model] f32 ping-pong buffer A
0 Value m-hidden-b      \ [max_seq, d_model] f32 ping-pong buffer B
0 Value m-final-norm    \ [max_seq, d_model] f32 final RMSNorm output
0 Value m-q8-norm       \ (d_model/32)*34 bytes Q8_0 buffer for LM head input

\ Optional off-by-default model-level profiling counters (microseconds)
Variable m-prof-on       0 m-prof-on !
Variable m-prof-embd-us  0 m-prof-embd-us !
Variable m-prof-norm-us  0 m-prof-norm-us !
Variable m-prof-lmh-us   0 m-prof-lmh-us !
Create   m-prof-blk-us   64 cells allot

: m-prof-reset ( -- )
  0 m-prof-embd-us !  0 m-prof-norm-us !  0 m-prof-lmh-us !
  m-prof-blk-us 64 cells 0 fill ;

: m-t0 ( -- u ) m-prof-on @ if utime drop else 0 then ;
: m-t+ ( t0 var -- ) m-prof-on @ if utime drop rot - swap +! else 2drop then ;

\ Introspection words
: model-vocab-size    ( -- u ) m-vocab-size @ ;
: model-d-model       ( -- u ) tb-d-model @ ;
: model-n-layer       ( -- u ) tb-n-layer @ ;
: model-max-seq       ( -- u ) tb-max-seq @ ;
: model-ctx-len       ( -- u ) m-ctx-len @ ;
: model-tied-output?  ( -- f ) m-tied-output @ 0<> ;
: model-scratch-bytes ( -- u ) tb-scratch-bytes m-extra-sz @ + ;

: ?model-ready ( -- )
  ?brain-open
  m-ready @ 0= if s" model: call model-alloc before executing" exception throw then
  m-bound-map @ brain-map-addr @ <>  m-bound-gen @ brain-gen-id @ <> or if
    s" model: Brain instance changed; call model-alloc again" exception throw
  then ;

: m-grab ( n -- addr )
  dup m-extra-sz +!
  allocate throw ;

: m-free-one ( addr -- )
  ?dup if free throw then ;

: model-free ( -- )
  ?matvec-quiescent
  m-busy @ 0<> if s" model: cannot free while forward pass is active" exception throw then
  m-hidden-a   m-free-one  0 to m-hidden-a
  m-hidden-b   m-free-one  0 to m-hidden-b
  m-final-norm m-free-one  0 to m-final-norm
  m-q8-norm    m-free-one  0 to m-q8-norm
  0 m-extra-sz !
  0 m-ready !
  0 m-bound-map !
  tb-ready @ if tb-free then ;

\ Allocate reusable model + block scratch and resolve global model tensors.
: model-alloc ( max-seq -- )
  ?brain-open
  ?matvec-quiescent
  m-busy @ 0<> if s" model: cannot re-allocate while forward pass is active" exception throw then
  m-ready @ if model-free then
  tb-alloc

  s" llama.vocab_size" brain-kv-find dup 0< if drop s" model: missing llama.vocab_size" exception throw then
  brain-kv-u32 m-vocab-size !
  s" llama.context_length" brain-kv-find dup 0< if drop s" model: missing llama.context_length" exception throw then
  brain-kv-u32 m-ctx-len !

  s" token_embd.weight" brain-tensor-find dup 0< if drop s" model: token_embd.weight missing" exception throw then
  dup m-tid-embd !
  dup brain-tensor-type 8 <> if drop s" model: token_embd.weight must be Q8_0" exception throw then
  dup 0 brain-tensor-ne tb-d-model @ <> if drop s" model: token_embd ne0 != d_model" exception throw then
  1 brain-tensor-ne m-vocab-size @ <> if s" model: token_embd ne1 != vocab_size" exception throw then

  s" output_norm.weight" brain-tensor-find dup 0< if drop s" model: output_norm.weight missing" exception throw then
  dup m-tid-outnorm !
  dup brain-tensor-type 0 <> if drop s" model: output_norm.weight must be F32" exception throw then
  0 brain-tensor-ne tb-d-model @ <> if s" model: output_norm ne0 != d_model" exception throw then

  \ Detect whether output.weight exists or is tied to token_embd.weight
  s" output.weight" brain-tensor-find dup 0>= if
    dup m-tid-output !
    0 m-tied-output !
    dup brain-tensor-type 8 <> if drop s" model: unsupported output.weight type (expected Q8_0)" exception throw then
    dup 0 brain-tensor-ne tb-d-model @ <> if drop s" model: output.weight ne0 != d_model" exception throw then
    1 brain-tensor-ne m-vocab-size @ <> if s" model: output.weight ne1 != vocab_size" exception throw then
  else
    drop
    m-tid-embd @ m-tid-output !
    1 m-tied-output !
  then

  s" tokenizer.ggml.tokens" brain-kv-find m-kv-tokens !

  0 m-extra-sz !
  tb-max-seq @ tb-d-model @ * 4 * { hbytes }
  hbytes m-grab to m-hidden-a
  hbytes m-grab to m-hidden-b
  hbytes m-grab to m-final-norm
  tb-d-model @ 5 rshift 34 * m-grab to m-q8-norm

  brain-map-addr @ m-bound-map !
  brain-gen-id   @ m-bound-gen !
  1 m-ready ! ;

\ Zero-copy lookup of raw GGUF vocabulary piece string for token ID
: model-token-piece ( tok-id -- c-addr u )
  ?model-ready
  dup 0< over m-vocab-size @ >= or if drop s" model: token id out of range" exception throw then
  m-kv-tokens @ dup 0< if 2drop s" <no-vocab>" exit then
  swap brain-kv-arr-str ;

\ Default output projection for one normalized hidden vector [d_model] -> [vocab_size] logits
: model-lm-head-one ( norm-f32 logits-f32 -- )
  ?model-ready
  { norm logits }
  tb-d-model @ { dm }
  norm m-q8-norm dm op-quant-q8_0
  m-tid-output @ brain-tensor-data drop
  m-q8-norm logits m-vocab-size @ dm op-matvec-q8_0 ;

\ Replaceable output projection & optional per-layer inspection hook
Defer op-lm-head     ( norm-f32 logits-f32 -- )
Defer on-layer-done  ( hidden-addr seq blk-idx -- )

' model-lm-head-one is op-lm-head
: layer-hook-noop ( hidden-addr seq blk-idx -- ) 2drop drop ;
' layer-hook-noop   is on-layer-done

\ Validate token IDs, starting position, and sequence length before execution
: model-validate-inputs ( tok-ids pos0 seq -- )
  { tids pos0 seq }
  seq 1 < seq tb-max-seq @ > or if s" model: invalid seq length" exception throw then
  pos0 0< if s" model: negative pos0" exception throw then
  pos0 seq + m-ctx-len @ > if s" model: pos0 + seq exceeds context_length" exception throw then
  seq 0 do
    tids i cells + @ dup 0< swap m-vocab-size @ >= or if
      s" model: token id out of range" exception throw
    then
  loop ;

\ Internal: run embedding -> all 30 blocks -> final RMSNorm (leaving result in m-final-norm)
: (model-forward-hidden) ( tok-ids pos0 seq -- )
  { tids pos0 seq }
  ?model-ready
  tids pos0 seq model-validate-inputs

  \ Step 1: Embedding lookup (Q8_0 -> FP32)
  m-t0
  tids m-hidden-a seq brain-embed-tokens
  m-prof-embd-us m-t+

  \ Step 2: Execute all transformer blocks in architecture order, ping-ponging buffers
  m-hidden-a { src }
  m-hidden-b { dst }
  tb-n-layer @ 0 do
    ?model-ready
    m-t0
    src dst pos0 seq i op-transformer-block
    m-prof-blk-us i cells + m-t+
    dst seq i on-layer-done
    src dst to src to dst
  loop

  \ Step 3: Final RMSNorm across all tokens using output_norm.weight
  ?model-ready
  tb-d-model @ { dm }
  m-tid-outnorm @ brain-tensor-data drop { w-outn }
  m-t0
  seq 0 do
    src i dm * 4 * +  w-outn  m-final-norm i dm * 4 * +  dm  tb-eps f@ op-rmsnorm
  loop
  m-prof-norm-us m-t+ ;

\ Execute complete model and compute vocabulary logits ONLY for the final position (seq - 1).
\ logits-f32 must have at least `model-vocab-size * 4` bytes.
: model-forward-last ( tok-ids logits-f32 pos0 seq -- )
  ?model-ready
  m-busy @ 0<> if 2drop 2drop s" model: reentrant forward call rejected" exception throw then
  { tids logits pos0 seq }
  1 m-busy !
  tids pos0 seq ['] (model-forward-hidden) catch ?dup if
    0 m-busy ! throw
  then
  m-t0
  m-final-norm seq 1- tb-d-model @ * 4 * +  logits  ['] op-lm-head catch ?dup if
    0 m-busy ! throw
  then
  m-prof-lmh-us m-t+
  0 m-busy ! ;

\ Execute complete model and compute vocabulary logits for ALL positions (0 .. seq - 1).
\ logits-f32 must have at least `seq * model-vocab-size * 4` bytes.
: model-forward-all ( tok-ids logits-f32 pos0 seq -- )
  ?model-ready
  m-busy @ 0<> if 2drop 2drop s" model: reentrant forward call rejected" exception throw then
  { tids logits pos0 seq }
  1 m-busy !
  tids pos0 seq ['] (model-forward-hidden) catch ?dup if
    0 m-busy ! throw
  then
  tb-d-model @ { dm }
  m-vocab-size @ 4 * { vbytes }
  m-t0
  seq 0 do
    m-final-norm i dm * 4 * +  logits i vbytes * +  ['] op-lm-head catch ?dup if
      0 m-busy ! throw
    then
  loop
  m-prof-lmh-us m-t+
  0 m-busy ! ;

\ Simple Forth argmax over contiguous FP32 logits
: logits-argmax ( logits-f32 n -- best-idx )
  { buf n }
  n 1 < if s" logits-argmax: n must be >= 1" exception throw then
  0 { best }
  buf sf@ { F: bval }
  n 1 ?do
    buf i 4 * + sf@ fdup bval f> if
      to bval  i to best
    else
      fdrop
    then
  loop
  best ;

\ Print top-k candidate token IDs, FP32 logits, and raw GGUF vocabulary pieces (k <= 16)
Create topk-ids 16 cells allot

: topk-seen? ( idx count -- flag )
  0 ?do
    dup topk-ids i cells + @ = if drop true unloop exit then
  loop
  drop false ;

: logits-print-topk ( logits-f32 vocab k -- )
  { buf nv k }
  k 16 min { kk }
  kk 0 ?do
    -1 { best }
    -1e30 { F: bval }
    nv 0 do
      buf i 4 * + sf@ fdup bval f> if
        i j topk-seen? 0= if
          to bval  i to best
        else
          fdrop
        then
      else
        fdrop
      then
    loop
    best topk-ids i cells + !
    ."   rank " i 1+ 2 .r ." : id=" best 5 .r
    ."  logit=" bval f.
    ."  raw_piece=[" best model-token-piece type ." ]" cr
  loop ;

\ Default native policy for the tested Apple target, expressed only as an
\ optional load of the existing native module. Portable core is the default when
\ FORTHBRAIN_PORTABLE_CORE=1, fb-config=1 (explicit portable), FORTHBRAIN_LIBDIR
\ is unset, or any required native dylib is absent under FORTHBRAIN_LIBDIR.
Create mf-libpath-buf 1024 allot
: model-portable-forced? ( -- flag )
  s" FORTHBRAIN_PORTABLE_CORE" getenv dup 0= if 2drop false exit then
  s" 1" str= ;
: model-explicit-portable? ( -- flag )
  s" fb-config" find-name ?dup if name>interpret execute @ 1 = else false then ;
: model-libdir-set? ( -- flag )
  s" FORTHBRAIN_LIBDIR" getenv dup 0= if 2drop false exit then
  2drop true ;
\ Check whether <FORTHBRAIN_LIBDIR>/<name> exists on disk.
\   Data stack:  ( name-a name-u -- flag )
\   FP stack:    ( -- )
: model-lib-present? ( name-a name-u -- flag )
  { na nu | la lu }
  s" FORTHBRAIN_LIBDIR" getenv to lu to la
  lu 0= if false exit then
  lu nu + 2 + 1024 > if false exit then
  la mf-libpath-buf lu move
  [char] / mf-libpath-buf lu + c!
  na mf-libpath-buf lu 1+ + nu move
  mf-libpath-buf lu 1+ nu + file-status nip 0= ;
: model-native-libs-present? ( -- flag )
  model-libdir-set? 0= if false exit then
  s" libforthneon.dylib"        model-lib-present? 0= if false exit then
  s" libforth_q4q8.dylib"       model-lib-present? 0= if false exit then
  s" libforth_gemv_q4q8.dylib"  model-lib-present? 0= if false exit then
  s" libforth_q8_0.dylib"       model-lib-present? 0= if false exit then
  s" libforth_q4_1.dylib"       model-lib-present? 0= if false exit then
  s" libforth_quantize.dylib"   model-lib-present? 0= if false exit then
  s" libforth_attn_cached.dylib" model-lib-present? ;
model-portable-forced? 0= model-explicit-portable? 0= and model-native-libs-present? and [IF]
require model-native.fs
1 native-backend-active !
model-use-native
[THEN]
