\ FORTHBrain R002.E — oracle-gate repeatability diagnostic.
\
\ Investigates the R002.V/R002.B observation that the R002.P oracle gate for
\ `bf16.portable` (reference) versus `bf16.fused2` (candidate) reported 18/19 in
\ the archived evidence (one `nw=8` case with bytes_differ=3, maxabs=0.0037) and
\ 19/19 in a fresh run of the same commit.
\
\ This tool repeats ONE identical case — real-attn-q, M=4096, K=1024, the
\ archived harness's own deterministic fill (seed $12345678) — and reports, per
\ repetition, FNV-1a hashes of four buffers plus the byte-difference counts
\ between them:
\   ref_serial   bf16.portable, direct execution (nw=1)
\   ref_pooled   bf16.portable through pool-gemv-rowbytes at nw=8
\   cand_serial  bf16.fused2, direct execution (nw=1)
\   cand_pooled  bf16.fused2 through pool-gemv-rowbytes at nw=8
\
\ The comparison pairs separate the possible causes:
\   d_refserial_refpooled     variation attributable to pooling the reference
\   d_candserial_candpooled   variation attributable to pooling the candidate
\   d_refpooled_candpooled    the archived oracle comparison
\   d_refserial_candpooled    comparison against a deterministic serial reference
\   d_refserial_candserial    serial reference versus serial candidate
\
\ Inputs are re-seeded and re-filled for every repetition, so input
\ initialization is held constant by construction; the pool is destroyed and
\ re-created per repetition, as in the archived harness.

require r002e-common.fs

4096 constant PM   1024 constant PK
0 Value pw    \ weights (u16, M x K)
0 Value px    \ activations (f32, K)
0 Value prs   \ reference, serial
0 Value prp   \ reference, pooled
0 Value pcs   \ candidate, serial
0 Value pcp   \ candidate, pooled

: alloc-buffers ( -- )
  PM PK 2 * * allocate throw to pw
  PK 4 *     allocate throw to px
  PM 4 *     allocate throw to prs
  PM 4 *     allocate throw to prp
  PM 4 *     allocate throw to pcs
  PM 4 *     allocate throw to pcp ;

: fnv1a ( addr n -- h )
  { a n | h }
  $CBF29CE484222325 to h
  n 0 ?do
    h a i + c@ xor to h
    h $100000001B3 * to h
  loop
  h ;

: fill-inputs ( -- )
  $12345678 r002p-seed
  pw PM PK r002e-fill-w-u16-finite
  px PK fill-x-f32 ;

: zero-outputs ( -- )
  prs PM 4 * 0 fill  prp PM 4 * 0 fill
  pcs PM 4 * 0 fill  pcp PM 4 * 0 fill ;

\ Report the first differing element indices (and their rows) for one pair.
: first-diffs ( a b n -- )
  { a b n | shown }
  0 to shown
  n 4 / 0 ?do
    a i 4 * + sf@  b i 4 * + sf@ f<> if
      shown 8 < if
        ." [idx=" i . ." row=" i PM / . ." ref=" a i 4 * + sf@ f.
        ." cand=" b i 4 * + sf@ f. ." ]"
      then
      1 to shown
    then
  loop
  ." n_differing_elements=" shown . cr mark ;

: one-rep ( n -- )
  { n }
  fill-inputs
  zero-outputs
  pw px prs PM PK gemv-bf16-f32
  pw px pcs PM PK gemv-bf16-f32-forth-fused2
  8 pool-init
  pw px prp PM PK PK 2 * ['] gemv-bf16-f32                pool-gemv-rowbytes
  pw px pcp PM PK PK 2 * ['] gemv-bf16-f32-forth-fused2   pool-gemv-rowbytes
  pool-destroy
  ." R002E REPEAT rep=" n .
  ."  h_ref_serial=" prs PM 4 * fnv1a u.
  ."  h_ref_pooled=" prp PM 4 * fnv1a u.
  ."  h_cand_serial=" pcs PM 4 * fnv1a u.
  ."  h_cand_pooled=" pcp PM 4 * fnv1a u.
  ."  d_refserial_refpooled=" prs prp PM 4 * bytes-differ .
  ."  d_candserial_candpooled=" pcs pcp PM 4 * bytes-differ .
  ."  d_refpooled_candpooled=" prp pcp PM 4 * bytes-differ .
  ."  d_refserial_candpooled=" prs pcp PM 4 * bytes-differ .
  ."  d_refserial_candserial=" prs pcs PM 4 * bytes-differ . cr mark
  prp pcp PM 4 * bytes-differ 0 > if
    ." R002E REPEAT_DIFFS rep=" n . cr
    prp pcp PM 4 * first-diffs
  then ;

: run-diagnostic ( -- )
  alloc-buffers
  ." R002E REPEAT_BEGIN case=real-attn-q M=4096 K=1024 nw=8 reps=20" cr mark
  20 0 ?do i one-rep loop
  ." R002E REPEAT_END" cr mark ;

run-diagnostic
bye
