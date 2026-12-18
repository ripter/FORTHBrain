\ FORTHBrain Experiment 007B — Pure-Forth Reproducible Token Selection & Sampling
\
\ Exposes replaceable deferred operation:
\   Defer op-select-token ( logits-f32 vocab -- tok-id )
\
\ Built-in selection strategies:
\   - sample-greedy : deterministic argmax (skips non-finite; lowest-ID tie-break)
\   - sample-prob   : temperature scaling + top-k + top-p (nucleus) sampling
\                     with reproducible xoshiro256** PRNG (seeded via splitmix64)
\
\ Also exposes diagnostic inspection (`samp-last-ncand`, `samp-last-ids`, `samp-last-probs`)
\ and replaceable `Defer rng-uniform` for deterministic fixed-variate unit testing.

\ ---------------------------------------------------------------------------
\ Reproducible 64-bit PRNG: splitmix64 seeder + xoshiro256** generator
\ ---------------------------------------------------------------------------
Create rng-s 4 cells allot

: splitmix64-next ( x -- x' z )
  $9e3779b97f4a7c15 + dup
  dup 30 rshift xor $bf58476d1ce4e5b9 *
  dup 27 rshift xor $94d049bb133111eb *
  dup 31 rshift xor ;

: sampler-seed ( u64 -- )
  splitmix64-next rng-s            !
  splitmix64-next rng-s 1 cells +  !
  splitmix64-next rng-s 2 cells +  !
  splitmix64-next rng-s 3 cells +  !
  drop ;

$07B5EED000000001 sampler-seed

: rotl64 ( x k -- x' )
  2dup lshift -rot 64 swap - rshift or ;

: rng-u64 ( -- u64 )
  rng-s 1 cells + @ 5 * 7 rotl64 9 * { result }
  rng-s 1 cells + @ 17 lshift { t }
  rng-s 2 cells + @ rng-s 0 cells + @ xor rng-s 2 cells + !
  rng-s 3 cells + @ rng-s 1 cells + @ xor rng-s 3 cells + !
  rng-s 1 cells + @ rng-s 2 cells + @ xor rng-s 1 cells + !
  rng-s 0 cells + @ rng-s 3 cells + @ xor rng-s 0 cells + !
  rng-s 2 cells + @ t xor rng-s 2 cells + !
  rng-s 3 cells + @ 45 rotl64 rng-s 3 cells + !
  result ;

\ Uniform IEEE binary64 in [0.0, 1.0): (u64 >> 11) * 2^-53
: rng-f64 ( -- ) ( F: -- u )
  rng-u64 11 rshift s>f 9007199254740992e f/ ;

Defer rng-uniform ( -- ) ( F: -- u )
' rng-f64 is rng-uniform

\ ---------------------------------------------------------------------------
\ Finite float predicate (handles IEEE NaN and +-Inf cleanly in binary64)
\ ---------------------------------------------------------------------------
: f-finite? ( F: r -- ) ( -- flag )
  fdup fdup f= if
    fabs 1e300 f<
  else
    fdrop false
  then ;

\ ---------------------------------------------------------------------------
\ A. Greedy Selection (deterministic argmax, lowest-ID tie-break, skips NaN/Inf)
\ ---------------------------------------------------------------------------
: sample-greedy ( logits-f32 vocab -- tok-id )
  { buf nv }
  nv 1 < if s" sampler: vocab must be >= 1" exception throw then
  -1 { best }
  0e { F: bval }
  nv 0 do
    buf i 4 * + sf@ fdup f-finite? if
      best 0< if
        to bval  i to best
      else
        fdup bval f> if
          to bval  i to best
        else
          fdrop
        then
      then
    else
      fdrop
    then
  loop
  best 0< if s" sampler: no finite logits" exception throw then
  best ;

\ ---------------------------------------------------------------------------
\ B/C/D. Temperature + Top-k + Top-p (Nucleus) Sampling
\ ---------------------------------------------------------------------------
FVariable samp-temp   0.8e  samp-temp  f!
Variable  samp-top-k  40    samp-top-k !
FVariable samp-top-p  0.95e samp-top-p f!

Variable samp-cap         0 samp-cap !
Variable samp-last-ncand  0 samp-last-ncand !
0 Value  samp-ids         \ [cap] cell: candidate token IDs
0 Value  samp-vals        \ [cap] 8B float64: candidate raw logits
0 Value  samp-probs       \ [cap] 8B float64: normalized probabilities

: sampler-free ( -- )
  samp-ids   ?dup if free throw then  0 to samp-ids
  samp-vals  ?dup if free throw then  0 to samp-vals
  samp-probs ?dup if free throw then  0 to samp-probs
  0 samp-cap !  0 samp-last-ncand ! ;

: sampler-allocate ( n -- ) ( F: -- )
  dup cells   allocate throw to samp-ids
  dup 8 *     allocate throw to samp-vals
      8 *     allocate throw to samp-probs ;

\ Each successful pointer belongs to sampler-free, even before publication.
: sampler-ensure-cap { n -- } ( F: -- )
  n samp-cap @ <= if exit then
  sampler-free
  n ['] sampler-allocate catch ?dup if
    { errc } drop sampler-free errc throw
  then
  n samp-cap ! ;

\ Candidate comparison for descending sort: returns true if a is WORSE than b
\ (a.val < b.val, OR a.val == b.val AND a.id > b.id) — for max-heap building descending array
: cand-worse? ( i j -- flag )
  { i j }
  samp-vals i 8 * + df@  samp-vals j 8 * + df@ { F: vj F: vi }
  vi vj f< if true exit then
  vi vj f> if false exit then
  samp-ids i cells + @  samp-ids j cells + @ > ;

: cand-swap ( i j -- )
  { i j }
  samp-ids i cells + @  samp-ids j cells + @
  samp-ids i cells + !  samp-ids j cells + !
  samp-vals i 8 * + df@  samp-vals j 8 * + df@
  samp-vals i 8 * + df!  samp-vals j 8 * + df! ;

\ Sift-down for a min-heap (with respect to "better", i.e. worst element at root 0!)
\ Putting the WORST element at root 0 lets heapsort pop worst to end -> descending order!
: cand-sift-down ( root end -- )
  { r e }
  begin
    r 2 * 1+ { lc }
    lc e <
  while
    r { worst }
    lc worst cand-worse? if lc to worst then
    lc 1+ dup e < if
      dup worst cand-worse? if to worst else drop then
    else drop then
    worst r = if exit then
    r worst cand-swap
    worst to r
  repeat ;

: cand-sort-desc ( n -- )
  { n }
  n 2 < if exit then
  n 1 rshift 1- { start }
  begin start 0>= while
    start n cand-sift-down
    start 1- to start
  repeat
  n 1- { endi }
  begin endi 0> while
    0 endi cand-swap
    0 endi cand-sift-down
    endi 1- to endi
  repeat ;

\ Fast top-k extraction into samp-ids/samp-vals[0..k-1] sorted descending (lowest-ID tie-break)
: extract-topk-small ( buf nv k -- ncand )
  { buf nv k }
  0 { cnt }
  nv 0 do
    buf i 4 * + sf@ fdup f-finite? if
      { F: v }
      cnt k < if
        \ Insert maintaining descending order (val desc, id asc)
        cnt { pos }
        begin
          pos 0> if
            v samp-vals pos 1- 8 * + df@ f>
          else false then
        while
          samp-ids  pos 1- cells + @  samp-ids  pos cells + !
          samp-vals pos 1- 8 * + df@  samp-vals pos 8 * + df!
          pos 1- to pos
        repeat
        i samp-ids  pos cells + !
        v samp-vals pos 8 * + df!
        cnt 1+ to cnt
      else
        \ Strictly better than current worst (lowest-ID tie-break: earlier IDs already win!)
        v samp-vals k 1- 8 * + df@ f> if
          k 1- { pos }
          begin
            pos 0> if
              v samp-vals pos 1- 8 * + df@ f>
            else false then
          while
            samp-ids  pos 1- cells + @  samp-ids  pos cells + !
            samp-vals pos 1- 8 * + df@  samp-vals pos 8 * + df!
            pos 1- to pos
          repeat
          i samp-ids  pos cells + !
          v samp-vals pos 8 * + df!
        then
      then
    else
      fdrop
    then
  loop
  cnt ;

: sample-prob ( logits-f32 vocab -- tok-id )
  { buf nv }
  nv 1 < if s" sampler: vocab must be >= 1" exception throw then
  samp-temp f@ fdup f-finite? 0= if fdrop s" sampler: non-finite temperature" exception throw then
  fdup f0< if fdrop s" sampler: negative temperature" exception throw then
  { F: temp }
  samp-top-k @ { topk }
  topk 0< if s" sampler: negative top-k" exception throw then
  samp-top-p f@ fdup f-finite? 0= if fdrop s" sampler: non-finite top-p" exception throw then
  fdup 0e f<=  fdup 1e f>  or if fdrop s" sampler: top-p must be in (0, 1]" exception throw then
  { F: topp }

  \ Zero temperature or top-k = 1 -> exact greedy selection
  temp f0= topk 1 = or if
    1 sampler-ensure-cap
    buf nv sample-greedy dup samp-ids !
    dup buf swap 4 * + sf@ samp-vals df!
    1e samp-probs df!
    1 samp-last-ncand !
    exit
  then

  \ Collect candidates sorted descending (val desc, id asc)
  0 { nc }
  topk 0> topk 256 <= and topk nv < and if
    topk sampler-ensure-cap
    buf nv topk extract-topk-small to nc
  else
    nv sampler-ensure-cap
    nv 0 do
      buf i 4 * + sf@ fdup f-finite? if
        i samp-ids nc cells + !
        samp-vals nc 8 * + df!
        nc 1+ to nc
      else
        fdrop
      then
    loop
    nc cand-sort-desc
    topk 0> topk nc < and if topk to nc then
  then

  nc 0= if s" sampler: no finite logits" exception throw then

  \ Numerically stable temperature-scaled softmax in binary64
  samp-vals df@ { F: maxv }
  0e { F: total }
  nc 0 do
    samp-vals i 8 * + df@ maxv f- temp f/ fexp
    fdup samp-probs i 8 * + df!
    total f+ to total
  loop
  1e total f/ { F: inv }
  nc 0 do
    samp-probs i 8 * + dup df@ inv f* df!
  loop

  \ Top-p (nucleus) filtering + renormalization (always keep >= 1 candidate)
  nc { keep }
  topp 1e f< if
    0e { F: cum }
    nc 0 do
      cum samp-probs i 8 * + df@ f+ to cum
      cum topp f>= if
        i 1+ to keep
        leave
      then
    loop
    0e { F: nsum }
    keep 0 do nsum samp-probs i 8 * + df@ f+ to nsum loop
    1e nsum f/ { F: ninv }
    keep 0 do
      samp-probs i 8 * + dup df@ ninv f* df!
    loop
  then
  keep samp-last-ncand !

  \ Draw uniform variate u in [0, 1) and sample from cumulative distribution
  rng-uniform { F: u }
  0e { F: acc }
  keep 0 do
    acc samp-probs i 8 * + df@ f+ to acc
    u acc f< if
      samp-ids i cells + @ unloop exit
    then
  loop
  samp-ids keep 1- cells + @ ;

\ ---------------------------------------------------------------------------
\ Replaceable deferred token selection boundary + restoration stack
\ ---------------------------------------------------------------------------
Defer op-select-token ( logits-f32 vocab -- tok-id )
' sample-greedy is op-select-token

16 constant SAMP-STACK-MAX
Create samp-stack SAMP-STACK-MAX cells allot
Variable samp-sp 0 samp-sp !

: sampler-current ( -- xt ) action-of op-select-token ;

: sampler-use ( xt -- )
  dup 0= if drop s" sampler: null execution token" exception throw then
  samp-sp @ SAMP-STACK-MAX >= if drop s" sampler: restore stack full" exception throw then
  sampler-current samp-stack samp-sp @ cells + !
  1 samp-sp +!
  is op-select-token ;

: sampler-restore ( -- )
  samp-sp @ 0> if
    -1 samp-sp +!
    samp-stack samp-sp @ cells + @ is op-select-token
  else
    ['] sample-greedy is op-select-token
  then ;

: sampler-reset ( -- )
  0 samp-sp !
  ['] sample-greedy is op-select-token ;

: sampler-use-greedy ( -- )
  ['] sample-greedy is op-select-token ;

: sampler-use-prob ( top-k -- ) ( F: temp top-p -- )
  samp-top-p f!  samp-temp f!  samp-top-k !
  ['] sample-prob is op-select-token ;

: sampler-info ( -- )
  ."   op-select-token -> " sampler-current >name ?dup if name>string type else ." <unnamed>" then
  ."  (temp=" samp-temp f@ f. ." top_k=" samp-top-k @ 0 .r ."  top_p=" samp-top-p f@ f. ." )" cr ;
