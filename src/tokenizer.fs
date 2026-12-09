\ FORTHBrain Experiment 007B — Pure-Forth SmolLM2 (GPT-2/SmolLM) BPE Tokenizer & Decoder
\
\ Reads `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`,
\ and special token IDs directly from the open read-only mmap'd GGUF Brain (zero string copies).
\
\ Supports:
\   - Exact SmolLM2 tokenizer (`tokenizer.ggml.model = "gpt2"`, `tokenizer.ggml.pre = "smollm"`).
\   - Explicitly rejects unsupported tokenizer families.
\   - Exact two-pass pre-tokenizer: Pass 1 `\p{N}` + Pass 2 GPT-2 state machine.
\   - Exact special-token partitioning (`parse-special?`) and BOS/EOS control (`add-special?`).
\   - Complete-sequence decoding & streaming incremental UTF-8 decoding (handling split multi-byte chars).
\   - Minimal SmolLM2 chat template formatter.

[defined] brain-open? [IF] [ELSE] require brain.fs [THEN]
require unicode-cats.fs
require progress.fs

1048576 constant TOK-HT-SIZE     \ supports Qwen35 248k vocab/merges with low load factor
1048575 constant TOK-HT-MASK
4096   constant TOK-PT-INIT-CAP  \ initial pre-tokenizer scratch capacity (bytes/cps)
1048576 constant TOK-MAX-INPUT   \ max input UTF-8 bytes per tok-encode call (1 MiB)
4096   constant TOK-MAX-WORD     \ max byte-encoded symbols in a single pre-token word
64     constant TOK-MAX-SPECIAL  \ max special/control tokens

Variable tok-ready         0 tok-ready !
Variable tok-bound-map     0 tok-bound-map !
Variable tok-bound-gen     0 tok-bound-gen !
Variable tok-n-vocab       0 tok-n-vocab !
Variable tok-n-merges      0 tok-n-merges !
Variable tok-bos-id       -1 tok-bos-id !
Variable tok-eos-id       -1 tok-eos-id !
Variable tok-unk-id       -1 tok-unk-id !
Variable tok-pad-id       -1 tok-pad-id !
Variable tok-add-bos       0 tok-add-bos !
Variable tok-add-eos       0 tok-add-eos !
Variable tok-n-special     0 tok-n-special !
Variable tok-pre-mode      0 tok-pre-mode !   \ 0=smollm 1=qwen35
Variable tok-eog-extra1   -1 tok-eog-extra1 !  \ model-specific EOG ids beyond eos (-1 = none)
Variable tok-eog-extra2   -1 tok-eog-extra2 !
Variable tok-mem-bytes     0 tok-mem-bytes !
Variable tok-init-us       0 tok-init-us !

\ Dynamically allocated index tables (pointing directly into mmap'd Brain strings)
0 Value tok-str-addr       \ [vocab] cell: mmap pointer to raw token string
0 Value tok-str-len        \ [vocab] cell: byte length
0 Value tok-type-arr       \ [vocab] 4B int32: GGUF token_type (1=normal, 3=control)
0 Value tok-vocab-ht       \ [TOK-HT-SIZE] 4B uint32: (tid + 1), 0=empty
0 Value tok-mrg-addr       \ [merges] cell: mmap pointer to "left right" string
0 Value tok-mrg-len        \ [merges] cell: byte length
0 Value tok-mrg-ht         \ [TOK-HT-SIZE] 4B uint32: (rank + 1), 0=empty

\ Special token table used for parse-special matching: GGUF control (3) and
\ user-defined (4) tokens, matching pinned llama.cpp's special-token cache.
Create tok-sp-id   TOK-MAX-SPECIAL cells allot
Create tok-sp-addr TOK-MAX-SPECIAL cells allot
Create tok-sp-len  TOK-MAX-SPECIAL cells allot

\ GPT-2 byte <-> UTF-8 tables (computed in pure Forth on tok-init)
Create gpt2-b2u-len 256 allot
Create gpt2-b2u-b0  256 allot
Create gpt2-b2u-b1  256 allot
Create gpt2-u2b     324 cells allot

\ Scratch buffers for pre-tokenization and BPE merging (allocated in tok-init,
\ pre-tokenizer span arrays grow on demand up to TOK-MAX-INPUT)
Variable tok-pt-cap 0 tok-pt-cap !
0 Value pt-cp      \ [tok-pt-cap] 4B uint32 codepoints
0 Value pt-off     \ [tok-pt-cap] 4B uint32 start byte offset
0 Value pt-end     \ [tok-pt-cap] 4B uint32 end byte offset
0 Value pt-fl      \ [tok-pt-cap] 1B flags
0 Value bpe-buf    \ [TOK-MAX-WORD * 2] raw GPT-2 UTF-8 bytes of one word
0 Value sym-off    \ [TOK-MAX-WORD] 4B uint32
0 Value sym-len    \ [TOK-MAX-WORD] 4B uint32
0 Value sym-prev   \ [TOK-MAX-WORD] 4B int32
0 Value sym-next   \ [TOK-MAX-WORD] 4B int32

: tok-grab ( n -- addr ) dup tok-mem-bytes +! allocate throw ;
: tok-free-one ( addr -- ) ?dup if free throw then ;

: tok-pt-free ( -- )
  pt-cp  tok-free-one  0 to pt-cp
  pt-off tok-free-one  0 to pt-off
  pt-end tok-free-one  0 to pt-end
  pt-fl  tok-free-one  0 to pt-fl
  tok-pt-cap @ 13 * negate tok-mem-bytes +!
  0 tok-pt-cap ! ;

\ Grow pre-tokenizer scratch arrays fail-safely up to TOK-MAX-INPUT bytes/cps.
\ Preserves existing buffers and tok-mem-bytes on error.
\   Data stack:  ( need -- )
\   FP stack:    ( -- )
: tok-pt-ensure ( need -- )
  dup 0<= if drop exit then
  dup TOK-MAX-INPUT > if drop s" tok: input exceeds TOK-MAX-INPUT" exception throw then
  dup tok-pt-cap @ <= if drop exit then
  { need | oldcap newcap ncp noff nend nfl }
  tok-pt-cap @ to oldcap
  oldcap 0= if TOK-PT-INIT-CAP else oldcap 2* then to newcap
  begin newcap need < while newcap 2* to newcap repeat
  newcap TOK-MAX-INPUT > if TOK-MAX-INPUT to newcap then
  newcap 4 * allocate throw to ncp
  newcap 4 * allocate ?dup if nip ncp free drop throw then to noff
  newcap 4 * allocate ?dup if nip noff free drop ncp free drop throw then to nend
  newcap     allocate ?dup if nip nend free drop noff free drop ncp free drop throw then to nfl
  oldcap 0> if
    pt-cp  ncp  oldcap 4 * move  pt-cp  free drop
    pt-off noff oldcap 4 * move  pt-off free drop
    pt-end nend oldcap 4 * move  pt-end free drop
    pt-fl  nfl  oldcap     move  pt-fl  free drop
  then
  ncp to pt-cp  noff to pt-off  nend to pt-end  nfl to pt-fl
  newcap oldcap - 13 * tok-mem-bytes +!
  newcap tok-pt-cap ! ;

: tok-map-end ( -- addr ) brain-map-addr @ brain-map-size @ + ;
: tok-string-in-map? ( addr len -- flag )
  { a u }
  a brain-map-addr @ u>=
  a u + tok-map-end u<= and
  a u + a u>= and ;
: tok-check-id ( id -- )
  dup 0< if drop exit then
  dup tok-n-vocab @ u>= if s" tok: token id out of range" exception throw then
  drop ;

: ?tok-ready ( -- )
  ?brain-open
  tok-ready @ 0= if s" tok: call tok-init before using tokenizer" exception throw then
  tok-bound-map @ brain-map-addr @ <>  tok-bound-gen @ brain-gen-id @ <> or if
    s" tok: Brain instance changed; call tok-init again" exception throw
  then ;

\ FNV-1a 64-bit hash helpers
$cbf29ce484222325 constant FNV-OFFSET
$100000001b3      constant FNV-PRIME

: fnv1a-step ( h byte -- h' ) xor FNV-PRIME * ;

: fnv1a-mem ( h addr len -- h' )
  0 ?do
    dup i + c@ rot swap fnv1a-step swap
  loop drop ;

: fnv1a-str ( addr len -- h )
  FNV-OFFSET -rot fnv1a-mem ;

: fnv1a-pair ( la lu ra ru -- h )
  { la lu ra ru }
  FNV-OFFSET la lu fnv1a-mem
  32 fnv1a-step
  ra ru fnv1a-mem ;

\ Build exact GPT-2 byte-to-UTF-8 and inverse codepoint-to-byte tables
: tok-build-gpt2-tables ( -- )
  324 0 do -1 gpt2-u2b i cells + ! loop
  256 0 do 0 gpt2-b2u-len i + c! loop
  \ Printable direct ranges: 0x21..0x7E, 0xA1..0xAC, 0xAE..0xFF
  256 { next-cp }
  256 0 do
    i $21 >= i $7e <= and
    i $a1 >= i $ac <= and or
    i $ae >= i $ff <= and or if
      i
    else
      next-cp dup 1+ to next-cp
    then
    { cp }
    i gpt2-u2b cp cells + !
    cp $80 < if
      1 gpt2-b2u-len i + c!
      cp gpt2-b2u-b0 i + c!
      0  gpt2-b2u-b1 i + c!
    else
      2 gpt2-b2u-len i + c!
      $c0 cp 6 rshift or gpt2-b2u-b0 i + c!
      $80 cp $3f and  or gpt2-b2u-b1 i + c!
    then
  loop ;

\ Vocab hash table insert & lookup (zero copy)
: tok-vocab-ht-put ( tid -- )
  { tid }
  tok-str-addr tid cells + @  tok-str-len tid cells + @  fnv1a-str TOK-HT-MASK and { slot }
  begin
    tok-vocab-ht slot 4 * + l@ 0<>
  while
    slot 1+ TOK-HT-MASK and to slot
  repeat
  tid 1+ tok-vocab-ht slot 4 * + l! ;

: tok-find-piece ( addr len -- tid | -1 )
  { sa su }
  sa su fnv1a-str TOK-HT-MASK and { slot }
  begin
    tok-vocab-ht slot 4 * + l@ dup 0<>
  while
    1- { tid }
    tok-str-len tid cells + @ su = if
      tok-str-addr tid cells + @ su sa su str= if
        tid exit
      then
    then
    slot 1+ TOK-HT-MASK and to slot
  repeat
  drop -1 ;

\ Merge hash table insert & lookup (keyed by "left right" mmap string)
: tok-mrg-ht-put ( rank -- )
  { rk }
  tok-mrg-addr rk cells + @  tok-mrg-len rk cells + @  fnv1a-str TOK-HT-MASK and { slot }
  begin
    tok-mrg-ht slot 4 * + l@ 0<>
  while
    slot 1+ TOK-HT-MASK and to slot
  repeat
  rk 1+ tok-mrg-ht slot 4 * + l! ;

: tok-find-merge ( la lu ra ru -- rank | -1 )
  { la lu ra ru }
  lu 1+ ru + { tot }
  la lu ra ru fnv1a-pair TOK-HT-MASK and { slot }
  begin
    tok-mrg-ht slot 4 * + l@ dup 0<>
  while
    1- { rk }
    tok-mrg-len rk cells + @ tot = if
      tok-mrg-addr rk cells + @ { ma }
      ma lu + c@ 32 = if
        ma lu la lu str= if
          ma lu 1+ + ru ra ru str= if
            rk exit
          then
        then
      then
    then
    slot 1+ TOK-HT-MASK and to slot
  repeat
  drop -1 ;

: tok-free ( -- )
  tok-str-addr tok-free-one  0 to tok-str-addr
  tok-str-len  tok-free-one  0 to tok-str-len
  tok-type-arr tok-free-one  0 to tok-type-arr
  tok-vocab-ht tok-free-one  0 to tok-vocab-ht
  tok-mrg-addr tok-free-one  0 to tok-mrg-addr
  tok-mrg-len  tok-free-one  0 to tok-mrg-len
  tok-mrg-ht   tok-free-one  0 to tok-mrg-ht
  tok-pt-free
  bpe-buf      tok-free-one  0 to bpe-buf
  sym-off      tok-free-one  0 to sym-off
  sym-len      tok-free-one  0 to sym-len
  sym-prev     tok-free-one  0 to sym-prev
  sym-next     tok-free-one  0 to sym-next
  0 tok-mem-bytes !  0 tok-ready !  0 tok-bound-map ! ;

Create tok-path-buf 1024 allot
Variable tok-base-depth 0 tok-base-depth !
: tok-abs-path ( a u -- a u )
  { a u }
  tok-path-buf 1024 get-dir { n }
  n u + 2 + 1024 > if s" tok: path too long" exception throw then
  [char] / tok-path-buf n + c!
  a tok-path-buf n 1+ + u move
  tok-path-buf n 1+ u + ;

Defer tok-encode-raw-span-mode
: tok-encode-raw-span ( addr len -- ) tok-encode-raw-span-mode ;
: tok-use-pretok ( a u -- )
  find-name ?dup if name>interpret is tok-encode-raw-span-mode
  else s" tok: pre-tokenizer implementation missing" exception throw then ;

: tok-init ( -- )
  ?brain-open
  tok-ready @ if tok-free then
  utime drop { t0 }

  \ Verify exact supported tokenizer configuration (gpt2 + smollm)
  s" tokenizer.ggml.model" brain-kv-find dup 0< if drop s" tok: missing tokenizer.ggml.model" exception throw then
  brain-kv-str s" gpt2" str= 0= if s" tok: unsupported tokenizer.ggml.model (expected gpt2)" exception throw then
  s" tokenizer.ggml.pre" brain-kv-find dup 0< if drop s" tok: missing tokenizer.ggml.pre" exception throw then
  brain-kv-str { pa pu }
  pa pu s" smollm" str= if
    0 tok-pre-mode !
    s" tok-encode-raw-span-smollm" tok-use-pretok
  else
    pa pu s" qwen35" str= if
      1 tok-pre-mode !
      s" tok-encode-raw-span-qwen35" find-name 0= if
        depth tok-base-depth !
        s" src/tokenizer-qwen35.fs" tok-abs-path included
        begin depth tok-base-depth @ > while drop repeat
      then
      s" tok-encode-raw-span-qwen35" tok-use-pretok
    else
      s" tok: unsupported tokenizer.ggml.pre (expected smollm or qwen35)" exception throw
    then
  then

  s" tokenizer.ggml.bos_token_id" brain-kv-find dup 0>= if brain-kv-u32 else drop -1 then tok-bos-id !
  s" tokenizer.ggml.eos_token_id" brain-kv-find dup 0>= if brain-kv-u32 else drop -1 then tok-eos-id !
  s" tokenizer.ggml.unknown_token_id" brain-kv-find dup 0>= if brain-kv-u32 else drop -1 then tok-unk-id !
  s" tokenizer.ggml.padding_token_id" brain-kv-find dup 0>= if brain-kv-u32 else drop -1 then tok-pad-id !
  s" tokenizer.ggml.add_bos_token" brain-kv-find dup 0>= if brain-kv-bool if 1 else 0 then else drop 0 then tok-add-bos !
  s" tokenizer.ggml.add_eos_token" brain-kv-find dup 0>= if brain-kv-bool if 1 else 0 then else drop 0 then tok-add-eos !

  0 tok-mem-bytes !
  tok-build-gpt2-tables

  \ Scan tokenizer.ggml.tokens once in O(vocab) directly from mmap
  s" tokenizer.ggml.tokens" brain-kv-find dup 0< if drop s" tok: missing tokenizer.ggml.tokens" exception throw then
  dup brain-kv-arr-type GGUF-T-STRING <> if drop s" tok: tokenizer.ggml.tokens must be a string array" exception throw then
  dup brain-kv-arr-len { nv }
  nv 0= if drop s" tok: tokenizer.ggml.tokens is empty" exception throw then
  nv tok-n-vocab !
  tok-bos-id @ tok-check-id
  tok-eos-id @ tok-check-id
  tok-unk-id @ tok-check-id
  tok-pad-id @ tok-check-id
  nv cells tok-grab to tok-str-addr
  nv cells tok-grab to tok-str-len
  nv 4 *   tok-grab to tok-type-arr
  TOK-HT-SIZE 4 * tok-grab to tok-vocab-ht
  tok-vocab-ht TOK-HT-SIZE 4 * 0 fill

  ?kv-idx KV-DATA-ADDR + @ { ptr }
  nv 0 do
    ptr @ { slen }
    ptr 8 + slen tok-string-in-map? 0= if
      s" tok: token string extends beyond mapped file" exception throw
    then
    ptr 8 + tok-str-addr i cells + !
    slen    tok-str-len  i cells + !
    i tok-vocab-ht-put
    ptr 8 + slen + to ptr
  loop

  \ Load token_type array (int32) and extract parse-special tokens
  \ (GGUF type 3 = control, type 4 = user-defined; llama.cpp matches both).
  0 tok-n-special !
  -1 tok-eog-extra1 !  -1 tok-eog-extra2 !
  s" tokenizer.ggml.token_type" brain-kv-find dup 0>= if
    dup brain-kv-arr-type GGUF-T-INT32 <> if drop s" tok: token_type must be an int32 array" exception throw then
    dup brain-kv-arr-len nv <> if drop s" tok: token_type length mismatch" exception throw then
    ?kv-idx KV-DATA-ADDR + @ { tptr }
    tptr tok-type-arr nv 4 * move
    nv 0 do
      tok-type-arr i 4 * + sl@ dup 3 = swap 4 = or if
        tok-n-special @ TOK-MAX-SPECIAL < if
          tok-n-special @ { si }
          i tok-sp-id si cells + !
          tok-str-addr i cells + @ tok-sp-addr si cells + !
          tok-str-len  i cells + @ tok-sp-len  si cells + !
          1 tok-n-special +!
          \ qwen35 EOG set from pinned llama.cpp fe14cad5 (llama-vocab.cpp):
          \ the eos metadata token plus the literal end markers below.
          tok-pre-mode @ 1 = if
            tok-sp-addr si cells + @ tok-sp-len si cells + @ s" <|im_end|>" str= if
              i tok-eog-extra1 !
            then
            tok-sp-addr si cells + @ tok-sp-len si cells + @ s" <|endoftext|>" str= if
              i tok-eog-extra2 !
            then
          then
        then
      then
    loop
  else
    drop
    nv 0 do 1 tok-type-arr i 4 * + l! loop
  then

  \ Scan tokenizer.ggml.merges once in O(merges) directly from mmap
  s" tokenizer.ggml.merges" brain-kv-find dup 0< if drop s" tok: missing tokenizer.ggml.merges" exception throw then
  dup brain-kv-arr-type GGUF-T-STRING <> if drop s" tok: tokenizer.ggml.merges must be a string array" exception throw then
  dup brain-kv-arr-len { nm }
  nm tok-n-merges !
  nm cells tok-grab to tok-mrg-addr
  nm cells tok-grab to tok-mrg-len
  TOK-HT-SIZE 4 * tok-grab to tok-mrg-ht
  tok-mrg-ht TOK-HT-SIZE 4 * 0 fill

  ?kv-idx KV-DATA-ADDR + @ to ptr
  nm 0 do
    ptr @ { mlen }
    ptr 8 + mlen tok-string-in-map? 0= if
      s" tok: merge string extends beyond mapped file" exception throw
    then
    ptr 8 + tok-mrg-addr i cells + !
    mlen    tok-mrg-len  i cells + !
    i tok-mrg-ht-put
    ptr 8 + mlen + to ptr
  loop

  \ Allocate pre-tokenizer & BPE scratch buffers
  TOK-PT-INIT-CAP tok-pt-ensure
  TOK-MAX-WORD 2 *  tok-grab to bpe-buf
  TOK-MAX-WORD 4 *  tok-grab to sym-off
  TOK-MAX-WORD 4 *  tok-grab to sym-len
  TOK-MAX-WORD 4 *  tok-grab to sym-prev
  TOK-MAX-WORD 4 *  tok-grab to sym-next

  brain-map-addr @ tok-bound-map !
  brain-gen-id   @ tok-bound-gen !
  1 tok-ready !
  utime drop t0 - tok-init-us ! ;

\ Introspection & EOG predicate (verified against pinned llama.cpp: SmolLM2 0,2,4;
\ qwen35 <|im_end|> and <|endoftext|> plus tokenizer.ggml.eos_token_id)
: tok-vocab-size ( -- u ) tok-n-vocab @ ;
: tok-piece ( tid -- c-addr u )
  ?tok-ready
  dup 0< over tok-n-vocab @ >= or if drop s" tok: token id out of range" exception throw then
  dup tok-str-addr swap cells + @
  swap tok-str-len swap cells + @ ;
: tok-mem-usage  ( -- u ) tok-mem-bytes @ ;
\ Control tokens (GGUF type 3) are suppressed by the decoder unless
\ render-special? is set. User-defined tokens (type 4, e.g.  thinking) are ordinary
\ text in pinned llama.cpp and decode through the GPT-2 byte table below.
: tok-is-special? ( tid -- flag )
  ?tok-ready
  dup 0< over tok-n-vocab @ >= or if drop false exit then
  tok-type-arr swap 4 * + sl@ 3 = ;

: tok-eog? ( tid -- flag )
  { tid }
  tid tok-eos-id @ = if true exit then
  tid tok-eog-extra1 @ = if true exit then
  tid tok-eog-extra2 @ = if true exit then
  tok-pre-mode @ 0= if tid 0= tid 4 = or else false then ;

\ ---------------------------------------------------------------------------
\ BPE merge engine on one raw UTF-8 pre-token word
\ ---------------------------------------------------------------------------
Variable enc-out-buf
Variable enc-out-max
Variable enc-out-cnt

: enc-emit ( tid -- )
  enc-out-cnt @ enc-out-max @ >= if drop s" tok: output token buffer overflow" exception throw then
  enc-out-buf @ enc-out-cnt @ cells + !
  1 enc-out-cnt +! ;

: tok-bpe-word ( addr len -- )
  { wa wu }
  wu 0<= if exit then
  wu TOK-MAX-WORD > if s" tok: pre-token word exceeds TOK-MAX-WORD" exception throw then
  \ GPT-2 byte-encode raw UTF-8 bytes into bpe-buf and create initial symbol list
  0 { boff }
  0 { nsym }
  wu 0 do
    wa i + c@ { b }
    gpt2-b2u-len b + c@ { clen }
    boff sym-off nsym 4 * + l!
    clen sym-len nsym 4 * + l!
    nsym 1- sym-prev nsym 4 * + l!
    nsym 1+ sym-next nsym 4 * + l!
    gpt2-b2u-b0 b + c@ bpe-buf boff + c!
    clen 2 = if gpt2-b2u-b1 b + c@ bpe-buf boff 1+ + c! then
    boff clen + to boff
    nsym 1+ to nsym
  loop
  -1 sym-next nsym 1- 4 * + l!

  \ Iteratively merge best-rank adjacent pair (leftmost tie-break via strict <)
  begin
    $7fffffff { best-rk }
    -1 { best-i }
    0 { cur }
    begin cur 0>= while
      sym-next cur 4 * + sl@ { nxt }
      nxt 0>= if
        bpe-buf sym-off cur 4 * + l@ +  sym-len cur 4 * + l@
        bpe-buf sym-off nxt 4 * + l@ +  sym-len nxt 4 * + l@
        tok-find-merge { rk }
        rk 0>= rk best-rk < and if
          rk to best-rk
          cur to best-i
        then
      then
      nxt to cur
    repeat
    best-i 0>=
  while
    sym-next best-i 4 * + sl@ { r }
    sym-len best-i 4 * + l@ sym-len r 4 * + l@ + sym-len best-i 4 * + l!
    0 sym-len r 4 * + l!
    sym-next r 4 * + sl@ { rnxt }
    rnxt sym-next best-i 4 * + l!
    rnxt 0>= if best-i sym-prev rnxt 4 * + l! then
  repeat

  \ Emit final vocabulary token IDs (with single-byte fallback if unseen)
  0 { c2 }
  begin c2 0>= while
    bpe-buf sym-off c2 4 * + l@ +  sym-len c2 4 * + l@ { sa su }
    sa su tok-find-piece dup 0>= if
      enc-emit
    else
      drop
      \ Byte fallback: emit each individual GPT-2 encoded char
      sa { bp }
      sa su + { be }
      begin bp be < while
        bp be utf8-decode nip { bn }
        bp bn bp - tok-find-piece dup 0< if drop tok-unk-id @ then enc-emit
        bn to bp
      repeat
    then
    sym-next c2 4 * + sl@ to c2
  repeat ;

\ ---------------------------------------------------------------------------
\ Exact SmolLM2 two-pass pre-tokenizer (Pass 1: \p{N}, Pass 2: GPT-2 state machine)
\ ---------------------------------------------------------------------------
: pt-get-cp ( pos s1 -- cp ) 2dup < if drop pt-cp swap 4 * + l@ else 2drop -1 then ;
: pt-get-fl ( pos s1 -- fl ) 2dup < if drop pt-fl swap + c@ else 2drop 0 then ;

: pt-emit-range ( base p0 p1 -- )
  { base p0 p1 }
  p0 p1 >= if exit then
  base pt-off p0 4 * + l@ +
  pt-end p1 1- 4 * + l@ pt-off p0 4 * + l@ -
  tok-bpe-word ;

: pt-non-ws-let-num? ( fl -- flag )
  dup 0= if drop false exit then
  UC-WS UC-LET or UC-NUM or and 0= ;

\ Pass 2: exact GPT-2 custom splitter on codepoint range [s0, s1)
: tok-pretok-gpt2-span ( base s0 s1 -- )
  { base s0 s1 }
  s0 { pos }
  begin pos s1 < while
    pos s1 pt-get-cp { cp }
    pos s1 pt-get-fl { fl }

    \ 1. English contractions: 's | 't | 'm | 'd | 're | 've | 'll
    cp [char] ' = pos 1+ s1 < and if
      pos 1+ s1 pt-get-cp { c1 }
      c1 [char] s = c1 [char] t = or c1 [char] m = or c1 [char] d = or if
        base pos pos 2 + pt-emit-range
        pos 2 + to pos
        true
      else
        pos 2 + s1 < if
          pos 2 + s1 pt-get-cp { c2 }
          c1 [char] r = c2 [char] e = and
          c1 [char] v = c2 [char] e = and or
          c1 [char] l = c2 [char] l = and or if
            base pos pos 3 + pt-emit-range
            pos 3 + to pos
            true
          else false then
        else false then
      then
    else false then

    0= if
      cp 32 = if pos 1+ s1 pt-get-fl else fl then { fl2 }
      \ 2. <space>?\p{L}+
      fl2 UC-LET and 0<> if
        pos { p0 }
        cp 32 = if pos 1+ to pos then
        begin pos s1 pt-get-fl UC-LET and 0<> while pos 1+ to pos repeat
        base p0 pos pt-emit-range
      else
        \ 3. <space>?\p{N}+
        fl2 UC-NUM and 0<> if
          pos { p0 }
          cp 32 = if pos 1+ to pos then
          begin pos s1 pt-get-fl UC-NUM and 0<> while pos 1+ to pos repeat
          base p0 pos pt-emit-range
        else
          \ 4. <space>?[^\s\p{L}\p{N}]+ (defined codepoints)
          fl2 pt-non-ws-let-num? if
            pos { p0 }
            cp 32 = if pos 1+ to pos then
            begin pos s1 pt-get-fl pt-non-ws-let-num? while pos 1+ to pos repeat
            base p0 pos pt-emit-range
          else
            \ 5. \s+(?!\S) | \s+
            0 { nws }
            begin pos nws + s1 pt-get-fl UC-WS and 0<> while nws 1+ to nws repeat
            nws 1 > pos nws + s1 < and if
              base pos pos nws + 1- pt-emit-range
              pos nws + 1- to pos
            else
              nws 0> if
                base pos pos nws + pt-emit-range
                pos nws + to pos
              else
                \ Unassigned/undefined codepoint fallback: emit 1 cp to guarantee progress
                base pos pos 1+ pt-emit-range
                pos 1+ to pos
              then
            then
          then
        then
      then
    then
  repeat ;

\ Encode one raw text span (no special tokens inside): Pass 1 (\p{N}) -> Pass 2 (GPT-2)
: tok-encode-raw-span-smollm ( addr len -- )
  { base len }
  len 0<= if exit then
  len tok-pt-ensure
  \ Decode UTF-8 codepoints and classify
  0 { ncp }
  base { p }
  base len + { e }
  begin p e < while
    p base - pt-off ncp 4 * + l!
    p e utf8-decode { cp pn }
    cp pt-cp ncp 4 * + l!
    cp ucp-flags pt-fl ncp + c!
    pn base - pt-end ncp 4 * + l!
    pn to p
    ncp 1+ to ncp
  repeat
  \ Pass 1: isolate every \p{N} codepoint as a 1-codepoint span, running Pass 2 on each piece
  0 { run-s }
  ncp 0 do
    pt-fl i + c@ UC-NUM and 0<> if
      run-s i < if base run-s i tok-pretok-gpt2-span then
      base i i 1+ tok-pretok-gpt2-span
      i 1+ to run-s
    then
  loop
  run-s ncp < if base run-s ncp tok-pretok-gpt2-span then ;

\ Check if any parse-special token starts at addr within rem bytes; returns ( tid mlen | -1 0 )
: tok-match-special-at ( addr rem -- tid mlen | -1 0 )
  { a rem }
  rem 0<= if -1 0 exit then
  a c@ [char] < <> if -1 0 exit then
  -1 { btid }
  0  { blen }
  tok-n-special @ 0 ?do
    tok-sp-len i cells + @ { sl }
    sl rem <= sl blen > and if
      tok-sp-addr i cells + @ sl a sl str= if
        tok-sp-id i cells + @ to btid
        sl to blen
      then
    then
  loop
  btid blen ;

\ Public encoder:
\   ( txt-addr txt-len out-ids max-ids parse-special? add-special? -- n-toks )


: tok-encode ( txt-a txt-u out-ids max-ids parse-sp? add-sp? -- n-toks )
  ?tok-ready
  { ta tu out maxid parse-sp add-sp }
  tu 0< if s" tok: negative input length" exception throw then
  tu TOK-MAX-INPUT > if s" tok: input exceeds TOK-MAX-INPUT" exception throw then
  out enc-out-buf !  maxid enc-out-max !  0 enc-out-cnt !

  PROGRESS-TOKENIZE 0 tu progress

  add-sp tok-add-bos @ and if tok-bos-id @ enc-emit then

  parse-sp if
    0 { seg-s }
    0 { p }
    begin p tu < while
      ta p + tu p - tok-match-special-at { stid slen }
      stid 0>= if
        seg-s p < if ta seg-s + p seg-s - tok-encode-raw-span then
        stid enc-emit
        p slen + dup to p to seg-s
      else
        p 1+ to p
      then
      p 255 and 0= if PROGRESS-TOKENIZE p tu progress then
    repeat
    seg-s tu < if ta seg-s + tu seg-s - tok-encode-raw-span then
  else
    ta tu tok-encode-raw-span
  then

  add-sp tok-add-eos @ and if tok-eos-id @ enc-emit then
  PROGRESS-TOKENIZE tu tu progress
  enc-out-cnt @ ;

\ ---------------------------------------------------------------------------
\ Exact Token-to-Bytes Decoder & Incremental Streaming UTF-8 Decoder
\ ---------------------------------------------------------------------------

\ Decode a single token ID into raw bytes in dst[0..max-len-1].
: tok-decode-piece-bytes ( tid dst max-len render-special? -- nbytes )
  ?tok-ready
  { tid dst maxl ren-sp }
  tid 0< tid tok-n-vocab @ >= or if s" tok: token id out of range" exception throw then
  tok-str-addr tid cells + @ { sa }
  tok-str-len  tid cells + @ { su }
  tid tok-is-special? if
    ren-sp 0= if 0 exit then
    su maxl > if s" tok: decode buffer overflow" exception throw then
    sa dst su move
    su exit
  then
  \ Normal GPT-2 token: inverse-map each UTF-8 codepoint via gpt2-u2b -> raw byte
  0 { nout }
  sa { p }
  sa su + { e }
  begin p e < while
    p e utf8-decode { cp pn }
    nout maxl >= if s" tok: decode buffer overflow" exception throw then
    cp 0>= cp 324 < and if
      gpt2-u2b cp cells + @ dup 0>= if
        dst nout + c!
        nout 1+ to nout
      else drop then
    then
    pn to p
  repeat
  nout ;

\ Decode complete token ID sequence into contiguous UTF-8 bytes
: tok-decode ( ids-addr n-ids dst max-len render-special? -- nbytes )
  ?tok-ready
  { ids n dst maxl ren-sp }
  0 { tot }
  n 0 ?do
    ids i cells + @ dst tot + maxl tot - ren-sp tok-decode-piece-bytes
    tot + to tot
  loop
  tot ;

\ Streaming incremental UTF-8 decoder (buffers incomplete 1..3 byte UTF-8 prefixes across tokens)
Defer tok-emit-fn ( addr len -- )
' type is tok-emit-fn

Create tok-st-pend 8 allot
Variable tok-st-plen 0 tok-st-plen !
Create tok-st-tmp  512 allot
Create tok-fffd    $ef c, $bf c, $bd c,

: tok-stream-reset ( -- ) 0 tok-st-plen ! ;

\ Classify expected UTF-8 sequence length from leading byte (1..4, or 0 if invalid lead byte)
: utf8-lead-len ( b0 -- n )
  dup $80 < if drop 1 exit then
  dup $c2 >= over $df <= and if drop 2 exit then
  dup $e0 >= over $ef <= and if drop 3 exit then
  dup $f0 >= swap $f4 <= and if 4 else 0 then ;

\ Validate complete UTF-8 sequence of length n (2..4) at addr
: utf8-valid-seq? ( addr n -- flag )
  { a n }
  n 1 = if a c@ $80 < exit then
  a c@ { b0 }
  a 1+ c@ { b1 }
  b1 $c0 and $80 <> if false exit then
  n 2 = if b0 $c2 >= b0 $df <= and exit then
  a 2 + c@ { b2 }
  b2 $c0 and $80 <> if false exit then
  n 3 = if
    b0 $e0 = b1 $a0 < and if false exit then
    b0 $ed = b1 $a0 >= and if false exit then
    true exit
  then
  a 3 + c@ { b3 }
  b3 $c0 and $80 <> if false exit then
  b0 $f0 = b1 $90 < and if false exit then
  b0 $f4 = b1 $90 >= and if false exit then
  true ;

: tok-stream-emit-fffd ( -- ) tok-fffd 3 tok-emit-fn ;

: tok-stream-feed-byte ( byte -- )
  tok-st-pend tok-st-plen @ + c!
  1 tok-st-plen +!
  begin tok-st-plen @ 0> while
    tok-st-pend c@ utf8-lead-len { need }
    need 0= if
      \ Invalid leading byte -> emit U+FFFD and shift left by 1
      tok-stream-emit-fffd
      tok-st-plen @ 1- { rem }
      rem 0> if tok-st-pend 1+ tok-st-pend rem move then
      rem tok-st-plen !
    else
      tok-st-plen @ need < if
        \ Check that existing continuation bytes are valid ($80..$BF); if not, drop invalid prefix!
        true { ok }
        tok-st-plen @ 1 ?do
          tok-st-pend i + c@ $c0 and $80 <> if false to ok then
        loop
        \ Also reject early invalid 2nd byte for $E0/$ED/$F0/$F4
        ok tok-st-plen @ 2 >= and if
          tok-st-pend c@ { b0 } tok-st-pend 1+ c@ { b1 }
          b0 $e0 = b1 $a0 < and  b0 $ed = b1 $a0 >= and or
          b0 $f0 = b1 $90 < and or  b0 $f4 = b1 $90 >= and or if false to ok then
        then
        ok if exit then
        tok-stream-emit-fffd
        tok-st-plen @ 1- { rem }
        rem 0> if tok-st-pend 1+ tok-st-pend rem move then
        rem tok-st-plen !
      else
        tok-st-pend need utf8-valid-seq? if
          tok-st-pend need tok-emit-fn
          tok-st-plen @ need - { rem }
          rem 0> if tok-st-pend need + tok-st-pend rem move then
          rem tok-st-plen !
        else
          tok-stream-emit-fffd
          tok-st-plen @ 1- { rem }
          rem 0> if tok-st-pend 1+ tok-st-pend rem move then
          rem tok-st-plen !
        then
      then
    then
  repeat ;

: tok-stream-push ( tid render-special? -- )
  tok-st-tmp 512 rot tok-decode-piece-bytes { nb }
  nb 0 ?do
    tok-st-tmp i + c@ tok-stream-feed-byte
  loop ;

: tok-stream-flush ( -- )
  \ Explicit flush preserves the historical replacement-character contract for
  \ an incomplete tail (used by direct tokenizer diagnostics/tests).
  tok-st-plen @ 0> if
    tok-stream-emit-fffd
    0 tok-st-plen !
  then ;

: tok-stream-finish ( -- )
  \ Generation termination: the pending bytes are a truncated but otherwise
  \ valid UTF-8 prefix, not an invalid byte. Drop that partial character instead
  \ of displaying U+FFFD after an emoji/multilingual character cut by the token
  \ limit. Token IDs and the model sequence are unaffected.
  0 tok-st-plen ! ;

\ ---------------------------------------------------------------------------
\ Minimal SmolLM2-Specific Chat Template Formatter
\ Matches verified `tokenizer.chat_template` in SmolLM2-135M-Instruct-Q4_0.gguf:
\   <|im_start|>system\n<sys><|im_end|>\n<|im_start|>user\n<user><|im_end|>\n[<|im_start|>assistant\n]
\ ---------------------------------------------------------------------------
: smollm2-default-system ( -- c-addr u )
  s" You are a helpful AI assistant named SmolLM, trained by Hugging Face" ;

Variable chat-dst
Variable chat-max
Variable chat-len

: chat-put ( addr len -- )
  dup chat-len @ + chat-max @ > if 2drop s" chat: output buffer overflow" exception throw then
  chat-dst @ chat-len @ + swap dup chat-len +! move ;

: chat-put-nl ( -- )
  chat-len @ 1+ chat-max @ > if s" chat: output buffer overflow" exception throw then
  10 chat-dst @ chat-len @ + c!
  1 chat-len +! ;

: chat-put-turn ( role-a role-u content-a content-u -- )
  { ra ru ca cu }
  s" <|im_start|>" chat-put  ra ru chat-put  chat-put-nl
  ca cu chat-put  s" <|im_end|>" chat-put  chat-put-nl ;

: chat-format-smollm2 ( sys-a sys-u user-a user-u add-gen? dst max-len -- out-len )
  { sa su ua uu addg dst maxl }
  dst chat-dst !  maxl chat-max !  0 chat-len !
  su 0= if smollm2-default-system to su to sa then
  s" system" sa su chat-put-turn
  s" user"   ua uu chat-put-turn
  addg if s" <|im_start|>assistant" chat-put chat-put-nl then
  chat-len @ ;
