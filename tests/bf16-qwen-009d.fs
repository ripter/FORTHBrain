\ 009D — BF16 conversion and real Qwen tensor execution checks.
require ../src/bf16.fs
require ../src/brain.fs

Create row 5120 4 * allot
Create xbuf 5120 4 * allot
Create ybuf 16 4 * allot
Create conv 16 4 * allot
Create round 16 2 * allot
Create outpath 512 allot
Variable outlen

: outfile ( a u -- a u )
  { a u }
  s" FB_OUT" getenv { da du }
  du u + 2 + 512 > if s" bf16: output path too long" exception throw then
  da outpath du move
  [char] / outpath du + c!
  a outpath du 1+ + u move
  outpath du 1+ u + ;
: save ( a n name-a name-u -- )
  { a n na nu }
  na nu outfile w/o create-file throw { fd }
  a n fd write-file throw
  fd close-file throw ;
: fill-x ( -- )
  5120 0 ?do
    i 17 mod s>f 8e f- 0.125e f*
    xbuf i 4 * + sf!
  loop ;
: conv-check ( -- )
  $0000 bf16>f32 conv 0 4 * + sf!
  $8000 bf16>f32 conv 1 4 * + sf!
  $3f80 bf16>f32 conv 2 4 * + sf!
  $bf80 bf16>f32 conv 3 4 * + sf!
  $0001 bf16>f32 conv 4 4 * + sf!
  $007f bf16>f32 conv 5 4 * + sf!
  $0080 bf16>f32 conv 6 4 * + sf!
  $7f80 bf16>f32 conv 7 4 * + sf!
  $ff80 bf16>f32 conv 8 4 * + sf!
  $7fc0 bf16>f32 conv 9 4 * + sf!
  conv 10 4 * s" bf16-conv.bin" save
  1e f>bf16 round 0 2 * + w!
  -0e f>bf16 round 1 2 * + w!
  $3f80 bf16>f32 f>bf16 round 2 2 * + w!
  1e-40 f>bf16 round 3 2 * + w!
  1e-38 f>bf16 round 4 2 * + w!
  3.38953139e38 f>bf16 round 5 2 * + w!
  3.38953140e38 f>bf16 round 6 2 * + w!
  -1e f>bf16 round 7 2 * + w!
  1e 0e f/ f>bf16 round 8 2 * + w!
  -1e 0e f/ f>bf16 round 9 2 * + w!
  0e 0e f/ f>bf16 round 10 2 * + w!
  round 11 2 * s" bf16-round.bin" save ;
: run ( -- )
  s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" brain-open
  conv-check
  fill-x
  s" output.weight" brain-tensor-find { tid }
  tid brain-tensor-data drop { W }
  W row 5120 bf16-row>f32
  row 5120 4 * s" bf16-row.bin" save
  W xbuf 5120 dot-bf16-f32 ybuf sf!
  ybuf 4 s" bf16-dot.bin" save
  W xbuf ybuf 8 5120 gemv-bf16-f32
  ybuf 8 4 * s" bf16-gemv.bin" save
  brain-close
  ." BF16_QWEN_OK" cr ;
run
bye
