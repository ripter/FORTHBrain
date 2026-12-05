\ FORTHBrain 009I.4R.2 — independent R4 check, model side.
\
\ `partition-align4` delegates to `partition-uniform` whenever M < 4*nw, and the
\ 009I.4R.1 compatibility token records worker count 0 for align4. This probe
\ reports whether any 2-D weight matrix of a validated model can reach that
\ fallback window for any supported worker count (1..MAX-WORKERS).
\
\ Only matrices with M > 64 are partitioned at all: the pool GEMV/GEMM wrappers
\ run the kernel directly for M <= 64.

require ../../forthbrain.fs
require ../../src/model-native.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;

Variable two-d         0 two-d !
Variable in-window     0 in-window !
Variable small-m       0 small-m !
Variable min-m         0 min-m !
Variable min-m-name    0 min-m-name !

: reset-counters ( -- )
  0 two-d !  0 in-window !  0 small-m !  0 min-m ! ;

: scan-model ( -- )
  reset-counters
  brain-n-tensors 0 ?do
    i brain-tensor-ndims 2 = if
      1 two-d +!
      i 1 brain-tensor-ne { m }
      i 0 brain-tensor-ne { k }
      min-m @ 0= m min-m @ < or if
        m min-m !
        i brain-tensor-name min-m-name !
      then
      m 64 <= if 1 small-m +! then
      m 64 > m 4 MAX-WORKERS * < and if
        1 in-window +!
        ."   WINDOW name=" i brain-tensor-name type
        ."  type=" i brain-tensor-type-name type
        ."  M=" m . ."  K=" k . cr
      then
      m 64 <= m 0 > and if
        ."   UNPARTITIONED name=" i brain-tensor-name type
        ."  type=" i brain-tensor-type-name type
        ."  M=" m . ."  K=" k . cr
      then
    then
  loop ;

: report ( a n -- )
  { a n }
  a n brain-open
  ." MODEL=" a n type cr
  scan-model
  ." TWO_D_TENSORS=" two-d @ .
  ."  MIN_M=" min-m @ .
  ."  MIN_M_NAME=" min-m-name @ if min-m-name @ type else s" -" type then
  ."  M_LE_64=" small-m @ .
  ."  PARTITION_FALLBACK_WINDOW_COUNT=" in-window @ . cr
  brain-close ;

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" report
s" ../localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" report
s" ../localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" report
." 009I4R2_R4_MODEL_WINDOW_DONE" cr
bye
