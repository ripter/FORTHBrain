\ Experiment 009I.1 — target-shaped allocation accounting and release.
\
\ Allocates only small explicit context capacities (128 and 512 tokens); larger
\ capacities are calculated, not allocated. No transformer layer is executed.

require ../src/qwen35-model.fs

: target-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;

: ptr-zero? ( addr -- flag ) 0= ;

: report ( cap -- )
  { cap }
  cap q35m-alloc
  ." CAP_" cap 0 .r ." _MEM=" q35m-mem-bytes .
  ." CAP_" cap 0 .r ." _ALLOC=" q35m-alloc-bytes .
  ." CAP_" cap 0 .r ." _KV=" q35-kv-mem-bytes .
  ." CAP_" cap 0 .r ." _RECSTATE=" q35r-mem-bytes .
  ." CAP_" cap 0 .r ." _FSCRATCH=" q35m-block-scratch-bytes .
  ." CAP_" cap 0 .r ." _RSCRATCH=" q35m-recurrent-scratch-bytes .
  ." CAP_" cap 0 .r ." _STATE=" q35m-state-bytes .
  ." CAP_" cap 0 .r ." _LEGACY_SCRATCH=" q35m-scratch-bytes .
  ." CAP_" cap 0 .r ." _READY=" q35m-ready @ .
  ." CAP_" cap 0 .r ." _VALID=" q35m-valid? .
  cr
  ." CAP_" cap 0 .r ." _Q8LEN=" q35-b-q8-len @ .
  ." Q8REQ_17408=" 17408 q35-q8-scratch-bytes .
  ." CAP_" cap 0 .r ." _TOKENS=" q35m-toks 0<> .
  ." CAP_" cap 0 .r ." _X=" q35m-x 0<> .
  ." CAP_" cap 0 .r ." _Y=" q35m-y 0<> .
  cr
  q35m-free
  ." CAP_" cap 0 .r ." _READY_AFTER_FREE=" q35m-ready @ .
  ." CAP_" cap 0 .r ." _X_ZERO=" q35m-x ptr-zero? .
  ." CAP_" cap 0 .r ." _Y_ZERO=" q35m-y ptr-zero? .
  ." CAP_" cap 0 .r ." _FSCRATCH_ZERO=" q35-b-xnorm ptr-zero? .
  ." CAP_" cap 0 .r ." _RSCRATCH_ZERO=" q35r-b-xnorm ptr-zero? .
  ." CAP_" cap 0 .r ." _KV_ZERO=" q35-k-base ptr-zero? .
  ." CAP_" cap 0 .r ." _REC_ZERO=" q35r-rec-base ptr-zero? .
  cr ;

target-path brain-open
q35m-validate-target-27b
q35m-init
." TRUNK=" q35-n-layer @ . ." NFULL=" q35-n-full @ . ." NLINEAR=" q35r-n-linear @ . cr
." KV_PER_POSITION=" q35-n-full @ 2 * q35-n-kv @ q35-hd @ * * 4 * . cr
128 report
512 report
." ALLOCATION_DONE=1" cr
brain-close bye
