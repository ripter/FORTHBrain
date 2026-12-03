\ Experiment 009I.1 — exact 27B profile and text-trunk/MTP separation probe.
\
\ Metadata/tensor-directory only until q35m-alloc; no transformer layer runs.

require ../src/qwen35-model.fs

: target-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;

: flag ( f -- n ) if 1 else 0 then ;

target-path brain-open
." PROFILE=" q35m-target-27b-profile? . cr
q35m-validate-target-27b
." PROFILE_VALIDATED=1" cr
q35m-init
." TRUNK=" q35-n-layer @ . cr
." ALL=" q35-n-layer-all @ . cr
." NEXTN=" q35-n-nextn @ . cr
." NFULL=" q35-n-full @ . cr
." NLINEAR=" q35r-n-linear @ . cr
." LAYERS_ACCESSOR=" q35m-layers . cr
." MTP_TENSORS=" s" blk.64." q35m-count-prefix . cr
." FULL0=" 3 q35-full? flag . cr
." FULL1=" 63 q35-full? flag . cr
." REC62=" 62 q35-full? flag . cr
." S_K=" q35r-s-k @ . ." N_K=" q35r-n-k @ . ." N_V=" q35r-n-v @ . cr
." KEY_DIM=" q35r-key-dim @ . ." VALUE_DIM=" q35r-value-dim @ . ." CONV_DIM=" q35r-conv-dim @ . ." KERNEL=" q35r-kernel @ . cr
." Q8_FFN_DOWN_SCRATCH=" 17408 q35-q8-scratch-bytes . cr

\ The MTP block must be rejected by the execution guards, not merely omitted by
\ the trunk loop. Allocate one small state so the guard, not readiness, is what
\ rejects the call.
1 q35m-alloc
create xbuf 5120 cells allot
create ybuf 5120 cells allot
xbuf ybuf 64 64 ' q35-block-token catch ." MTP_FULL_EXC=" . cr
xbuf ybuf 64 64 ' q35r-block-token catch ." MTP_REC_EXC=" . cr
q35m-free
." PROFILE_DONE=1" cr
brain-close bye
