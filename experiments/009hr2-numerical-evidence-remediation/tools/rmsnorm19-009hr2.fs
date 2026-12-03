\ Experiment 009HR.2 — 19-position RMSNorm/native numerical comparison driver.
\ Requires qwen35-model, so FORTHBRAIN_LIBDIR controls native Q8/FP16 loading.
\ FB_RMSNORM = "ggml" selects the two-node GGML-matched norm; otherwise portable.
\ FB_OUT is the logits output path (19 rows of vocab F32).

require ../../../src/qwen35-model.fs

Create ids 19 cells allot
248045 ids 0 cells + !  846 ids 1 cells + !  198 ids 2 cells + !  12675 ids 3 cells + !
248046 ids 4 cells + !  198 ids 5 cells + !  248045 ids 6 cells + !  74455 ids 7 cells + !
198 ids 8 cells + !  248068 ids 9 cells + !  271 ids 10 cells + !  248069 ids 11 cells + !
271 ids 12 cells + !  9419 ids 13 cells + !  0 ids 14 cells + !  2500 ids 15 cells + !
628 ids 16 cells + !  353 ids 17 cells + !  1438 ids 18 cells + !
Variable ofd

: select-rms ( -- )
  s" FB_RMSNORM" getenv dup 0= if 2drop exit then
  2dup s" ggml" compare 0= if 2drop q35m-use-rmsnorm-ggml else 2drop q35m-use-rmsnorm-portable then ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" brain-open
q35m-init
32 q35m-alloc
q35m-vocab 4 * allocate throw Constant lbuf
: dump-file ( -- )
  s" FB_OUT" getenv dup 0= if 2drop s" /tmp/rms19-009hr2.bin" then
  w/o create-file throw ofd !
  q35m-reset
  19 0 do
    ids i cells + @ lbuf q35m-step
    lbuf q35m-vocab 4 * ofd @ write-file throw
  loop
  ofd @ close-file throw ;
select-rms
dump-file
q35m-free brain-close
." RMS19_009HR2_DONE" cr
bye
