s" model-use-portable" find-name 0= [IF]
\ FORTHBrain 009A.1 — Portable model operation configuration.
\ No native bindings, libcc, or parallel pool are required here.
require interactive-gemv.fs
[defined] op-matvec-q8_0 [IF] [ELSE] require quantize.fs [THEN]

: model-use-portable ( -- )
  ?matvec-quiescent
  ['] gemv-q4-q8-scalar       is matvec-q4-q8
  ['] gemv-q4_1-q8_1-scalar     is op-matvec-q4_1
  ['] gemv-q8_0-q8_0-scalar     is op-matvec-q8_0
  ['] quantize-f32>q8_0-scalar  is op-quant-q8_0
  ['] quantize-f32>q8_1-scalar  is op-quant-q8_1 ;

[THEN]
