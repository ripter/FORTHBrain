\ bisect the 011th comparison sequence: FP16 08b_attn_q nw=1 after an nw=8 run
require ../../../forthbrain.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-common.fs
require ../../../src/arm64/bind-r002-strict.fs
: mark ( -- ) outfile-id flush-file drop ;
s" apple-arm64" backend-load drop
8 forthbrain-parallel-r002-strict
." P1 pool8" cr
Variable w-buf  Variable x-buf  Variable y-buf
Variable yA-buf  Variable yB-buf
4096 1024 2 * * allocate throw w-buf !
1024 4 * allocate throw x-buf !
4096 4 * allocate throw y-buf !
4096 4 * allocate throw yA-buf !
4096 4 * allocate throw yB-buf !
$12345678 r002p-seed
w-buf @ 4096 1024 r002e-fill-w-u16-finite
x-buf @ 1024 fill-x-f32
y-buf @ 4096 4 * 0 fill  yA-buf @ 4096 4 * 0 fill  yB-buf @ 4096 4 * 0 fill
." P2 filled" cr
forthbrain-use-native
." P3 incumbent-single" cr
w-buf @ x-buf @ yA-buf @ 4096 1024 action-of op-matvec-f16 execute
." P4 incumbent-run" cr
forthbrain-use-r002-strict
." P5 candidate-single" cr
w-buf @ x-buf @ yB-buf @ 4096 1024 action-of op-matvec-f16 execute
." P6 candidate-run" cr
yA-buf @ yB-buf @ 4096 4 * bytes-differ .
." P7 parity-done" cr
action-of op-matvec-f16 >name dup 0= if ." NONAME" cr bye then name>string type cr
." P8 name-type-done" cr
forthbrain-use-native
." P9 incumbent-again" cr
w-buf @ x-buf @ y-buf @ 4096 1024 action-of op-matvec-f16 execute
." P10 incumbent-run2" cr
." DONE" cr bye