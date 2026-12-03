\ Experiment 009HR.1 — Q8 activation-scratch sizing arithmetic.

require ../src/qwen35-block.fs

: show ( max -- )
  { max }
  ." SCRATCH_" max . ." =" max q35-q8-scratch-bytes . cr ;

: try-scratch ( max -- )
  ['] q35-q8-scratch-bytes catch ." INVALID_EXC=" . cr ;

1 show
2 show
31 show
32 show
33 show
1024 show
3584 show
4096 show
5120 show
6144 show
10240 show
17408 show
0 try-scratch
-1 try-scratch
." SCRATCH_DONE" cr
bye
