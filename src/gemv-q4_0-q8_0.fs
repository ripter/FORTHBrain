\ FORTHBrain Experiment 003 — Forth Matrix-Vector Multiplication (Q4_0 x Q8_0 -> FP32)
\
\ Interface for all words:
\   ( W x y M K -- )
\     W : contiguous M x (K/32) block_q4_0 weight matrix (18 bytes/block, row-major)
\     x : contiguous (K/32) block_q8_0 shared activation vector (34 bytes/block)
\     y : contiguous M-element IEEE binary32 (float) output vector (4 bytes/elem)
\     M : number of rows (M >= 0, arbitrary)
\     K : logical elements per row (K >= 0, K % 32 == 0)
\
\ Memory remains owned by caller. y must not alias W or x.
\ M = 0 performs no writes; K = 0 writes +0.0f to y[0..M-1].

require q4_0-q8_0.fs
require arm64/bind-q4_0-q8_0.fs

\ Portable scalar Forth GEMV using portable dot-q4-q8 (FP64 accumulation -> FP32 output).
s" gemv-q4-q8-scalar" find-name 0= [IF]
: gemv-q4-q8-scalar ( W x y M K -- )
  dup 5 rshift 18 * { W x y M K row-bytes }
  M 0 ?do
    W x K dot-q4-q8
    y sf!
    W row-bytes + to W
    y 4 + to y
  loop ;
[THEN]

\ Optimized ordinary Forth GEMV using dot-q4-q8-opt (FP64 accumulation -> FP32 output).
: gemv-q4-q8-opt ( W x y M K -- )
  dup 5 rshift 18 * { W x y M K row-bytes }
  M 0 ?do
    W x K dot-q4-q8-opt
    y sf!
    W row-bytes + to W
    y 4 + to y
  loop ;

\ Candidate A: Ordinary Forth row orchestration invoking Experiment 002's unmodified
\ Forth-authored native Q4_0 x Q8_0 dot product word (dot-q4-q8-forth-native via libcc).
\ Row iteration, pointer advancement, and FP32 output storage execute in ordinary Forth.
: gemv-q4-q8-forth-orch ( W x y M K -- )
  dup 5 rshift 18 * { W x y M K row-bytes }
  M 0 ?do
    W x K dot-q4-q8-forth-native
    y sf!
    W row-bytes + to W
    y 4 + to y
  loop ;
