\ R003.G.2D generated production Metal backend module; do not edit by hand.
\ Regenerate with experiments/r003g2d-metal-recurrent-gating-optimization/tools/assemble_production.py
\ R003.G.2C generated production Metal backend module; do not edit by hand.
\ Regenerate with experiments/r003g2c-metal-bf16-projection-optimization/tools/assemble_production.py
\ R003.G.2B generated production Metal backend module; do not edit by hand.
\ Regenerate with experiments/r003g2b-metal-q8-projection-optimization/tools/assemble_production.py
\ R003.F.4B experimental hybrid Qwen3.5-0.8B / Qwen3.8-27B Metal execution
\ backend extending R003.F.4A with:
\   - Qualified strict residual addition (`vec_add_f32_exact`)
\   - Qualified strict 3-stage certified RMSNorm (`rmsnorm_f32_exact`)
\   - GPU-resident connected layer chains across post-attn projection ->
\     residual_add_1 -> post_attention_norm -> FFN -> residual_add_2 ->
\     next attn_norm -> next pre-projections, and final block -> output_norm ->
\     output.weight
\   - Multi-tap activation observation & intervention (`GX-TAP-*`)
\   - Full preservation of R003.F.4A FFN-only graph (`FORTHBRAIN_METAL_GRAPH=1`)
\     and non-graph baseline (`FORTHBRAIN_METAL_GRAPH=0`)
\
\ Graph mode selection (FORTHBRAIN_METAL_GRAPH):
\   0 / off        : non-graph grouped/sync baseline (R003.F.3B)
\   1 / ffn        : R003.F.4A 6-op Q8_0 FFN chain only
\   2 / on / layer : [DEFAULT] R003.F.4B connected residual + RMSNorm + layer chains

s" metal-backend-active" find-name 0= [IF]
s" experiments/r003f4c3-metal-deltanet-integration/forth/metal.fs" arch-source-abs included
s" experiments/r003f4c3-metal-deltanet-integration/forth/metal-exec-graph.fs" arch-source-abs included

1024    constant MT-MAX-WEIGHTS
8       constant MT-GROUP-MAX-OPS
1048576 constant MT-DEFAULT-INPUT-CAP
8388608 constant MT-DEFAULT-OUTPUT-CAP
32      constant MT-MAX-QUALIFIED-BATCH

\ Q8_0 kernel selectors
0 constant MT-KERN-B1
1 constant MT-KERN-B4
2 constant MT-KERN-OPT
3 constant MT-KERN-SIMD-EXP
4 constant MT-KERN-OPT-F1
5 constant MT-KERN-SGMM-EXP
6 constant MT-KERN-Q8OPT

\ BF16 mode selectors
0 constant MT-BF16-OFF
1 constant MT-BF16-AUTO
2 constant MT-BF16-OUTPUT
3 constant MT-BF16-STRICT
4 constant MT-BF16-QKV
5 constant MT-BF16-DD-EXP
6 constant MT-BF16-F32-EXP

\ BF16 kernel selectors (R003.G.2C)
0 constant MT-BF16K-INC
1 constant MT-BF16K-A7
2 constant MT-BF16K-A7ALL

\ Recurrent gating/decay/sigmoid kernel selectors (R003.G.2D)
0 constant MT-RECK-INC
1 constant MT-RECK-OPT

\ Execution graph modes
0 constant MT-GRAPH-OFF
1 constant MT-GRAPH-FFN
2 constant MT-GRAPH-LAYER
3 constant MT-GRAPH-REC

\ Weight cache dtypes
0 constant MT-DTYPE-Q8
1 constant MT-DTYPE-BF16
2 constant MT-DTYPE-F32

$811c9dc5 constant MT-FNV-OFFSET
$01000193 constant MT-FNV-PRIME
$ffffffff constant MT-FNV-MASK

0 Value mt-device
0 Value mt-queue
0 Value mt-library
\ Q8_0 pipelines
0 Value mt-pipeline
0 Value mt-pipeline-batch
0 Value mt-pipeline-opt-mv
0 Value mt-pipeline-opt-mm
0 Value mt-pipeline-opt-mm2
0 Value mt-pipeline-opt-mm4
0 Value mt-pipeline-simd-exp
0 Value mt-pipeline-sgmm-exp
0 Value mt-pipeline-opt-mv16
0 Value mt-pipeline-opt-mm8
\ BF16 pipelines
0 Value mt-pipe-bf16-a6
0 Value mt-pipe-bf16-a6b4
0 Value mt-pipe-bf16-a5
0 Value mt-pipe-bf16-dd
0 Value mt-pipe-bf16-ddb4
0 Value mt-pipe-bf16-f32v
0 Value mt-pipe-bf16-f32m
0 Value mt-pipe-bf16-a7
\ R003.F.4A + R003.F.4B exact auxiliary pipelines & default per-context execution graph
0 Value mt-pipe-silu-exact
0 Value mt-pipe-quant-q8
0 Value mt-pipe-vec-add
0 Value mt-pipe-rmsnorm
\ R003.F.4C.3 recurrent / head-normalization / capability probe pipelines
0 Value mt-pipe-ssm-sigmoid
0 Value mt-pipe-ssm-gate
0 Value mt-pipe-ssm-gate-opt
0 Value mt-pipe-ssm-sigmoid-opt
0 Value mt-pipe-ssm-decay-from-g
0 Value mt-pipe-ssm-conv
0 Value mt-pipe-ssm-commit
0 Value mt-pipe-ssm-l2
0 Value mt-pipe-ssm-delta
0 Value mt-pipe-ssm-norm
0 Value mt-pipe-probe-ftz
0 Value gx-default-ctx
\ Owned strings
0 Value mt-source-z
0 Value mt-entry-z
0 Value mt-entry-batch-z
0 Value mt-entry-opt-mv-z
0 Value mt-entry-opt-mm-z
0 Value mt-entry-opt-mm2-z
0 Value mt-entry-opt-mm4-z
0 Value mt-entry-simd-exp-z
0 Value mt-entry-sgmm-exp-z
0 Value mt-entry-opt-mv16-z
0 Value mt-entry-opt-mm8-z
0 Value mt-entry-bf16-a6-z
0 Value mt-entry-bf16-a6b4-z
0 Value mt-entry-bf16-a5-z
0 Value mt-entry-bf16-dd-z
0 Value mt-entry-bf16-ddb4-z
0 Value mt-entry-bf16-f32v-z
0 Value mt-entry-bf16-f32m-z
0 Value mt-entry-bf16-a7-z
0 Value mt-entry-silu-exact-z
0 Value mt-entry-quant-q8-z
0 Value mt-entry-vec-add-z
0 Value mt-entry-rmsnorm-z
0 Value mt-entry-ssm-sigmoid-z
0 Value mt-entry-ssm-gate-z
0 Value mt-entry-ssm-gate-opt-z
0 Value mt-entry-ssm-sigmoid-opt-z
0 Value mt-entry-ssm-decay-from-g-z
0 Value mt-entry-ssm-conv-z
0 Value mt-entry-ssm-commit-z
0 Value mt-entry-ssm-l2-z
0 Value mt-entry-ssm-delta-z
0 Value mt-entry-ssm-norm-z
0 Value mt-entry-probe-ftz-z
\ Scratch buffers
0 Value mt-input
0 Value mt-output
0 Value mt-input-cap
0 Value mt-output-cap
0 Value mt-input-bytes
0 Value mt-output-bytes

Variable metal-backend-active 0 metal-backend-active !
Variable mt-ready 0 mt-ready !
Variable mt-prof-on 0 mt-prof-on !
Variable mt-grouping-enabled 1 mt-grouping-enabled !
Variable mt-weight-mode 1 mt-weight-mode !  \ 1=nocopy mmap wrapper (default), 0=copy
Variable mt-kernel-id MT-KERN-Q8OPT mt-kernel-id !
Variable mt-bf16-mode MT-BF16-AUTO mt-bf16-mode !
Variable mt-bf16-group-enabled 1 mt-bf16-group-enabled !
Variable mt-bf16-kernel-id MT-BF16K-A7 mt-bf16-kernel-id !
Variable mt-rec-kernel-id MT-RECK-OPT mt-rec-kernel-id !
0 Value mt-rec-stats
Variable mt-rec-gate-total 0 mt-rec-gate-total !
Variable mt-rec-gate-fallback 0 mt-rec-gate-fallback !
Variable mt-rec-gate-guard 0 mt-rec-gate-guard !
Variable mt-rec-gate-cert 0 mt-rec-gate-cert !
Variable mt-rec-sig-total 0 mt-rec-sig-total !
Variable mt-rec-sig-fallback 0 mt-rec-sig-fallback !
Variable mt-base-rec-gate-total 0 mt-base-rec-gate-total !
Variable mt-base-rec-gate-fallback 0 mt-base-rec-gate-fallback !
Variable mt-base-rec-gate-guard 0 mt-base-rec-gate-guard !
Variable mt-base-rec-gate-cert 0 mt-base-rec-gate-cert !
Variable mt-base-rec-sig-total 0 mt-base-rec-sig-total !
Variable mt-base-rec-sig-fallback 0 mt-base-rec-sig-fallback !
Variable mt-req-rec-gate-total 0 mt-req-rec-gate-total !
Variable mt-req-rec-gate-fallback 0 mt-req-rec-gate-fallback !
Variable mt-req-rec-gate-guard 0 mt-req-rec-gate-guard !
Variable mt-req-rec-gate-cert 0 mt-req-rec-gate-cert !
Variable mt-req-rec-sig-total 0 mt-req-rec-sig-total !
Variable mt-req-rec-sig-fallback 0 mt-req-rec-sig-fallback !
Variable mt-rec-gate-opt-calls 0 mt-rec-gate-opt-calls !
Variable mt-rec-gate-host-fallbacks 0 mt-rec-gate-host-fallbacks !
Variable mt-rec-sig-opt-calls 0 mt-rec-sig-opt-calls !
Variable mt-rec-sig-host-fallbacks 0 mt-rec-sig-host-fallbacks !
Variable mt-bf16-nbuf 3 mt-bf16-nbuf !
0 Value mt-bf16-stats
Create mt-b16-handles 4 cells allot
Create mt-b16-offsets 4 cells allot
Variable mt-graph-enabled MT-GRAPH-LAYER mt-graph-enabled !
Variable mt-device-arith-ok 0 mt-device-arith-ok !
Variable mt-arith-expected $25de2457 mt-arith-expected !
Variable mt-rec-gpu-chains 0 mt-rec-gpu-chains !
Variable mt-rec-cpu-fallbacks 0 mt-rec-cpu-fallbacks !
Variable mt-rec-pre-uploads 0 mt-rec-pre-uploads !
Variable mt-rec-state-uploads 0 mt-rec-state-uploads !
Variable mt-rec-state-downloads 0 mt-rec-state-downloads !
\ Deterministic test-only fault injection hooks (default 0; tests only).
Variable mt-fault-rec-upload 0 mt-fault-rec-upload !
Variable mt-fault-rec-download 0 mt-fault-rec-download !
Variable mt-fault-rec-midlayer 0 mt-fault-rec-midlayer !
Variable mt-bf16-overlaid 0 mt-bf16-overlaid !
0 Value mt-save-bf16-mv
0 Value mt-save-bf16-mm
0 Value mt-bf16-mv-xt
0 Value mt-bf16-mm-xt
Create mt-save-bf16-contract /kernel-contract allot

Variable mt-weight-gen 0 mt-weight-gen !
Variable mt-weight-count 0 mt-weight-count !
Variable mt-weight-bytes 0 mt-weight-bytes !
Variable mt-weight-upload-us 0 mt-weight-upload-us !
0 Value mt-mapped-buf
Variable mt-mapped-base 0 mt-mapped-base !
Variable mt-mapped-size 0 mt-mapped-size !
Variable mt-mapped-bytes 0 mt-mapped-bytes !
Variable mt-nocopy-hits 0 mt-nocopy-hits !
Variable mt-copy-hits 0 mt-copy-hits !

Create mt-weight-key MT-MAX-WEIGHTS cells allot
Create mt-weight-m MT-MAX-WEIGHTS cells allot
Create mt-weight-k MT-MAX-WEIGHTS cells allot
Create mt-weight-dtype MT-MAX-WEIGHTS cells allot
Create mt-weight-handle MT-MAX-WEIGHTS cells allot
Create mt-handles 3 cells allot
Create mt-offsets 3 cells allot
Create mt-params 16 allot

\ Group scheduling state: 0=IDLE, 1=OPEN, 2=COMMITTED
Variable mt-grp-state 0 mt-grp-state !
0 Value mt-grp-handle
Variable mt-grp-depth 0 mt-grp-depth !
Variable mt-grp-count 0 mt-grp-count !
Variable mt-grp-in-used 0 mt-grp-in-used !
Variable mt-grp-out-used 0 mt-grp-out-used !
Variable mt-grp-last-x 0 mt-grp-last-x !
Variable mt-grp-last-b 0 mt-grp-last-b !
Variable mt-grp-last-k 0 mt-grp-last-k !
Variable mt-grp-last-dtype -1 mt-grp-last-dtype !
Variable mt-grp-last-in-off 0 mt-grp-last-in-off !
Variable mt-grp-commit-utime 0 mt-grp-commit-utime !
Create mt-grp-dst   MT-GROUP-MAX-OPS cells allot
Create mt-grp-off   MT-GROUP-MAX-OPS cells allot
Create mt-grp-bytes MT-GROUP-MAX-OPS cells allot

\ Cumulative counters
Variable mt-gpu-calls 0 mt-gpu-calls !
Variable mt-gemv-calls 0 mt-gemv-calls !
Variable mt-gemm-calls 0 mt-gemm-calls !
Variable mt-gpu-token-projections 0 mt-gpu-token-projections !
Variable mt-gpu-dispatches 0 mt-gpu-dispatches !
Variable mt-cmd-buffers 0 mt-cmd-buffers !
Variable mt-cmd-commits 0 mt-cmd-commits !
Variable mt-sync-waits 0 mt-sync-waits !
Variable mt-grouped-cmds 0 mt-grouped-cmds !
Variable mt-overlapped-cmds 0 mt-overlapped-cmds !
Variable mt-input-uploads 0 mt-input-uploads !
Variable mt-cpu-q8-calls 0 mt-cpu-q8-calls !
Variable mt-q8opt-decode-calls 0 mt-q8opt-decode-calls !
Variable mt-q8opt-r2b8-calls 0 mt-q8opt-r2b8-calls !
Variable mt-q8opt-r4b4-calls 0 mt-q8opt-r4b4-calls !
Variable mt-q8opt-r4b8-calls 0 mt-q8opt-r4b8-calls !
Variable mt-q8opt-fallbacks 0 mt-q8opt-fallbacks !

Variable mt-bf16-gpu-calls 0 mt-bf16-gpu-calls !
Variable mt-bf16-gemv-calls 0 mt-bf16-gemv-calls !
Variable mt-bf16-gemm-calls 0 mt-bf16-gemm-calls !
Variable mt-bf16-cpu-calls 0 mt-bf16-cpu-calls !
Variable mt-bf16-exec-us 0 mt-bf16-exec-us !
Variable mt-bf16-a7-calls 0 mt-bf16-a7-calls !
Variable mt-bf16-a7-fallbacks 0 mt-bf16-a7-fallbacks !
Variable mt-bf16-l2-total 0 mt-bf16-l2-total !
Variable mt-bf16-l3-total 0 mt-bf16-l3-total !
Variable mt-base-bf16-l2-rows 0 mt-base-bf16-l2-rows !
Variable mt-base-bf16-l3-rows 0 mt-base-bf16-l3-rows !
Variable mt-req-bf16-l2-rows 0 mt-req-bf16-l2-rows !
Variable mt-req-bf16-l3-rows 0 mt-req-bf16-l3-rows !

\ Device-side cascade counters (L2 entries / L3 exact rows). Request
\ boundaries are quiescent (the last wait of a request has completed).
: mt-bf16-stats-read ( -- l2 l3 )
  mt-bf16-stats 0= if 0 0 exit then
  gx-default-ctx ?dup if dup GX-OFF-STATE + @ GX-IDLE = 0= if gx-sync else drop then then
  mt-bf16-stats fbm-buffer-contents { p }
  p l@ p 4 + l@ ;

: mt-bf16-stats-refresh ( -- )
  mt-bf16-stats-read mt-bf16-l3-total ! mt-bf16-l2-total ! ;

\ R003.G.2D recurrent gate/decay + sigmoid device counters.
\ Layout (u32): [0..3] gate total/fallback/guard/cert,
\                [4..5] sigmoid total/fallback.
: mt-rec-stats-refresh ( -- )
  mt-rec-stats 0= if exit then
  gx-default-ctx ?dup if dup GX-OFF-STATE + @ GX-IDLE = 0= if gx-sync else drop then then
  mt-rec-stats fbm-buffer-contents { p }
  p l@ $ffffffff and mt-rec-gate-total !
  p 4 + l@ $ffffffff and mt-rec-gate-fallback !
  p 8 + l@ $ffffffff and mt-rec-gate-guard !
  p 12 + l@ $ffffffff and mt-rec-gate-cert !
  p 16 + l@ $ffffffff and mt-rec-sig-total !
  p 20 + l@ $ffffffff and mt-rec-sig-fallback ! ;


Variable mt-gx-chains 0 mt-gx-chains !
Variable mt-gx-saved-waits 0 mt-gx-saved-waits !
Variable mt-gx-barriers 0 mt-gx-barriers !
Variable mt-gx-sync-splits 0 mt-gx-sync-splits !
Variable mt-gx-seen-disp 0 mt-gx-seen-disp !
Variable mt-gx-seen-bar 0 mt-gx-seen-bar !

Variable mt-gpu-encode-us 0 mt-gpu-encode-us !
Variable mt-gpu-commit-us 0 mt-gpu-commit-us !
Variable mt-gpu-wait-us 0 mt-gpu-wait-us !
Variable mt-gpu-command-us 0 mt-gpu-command-us !
Variable mt-gpu-exec-us 0 mt-gpu-exec-us !

\ Per-request delta counters
Variable mt-req-active 0 mt-req-active !
Variable mt-base-gpu-calls 0 mt-base-gpu-calls !
Variable mt-base-gemv-calls 0 mt-base-gemv-calls !
Variable mt-base-gemm-calls 0 mt-base-gemm-calls !
Variable mt-base-tok-proj 0 mt-base-tok-proj !
Variable mt-base-dispatches 0 mt-base-dispatches !
Variable mt-base-cmd-buffers 0 mt-base-cmd-buffers !
Variable mt-base-cmd-commits 0 mt-base-cmd-commits !
Variable mt-base-sync-waits 0 mt-base-sync-waits !
Variable mt-base-grouped-cmds 0 mt-base-grouped-cmds !
Variable mt-base-overlapped-cmds 0 mt-base-overlapped-cmds !
Variable mt-base-input-uploads 0 mt-base-input-uploads !
Variable mt-base-cpu-q8-calls 0 mt-base-cpu-q8-calls !
Variable mt-base-bf16-gpu-calls 0 mt-base-bf16-gpu-calls !
Variable mt-base-bf16-gemv-calls 0 mt-base-bf16-gemv-calls !
Variable mt-base-bf16-gemm-calls 0 mt-base-bf16-gemm-calls !
Variable mt-base-bf16-cpu-calls 0 mt-base-bf16-cpu-calls !
Variable mt-base-bf16-exec-us 0 mt-base-bf16-exec-us !
Variable mt-base-gx-chains 0 mt-base-gx-chains !
Variable mt-base-gx-saved-waits 0 mt-base-gx-saved-waits !
Variable mt-base-gx-barriers 0 mt-base-gx-barriers !
Variable mt-base-gx-sync-splits 0 mt-base-gx-sync-splits !
Variable mt-base-encode-us 0 mt-base-encode-us !
Variable mt-base-commit-us 0 mt-base-commit-us !
Variable mt-base-wait-us 0 mt-base-wait-us !
Variable mt-base-command-us 0 mt-base-command-us !
Variable mt-base-exec-us 0 mt-base-exec-us !

Variable mt-req-gpu-calls 0 mt-req-gpu-calls !
Variable mt-req-gemv-calls 0 mt-req-gemv-calls !
Variable mt-req-gemm-calls 0 mt-req-gemm-calls !
Variable mt-req-tok-proj 0 mt-req-tok-proj !
Variable mt-req-dispatches 0 mt-req-dispatches !
Variable mt-req-cmd-buffers 0 mt-req-cmd-buffers !
Variable mt-req-cmd-commits 0 mt-req-cmd-commits !
Variable mt-req-sync-waits 0 mt-req-sync-waits !
Variable mt-req-grouped-cmds 0 mt-req-grouped-cmds !
Variable mt-req-overlapped-cmds 0 mt-req-overlapped-cmds !
Variable mt-req-input-uploads 0 mt-req-input-uploads !
Variable mt-req-cpu-q8-calls 0 mt-req-cpu-q8-calls !
Variable mt-req-bf16-gpu-calls 0 mt-req-bf16-gpu-calls !
Variable mt-req-bf16-gemv-calls 0 mt-req-bf16-gemv-calls !
Variable mt-req-bf16-gemm-calls 0 mt-req-bf16-gemm-calls !
Variable mt-req-bf16-cpu-calls 0 mt-req-bf16-cpu-calls !
Variable mt-req-bf16-exec-us 0 mt-req-bf16-exec-us !
Variable mt-req-gx-chains 0 mt-req-gx-chains !
Variable mt-req-gx-saved-waits 0 mt-req-gx-saved-waits !
Variable mt-req-gx-barriers 0 mt-req-gx-barriers !
Variable mt-req-gx-sync-splits 0 mt-req-gx-sync-splits !
Variable mt-req-encode-us 0 mt-req-encode-us !
Variable mt-req-commit-us 0 mt-req-commit-us !
Variable mt-req-wait-us 0 mt-req-wait-us !
Variable mt-req-command-us 0 mt-req-command-us !
Variable mt-req-exec-us 0 mt-req-exec-us !

: mt-align256 ( n -- n' ) 255 + -256 and ;
: mt-free ( addr -- ) ?dup if free drop then ;
: mt-release ( handle -- ) ?dup if fbm-release then ;
: mt-release-buffer ( handle -- ) ?dup if fbm-buffer-release then ;

: mt-init-mode-env ( -- )
  s" FORTHBRAIN_METAL_MODE" getenv dup 0= if 2drop else
    2dup s" sync" str= if 2drop 0 mt-grouping-enabled ! else
      2dup s" grouped" str= if 2drop 1 mt-grouping-enabled ! else 2drop then
    then
  then
  s" FORTHBRAIN_METAL_WEIGHT_MODE" getenv dup 0= if 2drop else
    2dup s" copy" str= if 2drop 0 mt-weight-mode ! else
      2dup s" nocopy" str= if 2drop 1 mt-weight-mode ! else 2drop then
    then
  then
  s" FORTHBRAIN_METAL_BF16_GROUP" getenv dup 0= if 2drop else
    2dup s" 0" str= if 2drop 0 mt-bf16-group-enabled ! else
      2dup s" 1" str= if 2drop 1 mt-bf16-group-enabled ! else 2drop then
    then
  then
  s" FORTHBRAIN_METAL_GRAPH" getenv dup 0= if 2drop else
    2dup s" 0"     str= if 2drop MT-GRAPH-OFF   mt-graph-enabled ! else
    2dup s" off"   str= if 2drop MT-GRAPH-OFF   mt-graph-enabled ! else
    2dup s" 1"     str= if 2drop MT-GRAPH-FFN   mt-graph-enabled ! else
    2dup s" ffn"   str= if 2drop MT-GRAPH-FFN   mt-graph-enabled ! else
    2dup s" 2"     str= if 2drop MT-GRAPH-LAYER mt-graph-enabled ! else
    2dup s" on"    str= if 2drop MT-GRAPH-LAYER mt-graph-enabled ! else
    2dup s" layer" str= if 2drop MT-GRAPH-LAYER mt-graph-enabled ! else
      2drop
    then then then then then then then
  then
  s" FORTHBRAIN_METAL_GRAPH" getenv dup 0= if 2drop else
    2dup s" 3" str= if 2drop MT-GRAPH-REC mt-graph-enabled ! else
    2dup s" rec" str= if 2drop MT-GRAPH-REC mt-graph-enabled ! else
    2dup s" rec-deltanet" str= if 2drop MT-GRAPH-REC mt-graph-enabled ! else
    2dup s" linear-core" str= if 2drop MT-GRAPH-REC mt-graph-enabled ! else
    2drop then then then then
  then
  s" FORTHBRAIN_METAL_BF16" getenv dup 0= if 2drop else
    2dup s" off"     str= if 2drop MT-BF16-OFF     mt-bf16-mode ! else
    2dup s" auto"    str= if 2drop MT-BF16-AUTO    mt-bf16-mode ! else
    2dup s" output"  str= if 2drop MT-BF16-OUTPUT  mt-bf16-mode ! else
    2dup s" strict"  str= if 2drop MT-BF16-STRICT  mt-bf16-mode ! else
    2dup s" all"     str= if 2drop MT-BF16-STRICT  mt-bf16-mode ! else
    2dup s" qkv"     str= if 2drop MT-BF16-QKV     mt-bf16-mode ! else
    2dup s" dd_exp"  str= if 2drop MT-BF16-DD-EXP  mt-bf16-mode ! else
    2dup s" f32_exp" str= if 2drop MT-BF16-F32-EXP mt-bf16-mode ! else
      2drop
    then then then then then then then then
  then
  s" FORTHBRAIN_METAL_BF16_KERNEL" getenv dup 0= if 2drop else
    2dup s" inc"   str= if 2drop MT-BF16K-INC   mt-bf16-kernel-id ! else
    2dup s" a6"    str= if 2drop MT-BF16K-INC   mt-bf16-kernel-id ! else
    2dup s" a7"    str= if 2drop MT-BF16K-A7    mt-bf16-kernel-id ! else
    2dup s" a7all" str= if 2drop MT-BF16K-A7ALL mt-bf16-kernel-id ! else
    2drop then then then then
  then
  s" FORTHBRAIN_METAL_REC_KERNEL" getenv dup 0= if 2drop else
    2dup s" inc"       str= if 2drop MT-RECK-INC mt-rec-kernel-id ! else
    2dup s" exact"     str= if 2drop MT-RECK-INC mt-rec-kernel-id ! else
    2dup s" opt"       str= if 2drop MT-RECK-OPT mt-rec-kernel-id ! else
    2dup s" optimized" str= if 2drop MT-RECK-OPT mt-rec-kernel-id ! else
    2drop then then then then
  then
  s" FORTHBRAIN_METAL_KERNEL" getenv dup 0= if 2drop exit then
  2dup s" opt" str= if 2drop MT-KERN-OPT mt-kernel-id ! exit then
  2dup s" default" str= if 2drop MT-KERN-OPT mt-kernel-id ! exit then
  2dup s" tiled" str= if 2drop MT-KERN-OPT mt-kernel-id ! exit then
  2dup s" opt_f1" str= if 2drop MT-KERN-OPT-F1 mt-kernel-id ! exit then
  2dup s" f1" str= if 2drop MT-KERN-OPT-F1 mt-kernel-id ! exit then
  2dup s" b1" str= if 2drop MT-KERN-B1 mt-kernel-id ! exit then
  2dup s" incumbent" str= if 2drop MT-KERN-B1 mt-kernel-id ! exit then
  2dup s" b4" str= if 2drop MT-KERN-B4 mt-kernel-id ! exit then
  2dup s" simd_exp" str= if 2drop MT-KERN-SIMD-EXP mt-kernel-id ! exit then
  2dup s" sgmm_exp" str= if 2drop MT-KERN-SGMM-EXP mt-kernel-id ! exit then
  2dup s" q8opt" str= if 2drop MT-KERN-Q8OPT mt-kernel-id ! exit then
  2dup s" q8_opt" str= if 2drop MT-KERN-Q8OPT mt-kernel-id ! exit then
  2dup s" q8proj" str= if 2drop MT-KERN-Q8OPT mt-kernel-id ! exit then
  2drop ;

: metal-mode$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-grouping-enabled @ if s" grouped" else s" sync" then ;

: metal-weight-mode$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-weight-mode @ if s" nocopy" else s" copy" then ;

: metal-kernel$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-kernel-id @
  dup MT-KERN-B1       = if drop s" b1"       exit then
  dup MT-KERN-B4       = if drop s" b4"       exit then
  dup MT-KERN-OPT      = if drop s" opt"      exit then
  dup MT-KERN-Q8OPT    = if drop s" q8opt"    exit then
  dup MT-KERN-SIMD-EXP = if drop s" simd_exp" exit then
  dup MT-KERN-OPT-F1   = if drop s" opt_f1"   exit then
  MT-KERN-SGMM-EXP     = if      s" sgmm_exp" exit then
  s" unknown" ;

: metal-q8-decode$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-kernel-id @ MT-KERN-Q8OPT = if
    mt-pipeline-opt-mv16 0<> if s" s32_r1_u16" else s" s32_r1(fallback)" then
  else
    metal-kernel$ s" b1" str= if s" b1" else s" incumbent-opt-dispatch" then
  then ;

: metal-q8-gemm$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-kernel-id @ MT-KERN-Q8OPT = if
    mt-pipeline-opt-mm8 0<> if
      s" r4_b8(B32,M>=1024,K>=4096)/r2_b8/r4_b4"
    else s" r2_b8/r4_b4(fallback)" then
  else
    metal-kernel$ s" b1" str= if s" b1" else s" r2_b8/r4_b4(opt-dispatch)" then
  then ;

: metal-bf16-kernel$ ( -- a u )
  mt-bf16-kernel-id @
  dup MT-BF16K-INC   = if drop s" inc"   exit then
  dup MT-BF16K-A7    = if drop s" a7"    exit then
  MT-BF16K-A7ALL     = if      s" a7all" exit then
  s" unknown" ;

: metal-rec-kernel$ ( -- a u )
  mt-rec-kernel-id @ MT-RECK-INC = if s" inc" exit then
  s" opt" ;

: metal-bf16-mode$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-bf16-mode @
  dup MT-BF16-OFF     = if drop s" off"     exit then
  dup MT-BF16-AUTO    = if drop s" auto"    exit then
  dup MT-BF16-OUTPUT  = if drop s" output"  exit then
  dup MT-BF16-STRICT  = if drop s" strict"  exit then
  dup MT-BF16-QKV     = if drop s" qkv"     exit then
  dup MT-BF16-DD-EXP  = if drop s" dd_exp"  exit then
  MT-BF16-F32-EXP     = if      s" f32_exp" exit then
  s" unknown" ;

: metal-graph-mode$ ( -- a u )
  mt-ready @ 0= if s" none" exit then
  mt-graph-enabled @
  dup MT-GRAPH-OFF   = if drop s" off"          exit then
  dup MT-GRAPH-FFN   = if drop s" ffn-chain"    exit then
  dup MT-GRAPH-LAYER = if drop s" layer-conn"   exit then
  MT-GRAPH-REC       = if      s" rec-deltanet" exit then
  s" unknown" ;

: mt-bf16-strict-mode? ( -- flag )
  mt-bf16-mode @
  dup MT-BF16-OFF = swap
  dup MT-BF16-DD-EXP = swap
  MT-BF16-F32-EXP = or or 0= ;

: mt-bf16-approx-mode? ( -- flag )
  mt-bf16-mode @
  dup MT-BF16-DD-EXP = swap MT-BF16-F32-EXP = or ;

: mt-bf16-group-qkv? ( -- flag )
  mt-ready @ 0<>
  mt-grouping-enabled @ 0<> and
  mt-bf16-group-enabled @ 0<> and
  mt-bf16-mode @ { bm }
  bm MT-BF16-STRICT =
  bm MT-BF16-QKV = or
  bm MT-BF16-DD-EXP = or
  bm MT-BF16-F32-EXP = or and ;

: mt-config-supported? ( -- flag )
  arch-config-id 2dup s" qwen35-0.8b" str= if 2drop true exit then
  s" qwen35-27b" str= ;

: mt-group-reset-fields ( -- )
  0 mt-grp-state !
  0 to mt-grp-handle
  0 mt-grp-depth !
  0 mt-grp-count !
  0 mt-grp-in-used !
  0 mt-grp-out-used !
  0 mt-grp-last-x !
  0 mt-grp-last-b !
  0 mt-grp-last-k !
  -1 mt-grp-last-dtype !
  0 mt-grp-last-in-off !
  0 mt-grp-commit-utime ! ;

: mt-group-abort ( -- )
  gx-default-ctx ?dup if gx-abort then
  mt-grp-handle ?dup if metal-group-release then
  mt-group-reset-fields ;

: mt-uninstall-group-hooks ( -- )
  ['] noop is op-proj-group-begin
  ['] noop is op-proj-group-commit
  ['] noop is op-proj-group-wait
  ['] noop is op-proj-group-abort
  ['] proj-group-bf16-no is op-proj-group-bf16?
  ['] op-ffn-chain-none is op-ffn-chain
  ['] op-layer-pre-none is op-layer-pre
  ['] op-layer-post-none is op-layer-post
  ['] op-final-norm-none is op-final-norm
  ['] op-final-logits-none is op-final-logits
  ['] noop is op-graph-flush
  ['] op-layer-linear-core-none is op-layer-linear-core
  ['] noop is op-rec-state-reset
  ['] noop is op-rec-state-sync
  ['] noop is op-rec-state-invalidate ;

: mt-hash-step ( hash val -- hash' )
  xor MT-FNV-PRIME * MT-FNV-MASK and ;

: mt-exec-id ( -- u )
  MT-FNV-OFFSET
  mt-ready @ 0<> 1 and mt-hash-step
  metal-backend-active @ 0<> 1 and mt-hash-step
  mt-grouping-enabled @ 0<> 1 and mt-hash-step
  mt-weight-mode @ 0<> 1 and mt-hash-step
  mt-kernel-id @ mt-hash-step
  mt-bf16-mode @ mt-hash-step
  mt-bf16-group-enabled @ 0<> 1 and mt-hash-step
  mt-bf16-kernel-id @ mt-hash-step
  mt-pipe-bf16-a7 mt-hash-step
  mt-rec-kernel-id @ mt-hash-step
  mt-pipe-ssm-gate-opt mt-hash-step
  mt-pipe-ssm-sigmoid-opt mt-hash-step
  mt-device mt-hash-step
  mt-pipeline mt-hash-step
  mt-pipeline-batch mt-hash-step
  mt-pipeline-opt-mv mt-hash-step
  mt-pipeline-opt-mm mt-hash-step
  mt-pipeline-opt-mm2 mt-hash-step
  mt-pipeline-opt-mm4 mt-hash-step
  mt-pipeline-opt-mv16 mt-hash-step
  mt-pipeline-opt-mm8 mt-hash-step
  mt-pipeline-simd-exp mt-hash-step
  mt-pipeline-sgmm-exp mt-hash-step
  mt-pipe-bf16-a6 mt-hash-step
  mt-pipe-bf16-a6b4 mt-hash-step
  mt-pipe-bf16-a5 mt-hash-step
  mt-pipe-bf16-dd mt-hash-step
  mt-pipe-bf16-ddb4 mt-hash-step
  mt-pipe-bf16-f32v mt-hash-step
  mt-pipe-bf16-f32m mt-hash-step
  mt-graph-enabled @ mt-hash-step
  mt-pipe-silu-exact mt-hash-step
  mt-pipe-quant-q8 mt-hash-step
  mt-pipe-vec-add mt-hash-step
  mt-pipe-rmsnorm mt-hash-step
  mt-pipe-ssm-sigmoid mt-hash-step
  mt-pipe-ssm-gate mt-hash-step
  mt-pipe-ssm-decay-from-g mt-hash-step
  mt-pipe-ssm-conv mt-hash-step
  mt-pipe-ssm-commit mt-hash-step
  mt-pipe-ssm-l2 mt-hash-step
  mt-pipe-ssm-delta mt-hash-step
  mt-pipe-ssm-norm mt-hash-step
  mt-pipe-probe-ftz mt-hash-step
  mt-device-arith-ok @ 0<> 1 and mt-hash-step
  gx-default-ctx ?dup if gx-int-gen else 0 then mt-hash-step ;

\ R003.F.4C.3 bounded device arithmetic capability probe (DAZ/FTZ, contraction,
\ reassociation, NaN canonicalization).  The exact archived 640-byte result of
\ this 16-case probe on the qualified Apple M3 Max is summarized by a 32-bit
\ FNV-1a hash over its 160 little-endian output words.  Unsupported arithmetic
\ behavior cannot silently enter the certified graph=2/3 fast paths.
Create mt-probe-in 16 3 * 4 * allot
Create mt-probe-out 16 10 * 4 * allot
: mt-pi! ( idx val -- ) swap 4 * mt-probe-in + l! ;
: mt-probe-case ( idx a b c -- )
  { idx a b c }
  idx 3 *     a mt-pi!
  idx 3 * 1+  b mt-pi!
  idx 3 * 2 + c mt-pi! ;
: mt-fill-probe
  0  $1C800000 $1C800000 $00000000 mt-probe-case
  1  $00800000 $00400000 $00000000 mt-probe-case
  2  $00800000 $00C00000 $00000000 mt-probe-case
  3  $26000001 $26000001 $00000000 mt-probe-case
  4  $3F800001 $3F800001 $BF800002 mt-probe-case
  5  $3F800001 $3F800001 $3F800002 mt-probe-case
  6  $00000001 $3F800000 $00000000 mt-probe-case
  7  $7E967699 $7E967699 $00000000 mt-probe-case
  8  $3F800000 $33800000 $33800000 mt-probe-case
  9  $7FC00001 $3F800000 $00000000 mt-probe-case
  10 $7F800000 $00000000 $00000000 mt-probe-case
  11 $80000000 $3F800000 $80000000 mt-probe-case
  12 $00000000 $00400000 $00000000 mt-probe-case
  13 $00800000 $00000001 $00000000 mt-probe-case
  14 $3F800001 $26000001 $00000000 mt-probe-case
  15 $00800000 $00800000 $00000000 mt-probe-case ;
: mt-probe-hash ( addr -- h )
  { addr | h }
  MT-FNV-OFFSET to h
  160 0 ?do
    h addr i 4 * + l@ xor MT-FNV-PRIME * MT-FNV-MASK and to h
  loop h ;
: mt-run-arith-probe ( -- )
  gx-default-ctx 0= if 0 mt-device-arith-ok ! exit then
  { | ctx actual }
  gx-default-ctx to ctx
  0 mt-device-arith-ok !
  mt-fill-probe
  ctx 0 mt-probe-in 16 3 * 4 * gx-upload-slot
  ctx 1 16 10 * 4 * gx-ensure-slot
ctx 0 gx-begin
  ctx 0 gx-slot-buf gx-handles 0 cells + !
  ctx 1 gx-slot-buf gx-handles 1 cells + !
  0 gx-offsets 0 cells + !
  0 gx-offsets 1 cells + !
  gx-params 16 0 fill
  16 gx-params l!
  ctx GX-OFF-GROUP + @ mt-pipe-probe-ftz gx-handles gx-offsets 2 gx-params 16
    16 1 1 1 1 1 ['] metal-group-encode catch ?dup if
      >r ctx gx-abort r> throw
    then
  ctx gx-sync
  ctx 1 mt-probe-out 16 10 * 4 * gx-download-slot
  mt-probe-out mt-probe-hash to actual
  actual mt-arith-expected @ = if 1 else 0 then mt-device-arith-ok !
  ctx gx-clear-stream-state
  ." Metal arithmetic capability probe: "
  mt-device-arith-ok @ if
    ." ok (M3 Max DAZ/FTZ + contraction signature matched)" cr
  else
    ." MISMATCH (actual hash=" actual . ." expected=" mt-arith-expected @ .
    ." ; certified graph fast paths disabled)" cr
  then ;
: metal-arith-ok? ( -- flag ) mt-device-arith-ok @ 0<> ;

: mt-gx-state-ok? ( -- flag )
  gx-default-ctx dup 0= if drop true exit then
  { ctx }
  q35m-in-forward @ 0<>
  ctx GX-OFF-DEFERRED + @ 0<> and
  ctx GX-OFF-STATE + @ GX-OPEN = and
  metal-live-groups 1 = and if true exit then
  ctx gx-ctx-quiescent? metal-live-groups 0= and ;

: mt-state-quiescent? ( -- flag )
  mt-ready @ 0<>
  metal-backend-active @ 0<> and
  mt-grp-state @ 0= and
  mt-grp-handle 0= and
  mt-grp-depth @ 0= and
  mt-gx-state-ok? and
  mt-weight-gen @ brain-gen-id @ = and ;

: mt-reuse-qualified? ( -- flag )
  mt-state-quiescent? 0= if false exit then
  mt-config-supported? 0= if false exit then
  mt-bf16-approx-mode? if false exit then
  mt-kernel-id @ { kid }
  kid MT-KERN-OPT <>
  kid MT-KERN-OPT-F1 <> and
  kid MT-KERN-B1 <> and
  kid MT-KERN-Q8OPT <> and if false exit then
  TIER-METAL-FUSED2-EXP contract-profile-active? 0= if false exit then
  q35m-ops-batch-compatible? ;

: mt-req-clear ( -- )
  0 mt-req-active !
  0 mt-req-gpu-calls !      0 mt-req-gemv-calls !   0 mt-req-gemm-calls !
  0 mt-req-tok-proj !       0 mt-req-dispatches !
  0 mt-req-cmd-buffers !    0 mt-req-cmd-commits !  0 mt-req-sync-waits !
  0 mt-req-grouped-cmds !   0 mt-req-overlapped-cmds !
  0 mt-req-input-uploads !  0 mt-req-cpu-q8-calls !
  0 mt-req-bf16-gpu-calls ! 0 mt-req-bf16-gemv-calls !
  0 mt-req-bf16-gemm-calls ! 0 mt-req-bf16-cpu-calls ! 0 mt-req-bf16-exec-us !
  0 mt-req-rec-gate-total ! 0 mt-req-rec-gate-fallback !
  0 mt-req-rec-gate-guard ! 0 mt-req-rec-gate-cert !
  0 mt-req-rec-sig-total ! 0 mt-req-rec-sig-fallback !
  0 mt-req-gx-chains ! 0 mt-req-gx-saved-waits ! 0 mt-req-gx-barriers ! 0 mt-req-gx-sync-splits !
  0 mt-req-encode-us !      0 mt-req-commit-us !    0 mt-req-wait-us !
  0 mt-req-command-us !     0 mt-req-exec-us ! ;

: mt-req-begin ( -- )
  mt-req-clear
  mt-bf16-stats-refresh
  mt-bf16-l2-total @ mt-base-bf16-l2-rows !
  mt-bf16-l3-total @ mt-base-bf16-l3-rows !
  mt-rec-stats-refresh
  mt-rec-gate-total @ mt-base-rec-gate-total !
  mt-rec-gate-fallback @ mt-base-rec-gate-fallback !
  mt-rec-gate-guard @ mt-base-rec-gate-guard !
  mt-rec-gate-cert @ mt-base-rec-gate-cert !
  mt-rec-sig-total @ mt-base-rec-sig-total !
  mt-rec-sig-fallback @ mt-base-rec-sig-fallback !
  mt-gpu-calls @             mt-base-gpu-calls !
  mt-gemv-calls @            mt-base-gemv-calls !
  mt-gemm-calls @            mt-base-gemm-calls !
  mt-gpu-token-projections @ mt-base-tok-proj !
  mt-gpu-dispatches @        mt-base-dispatches !
  mt-cmd-buffers @           mt-base-cmd-buffers !
  mt-cmd-commits @           mt-base-cmd-commits !
  mt-sync-waits @            mt-base-sync-waits !
  mt-grouped-cmds @          mt-base-grouped-cmds !
  mt-overlapped-cmds @       mt-base-overlapped-cmds !
  mt-input-uploads @         mt-base-input-uploads !
  mt-cpu-q8-calls @          mt-base-cpu-q8-calls !
  mt-bf16-gpu-calls @        mt-base-bf16-gpu-calls !
  mt-bf16-gemv-calls @       mt-base-bf16-gemv-calls !
  mt-bf16-gemm-calls @       mt-base-bf16-gemm-calls !
  mt-bf16-cpu-calls @        mt-base-bf16-cpu-calls !
  mt-bf16-exec-us @          mt-base-bf16-exec-us !
  mt-gx-chains @             mt-base-gx-chains !
  mt-gx-saved-waits @        mt-base-gx-saved-waits !
  mt-gx-barriers @           mt-base-gx-barriers !
  mt-gx-sync-splits @        mt-base-gx-sync-splits !
  mt-gpu-encode-us @         mt-base-encode-us !
  mt-gpu-commit-us @         mt-base-commit-us !
  mt-gpu-wait-us @           mt-base-wait-us !
  mt-gpu-command-us @        mt-base-command-us !
  mt-gpu-exec-us @           mt-base-exec-us !
  1 mt-req-active ! ;

: mt-req-end ( -- )
  mt-req-active @ 0= if exit then
  0 mt-req-active !
  mt-gpu-calls @             mt-base-gpu-calls @ -        0 max mt-req-gpu-calls !
  mt-gemv-calls @            mt-base-gemv-calls @ -       0 max mt-req-gemv-calls !
  mt-gemm-calls @            mt-base-gemm-calls @ -       0 max mt-req-gemm-calls !
  mt-gpu-token-projections @ mt-base-tok-proj @ -         0 max mt-req-tok-proj !
  mt-gpu-dispatches @        mt-base-dispatches @ -       0 max mt-req-dispatches !
  mt-cmd-buffers @           mt-base-cmd-buffers @ -      0 max mt-req-cmd-buffers !
  mt-cmd-commits @           mt-base-cmd-commits @ -      0 max mt-req-cmd-commits !
  mt-sync-waits @            mt-base-sync-waits @ -       0 max mt-req-sync-waits !
  mt-grouped-cmds @          mt-base-grouped-cmds @ -     0 max mt-req-grouped-cmds !
  mt-overlapped-cmds @       mt-base-overlapped-cmds @ -  0 max mt-req-overlapped-cmds !
  mt-input-uploads @         mt-base-input-uploads @ -    0 max mt-req-input-uploads !
  mt-cpu-q8-calls @          mt-base-cpu-q8-calls @ -     0 max mt-req-cpu-q8-calls !
  mt-bf16-gpu-calls @        mt-base-bf16-gpu-calls @ -   0 max mt-req-bf16-gpu-calls !
  mt-bf16-gemv-calls @       mt-base-bf16-gemv-calls @ -  0 max mt-req-bf16-gemv-calls !
  mt-bf16-gemm-calls @       mt-base-bf16-gemm-calls @ -  0 max mt-req-bf16-gemm-calls !
  mt-bf16-cpu-calls @        mt-base-bf16-cpu-calls @ -   0 max mt-req-bf16-cpu-calls !
  mt-bf16-exec-us @          mt-base-bf16-exec-us @ -     0 max mt-req-bf16-exec-us !
  mt-gx-chains @             mt-base-gx-chains @ -        0 max mt-req-gx-chains !
  mt-gx-saved-waits @        mt-base-gx-saved-waits @ -   0 max mt-req-gx-saved-waits !
  mt-gx-barriers @           mt-base-gx-barriers @ -      0 max mt-req-gx-barriers !
  mt-gx-sync-splits @        mt-base-gx-sync-splits @ -   0 max mt-req-gx-sync-splits !
  mt-gpu-encode-us @         mt-base-encode-us @ -        0 max mt-req-encode-us !
  mt-gpu-commit-us @         mt-base-commit-us @ -        0 max mt-req-commit-us !
  mt-gpu-wait-us @           mt-base-wait-us @ -          0 max mt-req-wait-us !
  mt-gpu-command-us @        mt-base-command-us @ -       0 max mt-req-command-us !
  mt-gpu-exec-us @           mt-base-exec-us @ -      0 max mt-req-exec-us !
  mt-bf16-stats-refresh
  mt-bf16-l2-total @ mt-base-bf16-l2-rows @ - 0 max mt-req-bf16-l2-rows !
  mt-bf16-l3-total @ mt-base-bf16-l3-rows @ - 0 max mt-req-bf16-l3-rows !
  mt-rec-stats-refresh
  mt-rec-gate-total @ mt-base-rec-gate-total @ - 0 max mt-req-rec-gate-total !
  mt-rec-gate-fallback @ mt-base-rec-gate-fallback @ - 0 max mt-req-rec-gate-fallback !
  mt-rec-gate-guard @ mt-base-rec-gate-guard @ - 0 max mt-req-rec-gate-guard !
  mt-rec-gate-cert @ mt-base-rec-gate-cert @ - 0 max mt-req-rec-gate-cert !
  mt-rec-sig-total @ mt-base-rec-sig-total @ - 0 max mt-req-rec-sig-total !
  mt-rec-sig-fallback @ mt-base-rec-sig-fallback @ - 0 max mt-req-rec-sig-fallback ! ;

: mt-restore-bf16-binding ( -- )
  mt-bf16-overlaid @ 0= if exit then
  mt-bf16-mv-xt 0<> action-of op-matvec-bf16 mt-bf16-mv-xt = and if
    mt-save-bf16-mv ?dup if is op-matvec-bf16 then
  then
  mt-bf16-mm-xt 0<> action-of op-matmul-bf16 mt-bf16-mm-xt = and if
    mt-save-bf16-mm ?dup if is op-matmul-bf16 then
    mt-save-bf16-contract kernel-contract-bf16 /kernel-contract move
  then
  0 mt-bf16-overlaid ! ;

: mt-release-mapped ( -- )
  mt-mapped-buf mt-release-buffer
  0 to mt-mapped-buf
  0 mt-mapped-base !
  0 mt-mapped-size !
  0 mt-mapped-bytes ! ;

: mt-release-weights ( -- )
  mt-weight-count @ 0 ?do
    mt-weight-handle i cells + @ mt-release-buffer
    0 mt-weight-handle i cells + !
    0 mt-weight-key i cells + !
    0 mt-weight-dtype i cells + !
  loop
  0 mt-weight-count !  0 mt-weight-bytes !  0 mt-weight-gen ! ;

: mt-before-brain-unmap ( -- )
  mt-group-abort
  mt-release-mapped
  mt-release-weights
  0 mt-weight-gen ! ;

: mt-release-runtime ( -- )
  mt-group-abort
  mt-uninstall-group-hooks
  mt-restore-bf16-binding
  op-backend-hooks-reset
  contract-clear-metal-profile
  0 mt-ready !  0 metal-backend-active !  0 mt-prof-on !
  fbm-prof-free
  ['] noop is brain-before-unmap
  mt-release-mapped
  mt-release-weights
  gx-default-ctx ?dup if gx-ctx-destroy 0 to gx-default-ctx then
  mt-output mt-release-buffer       0 to mt-output       0 to mt-output-cap
  mt-input mt-release-buffer        0 to mt-input        0 to mt-input-cap
  mt-pipe-ssm-sigmoid-opt ['] mt-release catch if drop then 0 to mt-pipe-ssm-sigmoid-opt
  mt-pipe-ssm-gate-opt ['] mt-release catch if drop then 0 to mt-pipe-ssm-gate-opt
  mt-rec-stats mt-release-buffer    0 to mt-rec-stats
  mt-pipe-ssm-sigmoid mt-release    0 to mt-pipe-ssm-sigmoid
  mt-pipe-ssm-gate mt-release       0 to mt-pipe-ssm-gate
  mt-pipe-ssm-decay-from-g mt-release 0 to mt-pipe-ssm-decay-from-g
  mt-pipe-ssm-conv mt-release       0 to mt-pipe-ssm-conv
  mt-pipe-ssm-commit mt-release     0 to mt-pipe-ssm-commit
  mt-pipe-ssm-l2 mt-release         0 to mt-pipe-ssm-l2
  mt-pipe-ssm-delta mt-release      0 to mt-pipe-ssm-delta
  mt-pipe-ssm-norm mt-release       0 to mt-pipe-ssm-norm
  mt-pipe-probe-ftz mt-release      0 to mt-pipe-probe-ftz
  mt-pipe-rmsnorm mt-release        0 to mt-pipe-rmsnorm
  mt-pipe-vec-add mt-release        0 to mt-pipe-vec-add
  mt-pipe-quant-q8 mt-release       0 to mt-pipe-quant-q8
  mt-pipe-silu-exact mt-release     0 to mt-pipe-silu-exact
  mt-pipe-bf16-a7 ['] mt-release catch if drop then  0 to mt-pipe-bf16-a7
  mt-bf16-stats mt-release-buffer 0 to mt-bf16-stats
  mt-pipe-bf16-f32m mt-release      0 to mt-pipe-bf16-f32m
  mt-pipe-bf16-f32v mt-release      0 to mt-pipe-bf16-f32v
  mt-pipe-bf16-ddb4 mt-release      0 to mt-pipe-bf16-ddb4
  mt-pipe-bf16-dd mt-release        0 to mt-pipe-bf16-dd
  mt-pipe-bf16-a5 mt-release        0 to mt-pipe-bf16-a5
  mt-pipe-bf16-a6b4 mt-release      0 to mt-pipe-bf16-a6b4
  mt-pipe-bf16-a6 mt-release        0 to mt-pipe-bf16-a6
  mt-pipeline-sgmm-exp mt-release   0 to mt-pipeline-sgmm-exp
  mt-pipeline-simd-exp mt-release   0 to mt-pipeline-simd-exp
  mt-pipeline-opt-mm8 mt-release    0 to mt-pipeline-opt-mm8
  mt-pipeline-opt-mv16 mt-release   0 to mt-pipeline-opt-mv16
  mt-pipeline-opt-mm4 mt-release    0 to mt-pipeline-opt-mm4
  mt-pipeline-opt-mm2 mt-release    0 to mt-pipeline-opt-mm2
  mt-pipeline-opt-mm mt-release     0 to mt-pipeline-opt-mm
  mt-pipeline-opt-mv mt-release     0 to mt-pipeline-opt-mv
  mt-pipeline-batch mt-release      0 to mt-pipeline-batch
  mt-pipeline mt-release            0 to mt-pipeline
  mt-library mt-release             0 to mt-library
  mt-entry-rmsnorm-z mt-free        0 to mt-entry-rmsnorm-z
  mt-entry-ssm-sigmoid-opt-z mt-free 0 to mt-entry-ssm-sigmoid-opt-z
  mt-entry-ssm-gate-opt-z mt-free   0 to mt-entry-ssm-gate-opt-z
  mt-entry-ssm-sigmoid-z mt-free    0 to mt-entry-ssm-sigmoid-z
  mt-entry-ssm-gate-z mt-free       0 to mt-entry-ssm-gate-z
  mt-entry-ssm-decay-from-g-z mt-free 0 to mt-entry-ssm-decay-from-g-z
  mt-entry-ssm-conv-z mt-free       0 to mt-entry-ssm-conv-z
  mt-entry-ssm-commit-z mt-free     0 to mt-entry-ssm-commit-z
  mt-entry-ssm-l2-z mt-free         0 to mt-entry-ssm-l2-z
  mt-entry-ssm-delta-z mt-free      0 to mt-entry-ssm-delta-z
  mt-entry-ssm-norm-z mt-free       0 to mt-entry-ssm-norm-z
  mt-entry-probe-ftz-z mt-free      0 to mt-entry-probe-ftz-z
  mt-entry-vec-add-z mt-free        0 to mt-entry-vec-add-z
  mt-entry-quant-q8-z mt-free       0 to mt-entry-quant-q8-z
  mt-entry-silu-exact-z mt-free     0 to mt-entry-silu-exact-z
  mt-entry-bf16-a7-z mt-free        0 to mt-entry-bf16-a7-z
  mt-entry-bf16-f32m-z mt-free      0 to mt-entry-bf16-f32m-z
  mt-entry-bf16-f32v-z mt-free      0 to mt-entry-bf16-f32v-z
  mt-entry-bf16-ddb4-z mt-free      0 to mt-entry-bf16-ddb4-z
  mt-entry-bf16-dd-z mt-free        0 to mt-entry-bf16-dd-z
  mt-entry-bf16-a5-z mt-free        0 to mt-entry-bf16-a5-z
  mt-entry-bf16-a6b4-z mt-free      0 to mt-entry-bf16-a6b4-z
  mt-entry-bf16-a6-z mt-free        0 to mt-entry-bf16-a6-z
  mt-entry-sgmm-exp-z mt-free       0 to mt-entry-sgmm-exp-z
  mt-entry-simd-exp-z mt-free       0 to mt-entry-simd-exp-z
  mt-entry-opt-mm8-z mt-free        0 to mt-entry-opt-mm8-z
  mt-entry-opt-mv16-z mt-free       0 to mt-entry-opt-mv16-z
  mt-entry-opt-mm4-z mt-free        0 to mt-entry-opt-mm4-z
  mt-entry-opt-mm2-z mt-free        0 to mt-entry-opt-mm2-z
  mt-entry-opt-mm-z mt-free         0 to mt-entry-opt-mm-z
  mt-entry-opt-mv-z mt-free         0 to mt-entry-opt-mv-z
  mt-entry-batch-z mt-free          0 to mt-entry-batch-z
  mt-entry-z mt-free                0 to mt-entry-z
  mt-source-z mt-free               0 to mt-source-z
  mt-queue if mt-device mt-queue metal-close then
  0 to mt-queue  0 to mt-device ;

: metal-model-close ( -- )
  mt-release-runtime
  ['] fb-backend-release-none is fb-backend-release ;

: metal-stats-reset ( -- )
  0 mt-gpu-calls !      0 mt-gemv-calls !   0 mt-gemm-calls !
  0 mt-gpu-token-projections !
  0 mt-gpu-dispatches !
  0 mt-cmd-buffers !    0 mt-cmd-commits !
  0 mt-sync-waits !     0 mt-grouped-cmds !
  0 mt-overlapped-cmds ! 0 mt-input-uploads !
  0 mt-cpu-q8-calls !
  0 mt-q8opt-decode-calls ! 0 mt-q8opt-r2b8-calls !
  0 mt-q8opt-r4b4-calls ! 0 mt-q8opt-r4b8-calls ! 0 mt-q8opt-fallbacks !
  0 mt-bf16-a7-calls ! 0 mt-bf16-a7-fallbacks !
  0 mt-bf16-l2-total ! 0 mt-bf16-l3-total !
  0 mt-base-bf16-l2-rows ! 0 mt-base-bf16-l3-rows !
  0 mt-req-bf16-l2-rows ! 0 mt-req-bf16-l3-rows !
  0 mt-bf16-gpu-calls ! 0 mt-bf16-gemv-calls !
  0 mt-bf16-gemm-calls ! 0 mt-bf16-cpu-calls ! 0 mt-bf16-exec-us !
  0 mt-rec-gate-total ! 0 mt-rec-gate-fallback !
  0 mt-rec-gate-guard ! 0 mt-rec-gate-cert !
  0 mt-rec-sig-total ! 0 mt-rec-sig-fallback !
  0 mt-base-rec-gate-total ! 0 mt-base-rec-gate-fallback !
  0 mt-base-rec-gate-guard ! 0 mt-base-rec-gate-cert !
  0 mt-base-rec-sig-total ! 0 mt-base-rec-sig-fallback !
  0 mt-req-rec-gate-total ! 0 mt-req-rec-gate-fallback !
  0 mt-req-rec-gate-guard ! 0 mt-req-rec-gate-cert !
  0 mt-req-rec-sig-total ! 0 mt-req-rec-sig-fallback !
  0 mt-rec-gate-opt-calls ! 0 mt-rec-gate-host-fallbacks !
  0 mt-rec-sig-opt-calls ! 0 mt-rec-sig-host-fallbacks !
  mt-rec-stats 0<> if mt-rec-stats fbm-buffer-contents 32 0 fill then
  0 mt-gx-chains ! 0 mt-gx-saved-waits ! 0 mt-gx-barriers ! 0 mt-gx-sync-splits !
  gx-default-ctx ?dup if
    dup GX-OFF-DISPATCHES + @ mt-gx-seen-disp !
    GX-OFF-BARRIERS + @ mt-gx-seen-bar !
  else
    0 mt-gx-seen-disp !  0 mt-gx-seen-bar !
  then
  0 mt-nocopy-hits !    0 mt-copy-hits !
  0 mt-gpu-encode-us !  0 mt-gpu-commit-us !
  0 mt-gpu-wait-us !    0 mt-gpu-command-us !
  0 mt-gpu-exec-us !    0 mt-weight-upload-us !
  mt-req-clear ;

: mt-gx-sync-counters ( -- )
  gx-default-ctx ?dup 0= if exit then
  { ctx | d b }
  ctx GX-OFF-DISPATCHES + @ to d
  ctx GX-OFF-BARRIERS + @ to b
  d mt-gx-seen-disp @ - dup 0> if mt-gpu-dispatches +! else drop then
  b mt-gx-seen-bar @ - dup 0> if mt-gx-barriers +! else drop then
  d mt-gx-seen-disp !
  b mt-gx-seen-bar ! ;

: mt-time-us ( index -- us ) metal-timing 1000e f* fround f>s ;

: mt-record-success ( -- )
  0 mt-time-us mt-gpu-encode-us +!
  1 mt-time-us mt-gpu-commit-us +!
  2 mt-time-us mt-gpu-wait-us +!
  3 mt-time-us mt-gpu-command-us +!
  4 mt-time-us mt-gpu-exec-us +! ;

: mt-ensure-input ( bytes -- )
  { bytes | fresh }
  bytes mt-input-cap <= if exit then
  mt-device bytes 4096 max metal-buffer to fresh
  mt-input mt-release-buffer
  fresh to mt-input  bytes 4096 max to mt-input-cap ;

: mt-ensure-output ( bytes -- )
  { bytes | fresh }
  bytes mt-output-cap <= if exit then
  mt-device bytes 4096 max metal-buffer to fresh
  mt-output mt-release-buffer
  fresh to mt-output  bytes 4096 max to mt-output-cap ;

: mt-open-inner ( -- )
  metal-open to mt-queue to mt-device
  mt-device 16 metal-buffer to mt-bf16-stats
  mt-bf16-stats fbm-buffer-contents 16 0 fill
  mt-device 32 metal-buffer to mt-rec-stats
  mt-rec-stats fbm-buffer-contents 32 0 fill
  s" experiments/r003g2d-metal-recurrent-gating-optimization/metal/kernels.metal"
  load-shader to mt-source-z
  s" q8_0_projection_fused2"          >z to mt-entry-z
  s" q8_0_projection_fused2_b4"       >z to mt-entry-batch-z
  s" q8_0_projection_fused2_s32_r1"   >z to mt-entry-opt-mv-z
  s" q8_0_projection_fused2_t8_r4"    >z to mt-entry-opt-mm-z
  s" q8_0_projection_fused2_t8_r2_b8" >z to mt-entry-opt-mm2-z
  s" q8_0_projection_fused2_t8_r4_b4" >z to mt-entry-opt-mm4-z
  s" q8_0_projection_fused2_s32_r1_u16" >z to mt-entry-opt-mv16-z
  s" q8_0_projection_fused2_t8_r4_b8"   >z to mt-entry-opt-mm8-z
  s" q8_0_projection_simd_fast_r4"    >z to mt-entry-simd-exp-z
  s" q8_0_projection_sgmm_f32_exp"    >z to mt-entry-sgmm-exp-z
  s" bf16_a6_strict_dd_cert_s8"       >z to mt-entry-bf16-a6-z
  s" bf16_a7_strict_dd_cert_s8_v4"    >z to mt-entry-bf16-a7-z
  s" bf16_a6_strict_dd_cert_s8_b4"    >z to mt-entry-bf16-a6b4-z
  s" bf16_a5_strict_s8_u32"           >z to mt-entry-bf16-a5-z
  s" bf16_b1_dd_tree_s8"              >z to mt-entry-bf16-dd-z
  s" bf16_b1_dd_tree_s8_b4"           >z to mt-entry-bf16-ddb4-z
  s" bf16_c1_f32_gemv_s32"            >z to mt-entry-bf16-f32v-z
  s" bf16_c2_f32_gemm_t8_r4_b4"       >z to mt-entry-bf16-f32m-z
  s" silu_mul_f32_exact"              >z to mt-entry-silu-exact-z
  s" quantize_f32_q8_0_exact"         >z to mt-entry-quant-q8-z
  s" vec_add_f32_exact"               >z to mt-entry-vec-add-z
  s" rmsnorm_f32_exact"               >z to mt-entry-rmsnorm-z
  s" ssm_sigmoid_f32_exact"           >z to mt-entry-ssm-sigmoid-z
  s" ssm_gate_decay_f32_exact"        >z to mt-entry-ssm-gate-z
  s" ssm_gate_decay_f32_opt"          >z to mt-entry-ssm-gate-opt-z
  s" ssm_sigmoid_f32_opt"             >z to mt-entry-ssm-sigmoid-opt-z
  s" ssm_decay_from_g_exact"          >z to mt-entry-ssm-decay-from-g-z
  s" ssm_conv1d_silu_f32_exact"       >z to mt-entry-ssm-conv-z
  s" ssm_conv1d_commit_hist"          >z to mt-entry-ssm-commit-z
  s" ssm_l2_norm_f32_exact"           >z to mt-entry-ssm-l2-z
  s" ssm_delta_f32_exact"             >z to mt-entry-ssm-delta-z
  s" rmsnorm_head_f32_exact"          >z to mt-entry-ssm-norm-z
  s" probe_ftz_f32"                   >z to mt-entry-probe-ftz-z
  mt-device mt-source-z 0 metal-library to mt-library
  mt-device mt-library mt-entry-z           metal-pipeline to mt-pipeline
  mt-device mt-library mt-entry-batch-z     metal-pipeline to mt-pipeline-batch
  mt-device mt-library mt-entry-opt-mv-z    metal-pipeline to mt-pipeline-opt-mv
  mt-device mt-library mt-entry-opt-mm-z    metal-pipeline to mt-pipeline-opt-mm
  mt-device mt-library mt-entry-opt-mm2-z   metal-pipeline to mt-pipeline-opt-mm2
  mt-device mt-library mt-entry-opt-mm4-z   metal-pipeline to mt-pipeline-opt-mm4
  mt-device mt-library mt-entry-opt-mv16-z ['] metal-pipeline catch if 0 then to mt-pipeline-opt-mv16
  mt-device mt-library mt-entry-opt-mm8-z   ['] metal-pipeline catch if 0 then to mt-pipeline-opt-mm8
  mt-device mt-library mt-entry-simd-exp-z  metal-pipeline to mt-pipeline-simd-exp
  mt-device mt-library mt-entry-sgmm-exp-z  metal-pipeline to mt-pipeline-sgmm-exp
  mt-device mt-library mt-entry-bf16-a6-z   metal-pipeline to mt-pipe-bf16-a6
  mt-device mt-library mt-entry-bf16-a7-z ['] metal-pipeline catch if 0 then to mt-pipe-bf16-a7
  mt-device mt-library mt-entry-bf16-a6b4-z metal-pipeline to mt-pipe-bf16-a6b4
  mt-device mt-library mt-entry-bf16-a5-z   metal-pipeline to mt-pipe-bf16-a5
  mt-device mt-library mt-entry-bf16-dd-z   metal-pipeline to mt-pipe-bf16-dd
  mt-device mt-library mt-entry-bf16-ddb4-z metal-pipeline to mt-pipe-bf16-ddb4
  mt-device mt-library mt-entry-bf16-f32v-z metal-pipeline to mt-pipe-bf16-f32v
  mt-device mt-library mt-entry-bf16-f32m-z metal-pipeline to mt-pipe-bf16-f32m
  mt-device mt-library mt-entry-silu-exact-z metal-pipeline to mt-pipe-silu-exact
  mt-device mt-library mt-entry-quant-q8-z   metal-pipeline to mt-pipe-quant-q8
  mt-device mt-library mt-entry-vec-add-z    metal-pipeline to mt-pipe-vec-add
  mt-device mt-library mt-entry-rmsnorm-z    metal-pipeline to mt-pipe-rmsnorm
  mt-device mt-library mt-entry-ssm-sigmoid-z metal-pipeline to mt-pipe-ssm-sigmoid
  mt-device mt-library mt-entry-ssm-gate-z    metal-pipeline to mt-pipe-ssm-gate
  mt-device mt-library mt-entry-ssm-gate-opt-z ['] metal-pipeline catch if 0 then to mt-pipe-ssm-gate-opt
  mt-device mt-library mt-entry-ssm-sigmoid-opt-z ['] metal-pipeline catch if 0 then to mt-pipe-ssm-sigmoid-opt
  mt-device mt-library mt-entry-ssm-decay-from-g-z metal-pipeline to mt-pipe-ssm-decay-from-g
  mt-device mt-library mt-entry-ssm-conv-z    metal-pipeline to mt-pipe-ssm-conv
  mt-device mt-library mt-entry-ssm-commit-z  metal-pipeline to mt-pipe-ssm-commit
  mt-device mt-library mt-entry-ssm-l2-z      metal-pipeline to mt-pipe-ssm-l2
  mt-device mt-library mt-entry-ssm-delta-z   metal-pipeline to mt-pipe-ssm-delta
  mt-device mt-library mt-entry-ssm-norm-z    metal-pipeline to mt-pipe-ssm-norm
  mt-device mt-library mt-entry-probe-ftz-z   metal-pipeline to mt-pipe-probe-ftz
  mt-device gx-ctx-create to gx-default-ctx
  mt-run-arith-probe
  MT-DEFAULT-INPUT-CAP mt-ensure-input
  MT-DEFAULT-OUTPUT-CAP mt-ensure-output
  mt-init-mode-env
  mt-group-reset-fields
  brain-gen-id @ mt-weight-gen !
  metal-stats-reset
  1 mt-ready !
  ['] mt-before-brain-unmap is brain-before-unmap
  ['] metal-model-close is fb-backend-release ;

: mt-open ( -- )
  mt-ready @ if exit then
  ['] mt-open-inner catch ?dup if
    >r mt-release-runtime r> throw
  then ;

: metal-device$ ( -- addr len )
  mt-device if mt-device metal-device-name else s" none" then ;

: mt-check-brain ( -- )
  brain-open? 0= if s" metal: no open Brain" exception throw then
  mt-weight-gen @ brain-gen-id @ = if exit then
  mt-group-abort
  mt-release-mapped
  mt-release-weights
  brain-gen-id @ mt-weight-gen ! ;

: mt-ensure-mapped ( -- )
  mt-weight-mode @ 0= if exit then
  brain-open? 0= if exit then
  mt-check-brain
  mt-mapped-buf 0<> if
    mt-mapped-base @ brain-map-addr @ =
    mt-mapped-size @ brain-map-size @ = and if exit then
    mt-group-abort
    mt-release-mapped
  then
  mt-device brain-map-addr @ brain-map-size @ metal-buffer-wrap-nocopy
  dup to mt-mapped-buf
  fbm-buffer-allocated-size mt-mapped-bytes !
  brain-map-addr @ mt-mapped-base !
  brain-map-size @ mt-mapped-size !
  ['] mt-before-brain-unmap is brain-before-unmap ;

: mt-find-weight ( W M K dtype -- idx )
  { W M K dt | found }
  -1 to found
  mt-weight-count @ 0 ?do
    mt-weight-key i cells + @ W =
    mt-weight-m i cells + @ M = and
    mt-weight-k i cells + @ K = and
    mt-weight-dtype i cells + @ dt = and if i to found then
  loop
  found ;

: mt-cache-weight ( W M K dtype -- buffer )
  { W M K dt | idx bytes handle started }
  W M K dt mt-find-weight to idx
  idx 0>= if mt-weight-handle idx cells + @ exit then
  mt-weight-count @ MT-MAX-WEIGHTS >= if
    s" metal: weight cache capacity exceeded" exception throw
  then
  dt MT-DTYPE-F32 = if M K * 4 * else
    dt MT-DTYPE-BF16 = if M K * 2 * else K 5 rshift 34 * M * then
  then to bytes
  utime drop to started
  mt-device bytes 1 max metal-buffer to handle
  bytes 0> if W handle fbm-buffer-contents bytes move then
  utime drop started - mt-weight-upload-us +!
  mt-weight-count @ to idx
  W mt-weight-key idx cells + !
  M mt-weight-m idx cells + !
  K mt-weight-k idx cells + !
  dt mt-weight-dtype idx cells + !
  handle mt-weight-handle idx cells + !
  idx 1+ mt-weight-count !
  bytes mt-weight-bytes +!
  handle ;

: mt-resolve-weight ( W M K -- buf offset )
  { W M K | bytes base off }
  mt-weight-mode @ 0<> if
    mt-ensure-mapped
    mt-mapped-buf 0<> if
      mt-mapped-base @ to base
      K 5 rshift 34 * M * to bytes
      W base >= if
        W base - to off
        off bytes + mt-mapped-size @ <=
        off 3 and 0= and if
          1 mt-nocopy-hits +!
          mt-mapped-buf off exit
        then
      then
    then
  then
  1 mt-copy-hits +!
  W M K MT-DTYPE-Q8 mt-cache-weight 0 ;

: mt-resolve-weight-bf16 ( W M K -- buf offset )
  { W M K | bytes base off }
  mt-weight-mode @ 0<> if
    mt-ensure-mapped
    mt-mapped-buf 0<> if
      mt-mapped-base @ to base
      M K * 2 * to bytes
      W base >= if
        W base - to off
        off bytes + mt-mapped-size @ <=
        off 3 and 0= and if
          1 mt-nocopy-hits +!
          mt-mapped-buf off exit
        then
      then
    then
  then
  1 mt-copy-hits +!
  W M K MT-DTYPE-BF16 mt-cache-weight 0 ;

\ Resolve read-only F32 vector (e.g. RMSNorm weight) zero-copy from mmap.
\   Data stack:  ( W count -- buf offset )
\   FP stack:    ( -- )
: mt-resolve-weight-f32 ( W count -- buf offset )
  { W cnt | bytes base off }
  mt-weight-mode @ 0<> if
    mt-ensure-mapped
    mt-mapped-buf 0<> if
      mt-mapped-base @ to base
      cnt 4 * to bytes
      W base >= if
        W base - to off
        off bytes + mt-mapped-size @ <=
        off 3 and 0= and if
          1 mt-nocopy-hits +!
          mt-mapped-buf off exit
        then
      then
    then
  then
  1 mt-copy-hits +!
  W 1 cnt MT-DTYPE-F32 mt-cache-weight 0 ;

\ Q8_0 dispatch selector (unchanged from R003.F.2)
: mt-select-dispatch ( B M -- pipeline gx gy tx )
  { B M | kid }
  mt-kernel-id @ to kid
  kid MT-KERN-Q8OPT = if
    B 1 = mt-pipeline-opt-mv16 0<> and if
      mt-pipeline-opt-mv16   M 32 *              1               128
      exit
    then
    MT-KERN-OPT to kid
  then
  kid MT-KERN-OPT = if
    B 1 = if
      mt-pipeline-opt-mv   M 32 *              1               128
    else
      B 4 < if
        mt-pipeline-opt-mm2  M 15 + 16 / 64 *  B 7 + 8 /        64
      else
        mt-pipeline-opt-mm4  M 31 + 32 / 64 *  B 3 + 4 /        64
      then
    then
    exit
  then
  kid MT-KERN-OPT-F1 = if
    B 1 = if
      mt-pipeline-opt-mv   M 32 *              1               128
    else
      mt-pipeline-opt-mm   M 15 + 16 / 32 *    B                64
    then
    exit
  then
  kid MT-KERN-SGMM-EXP = if
    B 1 = if
      mt-pipeline-opt-mv   M 32 *              1               128
    else
      mt-pipeline-sgmm-exp M 31 + 32 / 128 *   B 15 + 16 /     128
    then
    exit
  then
  kid MT-KERN-B4 = if
    B 1 > if
      mt-pipeline-batch    M                   B 3 + 4 /        64
    else
      mt-pipeline          M                   B                64
    then
    exit
  then
  kid MT-KERN-SIMD-EXP = if
    mt-pipeline-simd-exp   M 3 + 4 / 32 *      B               128
    exit
  then
  mt-pipeline              M                   B                64 ;

\ R003.G.2B shape/batch-aware Q8_0 dispatch (q8opt selector).
\ Decode: strict 16-block unroll s32_r1_u16. Prefill B=32 large-M/K:
\ existing qualified r4_b8; B=2..3 r2_b8; other B r4_b4. Missing
\ optimized pipelines fall back to the incumbent dispatch and count.
: mt-select-dispatch-k ( B M K -- pipeline gx gy tx )
  { B M K | kid }
  mt-kernel-id @ to kid
  kid MT-KERN-Q8OPT = if
    B 1 = if
      mt-pipeline-opt-mv16 0<> if
        1 mt-q8opt-decode-calls +!
        mt-pipeline-opt-mv16   M 32 *              1               128 exit
      then
      1 mt-q8opt-fallbacks +!
      mt-pipeline-opt-mv     M 32 *              1               128 exit
    then
    B 4 < if
      1 mt-q8opt-r2b8-calls +!
      mt-pipeline-opt-mm2  M 15 + 16 / 64 *  B 7 + 8 /        64 exit
    then
    B 32 = M 1024 >= and K 4096 >= and if
      mt-pipeline-opt-mm8 0<> if
        1 mt-q8opt-r4b8-calls +!
        mt-pipeline-opt-mm8  M 31 + 32 / 64 *  B 7 + 8 /      64 exit
      then
      1 mt-q8opt-fallbacks +!
    then
    1 mt-q8opt-r4b4-calls +!
    mt-pipeline-opt-mm4  M 31 + 32 / 64 *  B 3 + 4 /        64 exit
  then
  B M mt-select-dispatch ;

\ Shape-specific BF16 offload predicate.
: mt-bf16-use-gpu? ( B M -- flag )
  { B M | bm }
  mt-bf16-mode @ to bm
  bm MT-BF16-OFF = if false exit then
  bm MT-BF16-STRICT = bm MT-BF16-DD-EXP = or bm MT-BF16-F32-EXP = or if true exit then
  bm MT-BF16-OUTPUT = if M 65536 >= exit then
  bm MT-BF16-QKV = if M 65536 < exit then
  bm MT-BF16-AUTO = if
    M 65536 >= if true exit then
    M 8192 >= B 16 >= and if true exit then
    false exit
  then
  false ;

\ R003.G.2C BF16 kernel selector: a7 domain (Q/K/V, M < 65536); the
\ incumbent dispatch is used for every other shape and whenever the
\ optimized pipeline is unavailable (counted as a7 fallback).
: mt-bf16-a7-wanted? ( B M -- flag )
  { B M | k }
  mt-bf16-kernel-id @ to k
  k MT-BF16K-A7 <> k MT-BF16K-A7ALL <> and if false exit then
  M 65536 < ;

: mt-bf16-a7-use? ( B M -- flag )
  mt-bf16-a7-wanted? mt-pipe-bf16-a7 0<> and ;

\ BF16 dispatch selector.
: mt-select-dispatch-bf16 ( B M -- pipeline gx gy tx )
  { B M | bm }
  3 mt-bf16-nbuf !
  B M mt-bf16-a7-use? if
    4 mt-bf16-nbuf !
    1 mt-bf16-a7-calls +!
    mt-pipe-bf16-a7  M 15 + 16 / 128 *  B  128
    exit
  then
  B M mt-bf16-a7-wanted? if 1 mt-bf16-a7-fallbacks +! then
  mt-bf16-mode @ to bm
  bm MT-BF16-DD-EXP = if
    B 8 >= if
      mt-pipe-bf16-ddb4  M 15 + 16 / 128 *  B 3 + 4 /  128
    else
      mt-pipe-bf16-dd    M 15 + 16 / 128 *  B          128
    then
    exit
  then
  bm MT-BF16-F32-EXP = if
    B 2 >= if
      mt-pipe-bf16-f32m  M 3 + 4 / 7 + 8 / 64 *  B 3 + 4 /  64
    else
      mt-pipe-bf16-f32v  M 3 + 4 / 128 *         B          128
    then
    exit
  then
  B 16 >= M 65536 < and if
    mt-pipe-bf16-a6b4  M 15 + 16 / 128 *  B 3 + 4 /  128
  else
    mt-pipe-bf16-a6    M 15 + 16 / 128 *  B          128
  then ;

\ ---------------------------------------------------------------------------
\ Grouped command buffer lifecycle words (incumbent / graph=0 / fallback)
\ ---------------------------------------------------------------------------
: mt-group-begin ( -- )
  mt-grp-state @ 2 = if
    mt-group-abort
    s" metal: group-begin called while previous group is still committed" exception throw
  then
  1 mt-grp-depth +! ;

: mt-group-commit ( -- )
  mt-grp-state @ 1 <> if exit then
  mt-grp-count @ 0= if mt-group-abort exit then
  mt-grp-handle ['] metal-group-commit catch ?dup if
    >r mt-group-abort r> throw
  then
  2 mt-grp-state !
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  mt-grp-count @ 1 > if 1 mt-grouped-cmds +! then
  utime drop mt-grp-commit-utime ! ;

: mt-copy-upload ( src dst bytes -- )
  { src dst bytes }
  bytes 0<= if exit then
  mt-prof-on @ if
    utime drop { t0 }
    src dst bytes move
    0 bytes utime drop t0 - 1000 * fbm-prof-record-transfer
  else
    src dst bytes move
  then ;

: mt-copy-download ( src dst bytes -- )
  { src dst bytes }
  bytes 0<= if exit then
  mt-prof-on @ if
    utime drop { t0 }
    src dst bytes move
    1 bytes utime drop t0 - 1000 * fbm-prof-record-transfer
  else
    src dst bytes move
  then ;

: mt-group-wait ( -- )
  mt-grp-depth @ 0> if -1 mt-grp-depth +! then
  mt-grp-state @ 0= if exit then
  mt-grp-state @ 1 = if mt-group-commit then
  mt-grp-handle ['] metal-group-wait catch ?dup if
    >r mt-group-abort r> throw
  then
  mt-record-success
  1 mt-sync-waits +!
  mt-grp-count @ 1 = if
    mt-grp-commit-utime @ 0> if 1 mt-overlapped-cmds +! then
  then
  mt-grp-count @ 0 ?do
    mt-output fbm-buffer-contents mt-grp-off i cells + @ +
    mt-grp-dst i cells + @
    mt-grp-bytes i cells + @
    mt-copy-download
  loop
  mt-grp-handle metal-group-release
  mt-group-reset-fields ;

: mt-group-flush-if-open ( -- )
  mt-grp-state @ 1 = if
    mt-group-commit
    mt-group-wait
    1 mt-grp-depth +!
  then ;

: mt-group-ensure-open ( -- )
  mt-grp-handle 0<> if exit then
  mt-queue metal-group-begin to mt-grp-handle
  1 mt-grp-state !
  0 mt-grp-count !
  0 mt-grp-in-used !
  0 mt-grp-out-used !
  0 mt-grp-last-x !
  0 mt-grp-last-b !
  0 mt-grp-last-k !
  -1 mt-grp-last-dtype !
  0 mt-grp-last-in-off ! ;

: mt-project-sync ( W X Y B M K -- )
  { W X Y B M K | weight woff }
  W M K mt-resolve-weight to woff to weight
  K 5 rshift 34 * B * to mt-input-bytes
  B M * 4 * to mt-output-bytes
  mt-input-bytes mt-ensure-input
  mt-output-bytes mt-ensure-output
  X mt-input fbm-buffer-contents mt-input-bytes mt-copy-upload
  1 mt-input-uploads +!
  weight    mt-handles 0 cells + !
  mt-input  mt-handles 1 cells + !
  mt-output mt-handles 2 cells + !
  woff      mt-offsets 0 cells + !
  0         mt-offsets 1 cells + !
  0         mt-offsets 2 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!
  1 mt-gpu-calls +!
  B mt-gpu-token-projections +!
  1 mt-gpu-dispatches +!
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  mt-prof-on @ if 11 fbm-prof-set-next-label then
  mt-queue  B M K mt-select-dispatch-k  { pipe gx gy tx }
  pipe mt-handles mt-offsets 3 mt-params 16
  gx gy 1 tx 1 1 metal-dispatch-offsets
  mt-record-success
  mt-output fbm-buffer-contents Y mt-output-bytes mt-copy-download ;

: mt-project-grouped ( W X Y B M K -- )
  { W X Y B M K | weight woff in-bytes out-bytes in-off out-off slot }
  mt-grp-state @ 2 = if
    mt-group-abort
    s" metal: cannot enqueue projection while previous group is committed" exception throw
  then
  K 5 rshift 34 * B * to in-bytes
  B M * 4 * to out-bytes
  mt-grp-count @ MT-GROUP-MAX-OPS >=
  mt-grp-in-used @ in-bytes mt-align256 + mt-input-cap > or
  mt-grp-out-used @ out-bytes mt-align256 + mt-output-cap > or
  if mt-group-flush-if-open then
  mt-grp-handle 0= if
    in-bytes mt-align256 mt-ensure-input
    out-bytes mt-align256 mt-ensure-output
  then
  W M K mt-resolve-weight to woff to weight
  mt-group-ensure-open
  mt-prof-on @ if
    mt-grp-count @ 0> if 1 else 2 then mt-grp-handle swap fbm-group-set-label
  then
  mt-grp-count @ 0>
  mt-grp-last-dtype @ MT-DTYPE-Q8 = and
  mt-grp-last-x @ X = and
  mt-grp-last-b @ B = and
  mt-grp-last-k @ K = and
  if
    mt-grp-last-in-off @ to in-off
  else
    mt-grp-in-used @ to in-off
    X mt-input fbm-buffer-contents in-off + in-bytes mt-copy-upload
    1 mt-input-uploads +!
    in-off in-bytes mt-align256 + mt-grp-in-used !
    MT-DTYPE-Q8 mt-grp-last-dtype !
    X mt-grp-last-x !  B mt-grp-last-b !  K mt-grp-last-k !
    in-off mt-grp-last-in-off !
  then
  mt-grp-out-used @ to out-off
  out-off out-bytes mt-align256 + mt-grp-out-used !

  weight    mt-handles 0 cells + !
  mt-input  mt-handles 1 cells + !
  mt-output mt-handles 2 cells + !
  woff      mt-offsets 0 cells + !
  in-off    mt-offsets 1 cells + !
  out-off   mt-offsets 2 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!

  mt-grp-count @ to slot
  Y         mt-grp-dst slot cells + !
  out-off   mt-grp-off slot cells + !
  out-bytes mt-grp-bytes slot cells + !

  mt-grp-handle  B M K mt-select-dispatch-k { pipe gx gy tx }
  pipe mt-handles mt-offsets 3 mt-params 16
  gx gy 1 tx 1 1 ['] metal-group-encode catch ?dup if
    >r mt-group-abort r> throw
  then
  slot 1+ mt-grp-count !
  1 mt-gpu-calls +!
  B mt-gpu-token-projections +!
  1 mt-gpu-dispatches +! ;

Variable mbs-woff 0 Value mbs-weight
Variable mbs-in   Variable mbs-out
0 Value mbs-pipe  Variable mbs-gx  Variable mbs-gy  Variable mbs-tx
: mt-project-bf16-sync ( W X Y B M K -- )
  { W X Y B M K }
  W M K mt-resolve-weight-bf16 mbs-woff ! to mbs-weight
  B K * 4 * mbs-in !
  B M * 4 * mbs-out !
  mbs-in @ mt-ensure-input
  mbs-out @ mt-ensure-output
  mbs-in @ 0> if X mt-input fbm-buffer-contents mbs-in @ mt-copy-upload 1 mt-input-uploads +! then
  mbs-weight mt-b16-handles 0 cells + !
  mt-input   mt-b16-handles 1 cells + !
  mt-output  mt-b16-handles 2 cells + !
  mt-bf16-stats mt-b16-handles 3 cells + !
  mbs-woff @ mt-b16-offsets 0 cells + !
  0          mt-b16-offsets 1 cells + !
  0          mt-b16-offsets 2 cells + !
  0          mt-b16-offsets 3 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!  M mt-params 12 + l!
  1 mt-bf16-gpu-calls +!
  1 mt-gpu-dispatches +!
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  mt-prof-on @ if M 65536 >= if 8 else 9 then fbm-prof-set-next-label then
  B M mt-select-dispatch-bf16 mbs-tx ! mbs-gy ! mbs-gx ! to mbs-pipe
  mt-queue mbs-pipe mt-b16-handles mt-b16-offsets mt-bf16-nbuf @ mt-params 16
  mbs-gx @ mbs-gy @ 1 mbs-tx @ 1 1 metal-dispatch-offsets
  mt-record-success
  4 mt-time-us mt-bf16-exec-us +!
  mbs-out @ 0> if mt-output fbm-buffer-contents Y mbs-out @ mt-copy-download then ;

Variable mbg-woff 0 Value mbg-weight
Variable mbg-in   Variable mbg-out  Variable mbg-ioff  Variable mbg-ooff  Variable mbg-slot
0 Value mbg-pipe  Variable mbg-gx   Variable mbg-gy    Variable mbg-tx
: mt-project-bf16-grouped ( W X Y B M K -- )
  { W X Y B M K }
  mt-grp-state @ 2 = if
    mt-group-abort
    s" metal: cannot enqueue BF16 projection while previous group is committed" exception throw
  then
  B K * 4 * mbg-in !
  B M * 4 * mbg-out !
  mt-grp-count @ MT-GROUP-MAX-OPS >=
  mt-grp-in-used @ mbg-in @ mt-align256 + mt-input-cap > or
  mt-grp-out-used @ mbg-out @ mt-align256 + mt-output-cap > or
  if mt-group-flush-if-open then
  mt-grp-handle 0= if
    mbg-in @ mt-align256 mt-ensure-input
    mbg-out @ mt-align256 mt-ensure-output
  then
  W M K mt-resolve-weight-bf16 mbg-woff ! to mbg-weight
  mt-group-ensure-open
  mt-prof-on @ if mt-grp-handle 9 fbm-group-set-label then
  mt-grp-count @ 0>
  mt-grp-last-dtype @ MT-DTYPE-BF16 = and
  mt-grp-last-x @ X = and
  mt-grp-last-b @ B = and
  mt-grp-last-k @ K = and
  if
    mt-grp-last-in-off @ mbg-ioff !
  else
    mt-grp-in-used @ mbg-ioff !
    mbg-in @ 0> if
      X mt-input fbm-buffer-contents mbg-ioff @ + mbg-in @ mt-copy-upload
      1 mt-input-uploads +!
    then
    mbg-ioff @ mbg-in @ mt-align256 + mt-grp-in-used !
    MT-DTYPE-BF16 mt-grp-last-dtype !
    X mt-grp-last-x !  B mt-grp-last-b !  K mt-grp-last-k !
    mbg-ioff @ mt-grp-last-in-off !
  then
  mt-grp-out-used @ mbg-ooff !
  mbg-ooff @ mbg-out @ mt-align256 + mt-grp-out-used !

  mbg-weight mt-b16-handles 0 cells + !
  mt-input   mt-b16-handles 1 cells + !
  mt-output  mt-b16-handles 2 cells + !
  mt-bf16-stats mt-b16-handles 3 cells + !
  mbg-woff @ mt-b16-offsets 0 cells + !
  mbg-ioff @ mt-b16-offsets 1 cells + !
  mbg-ooff @ mt-b16-offsets 2 cells + !
  0          mt-b16-offsets 3 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!  M mt-params 12 + l!

  mt-grp-count @ mbg-slot !
  Y          mt-grp-dst   mbg-slot @ cells + !
  mbg-ooff @ mt-grp-off   mbg-slot @ cells + !
  mbg-out @  mt-grp-bytes mbg-slot @ cells + !

  B M mt-select-dispatch-bf16 mbg-tx ! mbg-gy ! mbg-gx ! to mbg-pipe
  mt-grp-handle mbg-pipe mt-b16-handles mt-b16-offsets mt-bf16-nbuf @ mt-params 16
  mbg-gx @ mbg-gy @ 1 mbg-tx @ 1 1 ['] metal-group-encode catch ?dup if
    >r mt-group-abort r> throw
  then
  mbg-slot @ 1+ mt-grp-count !
  1 mt-bf16-gpu-calls +!
  1 mt-gpu-dispatches +! ;

: mt-project ( W X Y B M K -- )
  { W X Y B M K }
  B 0= M 0= or if exit then
  K 0> K 31 and 0= and 0= if
    s" metal: Q8_0 K must be a positive multiple of 32" exception throw
  then
  mt-ready @ 0= if s" metal: backend is not initialized" exception throw then
  mt-check-brain
  mt-grouping-enabled @ mt-grp-depth @ 0> and if
    W X Y B M K mt-project-grouped
  else
    mt-grp-state @ 2 = if
      mt-group-abort
      s" metal: sync projection attempted while async group is committed" exception throw
    then
    W X Y B M K mt-project-sync
  then ;

: mt-project-bf16 ( W X Y B M K -- )
  { W X Y B M K }
  B 0= M 0= or if exit then
  K 0= if Y B M * 4 * 0 fill exit then
  mt-ready @ 0= if s" metal: backend is not initialized" exception throw then
  mt-check-brain
  mt-bf16-group-qkv? mt-grp-depth @ 0> and M 65536 < and if
    W X Y B M K mt-project-bf16-grouped
  else
    mt-grp-state @ 2 = if
      mt-group-abort
      s" metal: sync BF16 projection attempted while async group is committed" exception throw
    then
    W X Y B M K mt-project-bf16-sync
  then ;

: (metal-gemv) ( W X Y M K -- )
  { W X Y M K }
  M 0< K 0< or if s" metal: negative dimension" exception throw then
  M 0= if exit then
  kernel-contract-q8 1 M K W contract-check-dispatch
  1 mt-gemv-calls +!
  W X Y 1 M K mt-project ;

: (metal-gemm) ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  B 0= M 0= or if exit then
  kernel-contract-q8 B M K W contract-check-dispatch
  1 mt-gemm-calls +!
  W X Y B M K mt-project ;

: (metal-bf16-gemv) ( W X Y M K -- )
  { W X Y M K }
  M 0< K 0< or if s" metal: negative BF16 dimension" exception throw then
  M 0= if exit then
  1 M mt-bf16-use-gpu? if
    1 mt-bf16-gemv-calls +!
    W X Y 1 M K mt-project-bf16
  else
    1 mt-bf16-cpu-calls +!
    W X Y M K mt-save-bf16-mv execute
  then ;

: (metal-bf16-gemm) ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  B 0= M 0= or if exit then
  B M mt-bf16-use-gpu? if
    1 mt-bf16-gemm-calls +!
    W X Y B M K mt-project-bf16
  else
    1 mt-bf16-cpu-calls +!
    W X Y B M K mt-save-bf16-mm execute
  then ;

\ ---------------------------------------------------------------------------
\ Replaceable operation compatibility predicates (never silently bypass!)
\ ---------------------------------------------------------------------------
: mt-ffn-silu-ok? ( -- flag )
  action-of op-silu-mul { xt }
  s" silu-mul-f32" find-name ?dup if name>interpret xt = if true exit then then
  s" silu-mul-f32-forth-neon" find-name ?dup if name>interpret xt = if true exit then then
  s" pool-silu-mul" find-name ?dup if name>interpret xt = if true exit then then
  false ;

: mt-ffn-quant-ok? ( -- flag )
  action-of op-quant-q8_0 { xt }
  action-of op-quant-q8_0-batch ['] quantize-f32>q8_0-batch-default <> if false exit then
  s" quantize-f32>q8_0-scalar" find-name ?dup if name>interpret xt = if true exit then then
  s" quantize-f32>q8_0-forth-neon" find-name ?dup if name>interpret xt = if true exit then then
  false ;

: mt-vec-add-ok? ( -- flag )
  action-of op-vec-add { xt }
  s" vec-add-f32" find-name ?dup if name>interpret xt = if true exit then then
  s" vec-add-f32-forth-neon" find-name ?dup if name>interpret xt = if true exit then then
  s" pool-vec-add" find-name ?dup if name>interpret xt = if true exit then then
  false ;

: mt-rmsnorm-ok? ( -- flag )
  action-of op-rmsnorm { xt }
  s" rms-norm-f32" find-name ?dup if name>interpret xt = if true exit then then
  s" rms-norm-f32-forth-neon" find-name ?dup if name>interpret xt = if true exit then then
  false ;

: mt-bf16-bindings-ok? ( -- flag )
  bf16-act-reference? if false exit then
  mt-bf16-mode @ MT-BF16-OFF = if true exit then
  mt-bf16-approx-mode? if false exit then
  action-of op-matvec-bf16 ['] (metal-bf16-gemv) =
  action-of op-matmul-bf16 ['] (metal-bf16-gemm) = and ;

\ ---------------------------------------------------------------------------
\ R003.F.4A Bounded GPU-Resident FFN Chain (`op-ffn-chain`, graph=1 & fallback)
\ ---------------------------------------------------------------------------
Variable mfc-tu   Variable mfc-tg   Variable mfc-td
Variable mfc-post Variable mfc-down Variable mfc-b
Variable mfc-d    Variable mfc-ff   Variable mfc-blk  Variable mfc-pos
0 Value mfc-wup   Variable mfc-oup
0 Value mfc-wgt   Variable mfc-ogt
0 Value mfc-wdn   Variable mfc-odn
0 Value mfc-pipe  Variable mfc-gx   Variable mfc-gy  Variable mfc-tx

: mt-ffn-chain-eligible? ( -- flag )
  mt-graph-enabled @ 0= if false exit then
  mt-ready @ 0= if false exit then
  gx-default-ctx 0= if false exit then
  mt-grp-state @ 0<> if false exit then
  gx-default-ctx GX-OFF-STATE + @ GX-IDLE <> if false exit then
  mt-kernel-id @ { kid }
  kid MT-KERN-OPT <> kid MT-KERN-OPT-F1 <> and kid MT-KERN-B1 <> and kid MT-KERN-Q8OPT <> and if false exit then
  mfc-b @ dup 1 < swap MT-MAX-QUALIFIED-BATCH > or if false exit then
  mfc-d @ dup 0<= swap 31 and 0<> or if false exit then
  mfc-ff @ dup 0<= swap 31 and 0<> or if false exit then
  mfc-tu @ brain-tensor-type 8 <> if false exit then
  mfc-tg @ brain-tensor-type 8 <> if false exit then
  mfc-td @ brain-tensor-type 8 <> if false exit then
  action-of op-matvec-q8_0 ['] (metal-gemv) <> if false exit then
  action-of op-matmul-q8_0 ['] (metal-gemm) <> if false exit then
  mt-ffn-silu-ok? 0= if false exit then
  mt-ffn-quant-ok? ;

\ Shared targeted mid-chain observation/intervention split helper (all 8 taps!).
\ Returns true if a sync split occurred, false otherwise.
\   Data stack:  ( ctx tap slot B rowlen blk pos label reopen? -- split? )
Variable tsp-ctx  Variable tsp-tap  Variable tsp-slot  Variable tsp-b
Variable tsp-len  Variable tsp-blk  Variable tsp-pos   Variable tsp-lbl  Variable tsp-reopen

: mt-tap-maybe-split ( ctx tap slot B rowlen blk pos label reopen? -- split? )
  tsp-reopen ! tsp-lbl ! tsp-pos ! tsp-blk ! tsp-len ! tsp-b ! tsp-slot ! tsp-tap ! tsp-ctx !
  tsp-ctx @ tsp-tap @ tsp-blk @ tsp-pos @ tsp-b @ gx-tap-obs-match? { obsm }
  tsp-ctx @ tsp-tap @ tsp-blk @ tsp-pos @ tsp-b @ gx-tap-int-match? { intm }
  tsp-tap @ GX-TAP-SWIGLU = tsp-b @ 1 = and
  action-of q35-ffn-act-hook ['] 2drop <> and { hkm }
  obsm intm or hkm or 0= if false exit then

  tsp-b @ tsp-len @ * { nelem }
  tsp-ctx @ GX-OFF-OP-CNT + @ 0<> { need-sync? }
  need-sync? if
    tsp-ctx @ gx-sync
    mt-record-success
    mt-gx-sync-counters
    1 mt-cmd-buffers +!
    1 mt-cmd-commits +!
    1 mt-sync-waits +!
    1 mt-gx-sync-splits +!
  then
  obsm if
    tsp-ctx @ tsp-slot @ nelem gx-obs-capture
  then
  intm if
    tsp-ctx @ tsp-slot @ nelem gx-obs-capture
    tsp-ctx @ GX-OFF-INT-POS + @ { cp }
    tsp-b @ 0 ?do
      cp -1 = cp tsp-pos @ i + = or if
        tsp-ctx @ tsp-ctx @ GX-OFF-OBS-BUF + @ i tsp-len @ * 4 * + tsp-len @ gx-apply-int
      then
    loop
    tsp-ctx @ tsp-slot @ tsp-ctx @ GX-OFF-OBS-BUF + @ nelem 4 * gx-upload-slot
    1 mt-input-uploads +!
  then
  hkm if
    tsp-ctx @ tsp-slot @ nelem gx-obs-capture
    tsp-ctx @ GX-OFF-OBS-BUF + @ nelem q35-ffn-act-hook
    tsp-ctx @ tsp-slot @ tsp-ctx @ GX-OFF-OBS-BUF + @ nelem 4 * gx-upload-slot
    1 mt-input-uploads +!
  then
  need-sync? tsp-reopen @ and if
    tsp-ctx @ tsp-lbl @ gx-begin
  then
  need-sync? ;

: mt-ffn-chain ( tu tg td post down B d ff blk pos -- handled? )
  mfc-pos ! mfc-blk ! mfc-ff ! mfc-d ! mfc-b !
  mfc-down ! mfc-post ! mfc-td ! mfc-tg ! mfc-tu !
  mt-ffn-chain-eligible? 0= if false exit then
  mt-check-brain
  gx-default-ctx { ctx }
  mfc-b @ mfc-d @ * { nd }
  mfc-b @ mfc-ff @ * { nf }
  mfc-b @ mfc-d @ 5 rshift 34 * * { q8d }
  mfc-b @ mfc-ff @ 5 rshift 34 * * { q8f }

  mfc-tu @ brain-tensor-data drop mfc-ff @ mfc-d @ mt-resolve-weight mfc-oup ! to mfc-wup
  mfc-tg @ brain-tensor-data drop mfc-ff @ mfc-d @ mt-resolve-weight mfc-ogt ! to mfc-wgt
  mfc-td @ brain-tensor-data drop mfc-d @ mfc-ff @ mt-resolve-weight mfc-odn ! to mfc-wdn

  ctx GX-SLOT-IN-Q8     q8d    gx-ensure-slot
  ctx GX-SLOT-UP        nf 4 * gx-ensure-slot
  ctx GX-SLOT-GATE      nf 4 * gx-ensure-slot
  ctx GX-SLOT-SWIGLU    nf 4 * gx-ensure-slot
  ctx GX-SLOT-SWIGLU-Q8 q8f    gx-ensure-slot
  ctx GX-SLOT-OUT       nd 4 * gx-ensure-slot

  ctx GX-SLOT-IN-F32 mfc-post @ nd 4 * gx-upload-slot
  1 mt-input-uploads +!

  ctx 12 gx-begin
  ctx mt-pipe-quant-q8 GX-SLOT-IN-F32 GX-SLOT-IN-Q8 nd gx-rec-quant-q8

  mfc-b @ mfc-ff @ mfc-d @ mt-select-dispatch-k mfc-tx ! mfc-gy ! mfc-gx ! to mfc-pipe
  ctx mfc-pipe mfc-gx @ mfc-gy @ mfc-tx @
  mfc-wup mfc-oup @ GX-SLOT-IN-Q8 GX-SLOT-UP mfc-b @ mfc-ff @ mfc-d @ gx-rec-q8-proj
  ctx mfc-pipe mfc-gx @ mfc-gy @ mfc-tx @
  mfc-wgt mfc-ogt @ GX-SLOT-IN-Q8 GX-SLOT-GATE mfc-b @ mfc-ff @ mfc-d @ gx-rec-q8-proj

  ctx mt-pipe-silu-exact GX-SLOT-GATE GX-SLOT-UP GX-SLOT-SWIGLU nf gx-rec-silu-mul

  ctx GX-TAP-SWIGLU GX-SLOT-SWIGLU mfc-b @ mfc-ff @ mfc-blk @ mfc-pos @ 12 true
  mt-tap-maybe-split { split? }

  ctx mt-pipe-quant-q8 GX-SLOT-SWIGLU GX-SLOT-SWIGLU-Q8 nf gx-rec-quant-q8

  mfc-b @ mfc-d @ mfc-ff @ mt-select-dispatch-k mfc-tx ! mfc-gy ! mfc-gx ! to mfc-pipe
  ctx mfc-pipe mfc-gx @ mfc-gy @ mfc-tx @
  mfc-wdn mfc-odn @ GX-SLOT-SWIGLU-Q8 GX-SLOT-OUT mfc-b @ mfc-d @ mfc-ff @ gx-rec-q8-proj

  ctx gx-sync
  mt-record-success
  mt-gx-sync-counters
  ctx GX-SLOT-OUT mfc-down @ nd 4 * gx-download-slot

  3 mt-gpu-calls +!
  mfc-b @ 1 = if 3 mt-gemv-calls +! else 3 mt-gemm-calls +! then
  mfc-b @ 3 * mt-gpu-token-projections +!
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  1 mt-grouped-cmds +!
  1 mt-gx-chains +!
  split? 0= if 1 mt-gx-saved-waits +! then
  true ;

\ ---------------------------------------------------------------------------
\ R003.F.4B Connected Layer Chains (MT-GRAPH-LAYER = 2)
\   op-layer-pre    : [deferred prev FFN + res2] -> attn_norm -> pre-projections -> SYNC
\   op-layer-post   : out_proj -> res1 -> post_norm -> FFN -> res2 -> [defer open!]
\   op-final-norm   : [deferred last FFN + res2] -> output_norm -> [defer for logits!]
\   op-final-logits : [deferred output_norm] -> output.weight -> FINAL SYNC
\   op-graph-flush  : drain any open deferred chain cleanly to GX-IDLE
\ ---------------------------------------------------------------------------

: mt-layer-graph-eligible? ( B -- flag )
  { B }
  mt-graph-enabled @ dup MT-GRAPH-LAYER <> swap MT-GRAPH-REC <> and if false exit then
  mt-device-arith-ok @ 0= if false exit then
  mt-ready @ 0= if false exit then
  gx-default-ctx 0= if false exit then
  mt-grp-state @ 0<> if false exit then
  mt-grouping-enabled @ 0= if false exit then
  mt-kernel-id @ { kid }
  kid MT-KERN-OPT <> kid MT-KERN-OPT-F1 <> and kid MT-KERN-B1 <> and kid MT-KERN-Q8OPT <> and if false exit then
  B dup 1 < swap MT-MAX-QUALIFIED-BATCH > or if false exit then
  q35-d-model @ dup 0<= swap 31 and 0<> or if false exit then
  q35-d-ff @ dup 0<= swap 31 and 0<> or if false exit then
  action-of op-matvec-q8_0 ['] (metal-gemv) <> if false exit then
  action-of op-matmul-q8_0 ['] (metal-gemm) <> if false exit then
  mt-ffn-silu-ok? 0= if false exit then
  mt-ffn-quant-ok? 0= if false exit then
  mt-vec-add-ok? 0= if false exit then
  mt-rmsnorm-ok? 0= if false exit then
  mt-bf16-bindings-ok? ;

\ Pre-size all 16 per-context arena slots while `ctx` is GX-IDLE so no slot
\ is ever reallocated while a command buffer is open.
: mt-ensure-layer-slots ( ctx B -- )
  { ctx B | d ff qdim kvdim cdim vdim nv nk sk key_dim nh kmax }
  q35-d-model @ to d
  q35-d-ff @ to ff
  q35-n-head @ q35-hd @ * to qdim
  q35-n-kv @ q35-hd @ * to kvdim
  q35r-conv-dim @ to cdim
  q35r-value-dim @ to vdim
  q35r-n-v @ to nv
  q35r-n-k @ to nk
  q35r-s-k @ to sk
  nk sk * to key_dim
  q35r-kernel @ 1- 0 max to nh
  d qdim max vdim max to kmax
  ctx GX-SLOT-IN-F32    B d * 4 *                    gx-ensure-slot
  ctx GX-SLOT-IN-Q8     B kmax 5 rshift 34 * *       gx-ensure-slot
  ctx GX-SLOT-UP        B ff * 4 *                   gx-ensure-slot
  ctx GX-SLOT-GATE      B ff * 4 *                   gx-ensure-slot
  ctx GX-SLOT-SWIGLU    B ff * 4 *                   gx-ensure-slot
  ctx GX-SLOT-SWIGLU-Q8 B ff 5 rshift 34 * *         gx-ensure-slot
  ctx GX-SLOT-OUT       B d * 4 *                    gx-ensure-slot
  ctx GX-SLOT-X         B d * 4 *                    gx-ensure-slot
  ctx GX-SLOT-RES       B d * 4 *                    gx-ensure-slot
  ctx GX-SLOT-NORM      B d * 4 *                    gx-ensure-slot
  ctx GX-SLOT-GATED     B qdim vdim max * 4 *        gx-ensure-slot
  ctx GX-SLOT-PRE0      B qdim 2 * cdim max * 4 *    gx-ensure-slot
  ctx GX-SLOT-PRE1      B kvdim vdim max * 4 *       gx-ensure-slot
  ctx GX-SLOT-PRE2      B kvdim nv max * 4 *         gx-ensure-slot
  ctx GX-SLOT-PRE3      B nv * 4 *                   gx-ensure-slot
  ctx GX-SLOT-CONV      B cdim * 4 *                 gx-ensure-slot
  ctx GX-SLOT-CONV-NH   cdim nh * 4 *                gx-ensure-slot
  ctx GX-SLOT-QK        B key_dim 2 * * 4 *          gx-ensure-slot
  ctx GX-SLOT-BETA      B nv * 4 *                   gx-ensure-slot
  ctx GX-SLOT-G         B nv * 4 *                   gx-ensure-slot
  ctx GX-SLOT-DECAY     B nv * 8 *                   gx-ensure-slot
  ctx GX-SLOT-SSM-ATTN  B vdim * 4 *                 gx-ensure-slot
  ctx GX-SLOT-SSM-NORM  B vdim * 4 *                 gx-ensure-slot
  ctx GX-SLOT-RMS-FLAGS 256                          gx-ensure-slot
  ctx GX-SLOT-LOGITS    q35m-vocab-v @ 4 *           gx-ensure-slot ;

\ Flush any open deferred GPU command buffer cleanly to GX-IDLE.
: mt-drop-empty-group ( ctx -- )
  dup GX-OFF-STATE + @ GX-OPEN =
  over GX-OFF-OP-CNT + @ 0= and if
    dup GX-OFF-GROUP + @ ?dup if metal-group-release then
    0 over GX-OFF-GROUP + !
    GX-IDLE over GX-OFF-STATE + !
    0 over GX-OFF-DIRTY-R + !
    0 over GX-OFF-DIRTY-W + !
    0 over GX-OFF-OP-CNT + !
  then drop ;

: mt-graph-flush ( -- )
  gx-default-ctx ?dup 0= if exit then
  { ctx }
  ctx GX-OFF-STATE + @ GX-IDLE = ctx GX-OFF-DEFERRED + @ 0= and
  ctx GX-OFF-PRE-OPEN + @ 0= and ctx GX-OFF-GATED-OPEN + @ 0= and if exit then
  ctx mt-drop-empty-group
  ctx gx-sync
  mt-record-success
  mt-gx-sync-counters
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  1 mt-grouped-cmds +!
  ctx GX-OFF-FINAL-NORM + @ 0<> ctx GX-OFF-FINAL-DST + @ 0<> and if
    ctx GX-SLOT-NORM ctx GX-OFF-FINAL-DST + @ q35-d-model @ 4 * gx-download-slot
  else
    ctx GX-OFF-X-VALID + @ 0<> ctx GX-OFF-X-HOST + @ 0<> and if
      ctx GX-SLOT-X ctx GX-OFF-X-HOST + @
      ctx GX-OFF-X-B + @ ctx GX-OFF-X-D + @ * 4 * gx-download-slot
    then
  then
  ctx gx-clear-stream-state ;

\ Ensure host buffer `ctx.x-host` contains the latest GPU-resident residual stream
\ before falling back to CPU execution (e.g. F16 FFN blocks on 0.8B).
: mt-materialize-x ( -- )
  mt-graph-flush
  gx-default-ctx ?dup 0= if exit then
  { ctx }
  ctx GX-OFF-X-VALID + @ 0<> ctx GX-OFF-X-HOST + @ 0<> and if
    ctx GX-SLOT-X ctx GX-OFF-X-HOST + @
    ctx GX-OFF-X-B + @ ctx GX-OFF-X-D + @ * 4 * gx-download-slot
  then
  ctx gx-clear-stream-state ;
\ Helper: determine GPU dispatch kind for a projection tensor: 0=CPU, 1=Q8_0, 2=BF16.
: mt-proj-gpu-kind ( tid B -- kind )
  { tid B | ty m }
  tid 0< if 0 exit then
  tid brain-tensor-type to ty
  ty 8 = if 1 exit then
  ty 30 = if
    tid 1 brain-tensor-ne to m
    B m mt-bf16-use-gpu? if 2 else 0 then exit
  then
  0 ;

Variable mlp-inp  Variable mlp-xnorm  Variable mlp-b  Variable mlp-blk  Variable mlp-pos  Variable mlp-full
Create mlp-outs  4 cells allot
Create mlp-tids  4 cells allot
Create mlp-kinds 4 cells allot
Create mlp-ms    4 cells allot
0 Value mlp-wb  Variable mlp-wo
0 Value mlp-pipe  Variable mlp-gx  Variable mlp-gy  Variable mlp-tx

\ R003.G.2C: graph BF16 projection with the a7 kernel (4-bound-buffer
\ form: weights, input slot, output slot, device cascade counters).
: mt-gx-rec-bf16-proj-a7 ( ctx pipe gx gy tx wbuf woff is os B M K -- )
  gxq-k ! gxq-m ! gxq-b ! gxq-os ! gxq-is ! gxq-woff ! gxq-wb !
  gxq-tx ! gxq-gy ! gxq-gx ! gxq-pipe ! gxq-ctx !
  gxq-b @ 0= gxq-m @ 0= or if exit then
  gxq-ctx @ gxq-is @ gx-check-slot  gxq-ctx @ gxq-os @ gx-check-slot
  gxq-ctx @ gxq-is @ gx-bit gxq-os @ gx-bit gx-hazard-check
  gxq-ctx @ GX-OP-BF16-PROJ gxq-is @ gx-bit gxq-os @ gx-bit
  TIER-FUSED2 gxq-b @ gxq-m @ gxq-k @ gx-log-op
  gxq-wb @                          gx-handles 0 cells + !
  gxq-ctx @ gxq-is @ gx-slot-buf    gx-handles 1 cells + !
  gxq-ctx @ gxq-os @ gx-slot-buf    gx-handles 2 cells + !
  mt-bf16-stats                     gx-handles 3 cells + !
  gxq-woff @                        gx-offsets 0 cells + !
  0                                 gx-offsets 1 cells + !
  0                                 gx-offsets 2 cells + !
  0                                 gx-offsets 3 cells + !
  gx-params 16 0 fill
  gxq-b @ gx-params l!  gxq-m @ gx-params 4 + l!  gxq-k @ gx-params 8 + l!  gxq-m @ gx-params 12 + l!
  gxq-ctx @ GX-OFF-GROUP + @ gxq-pipe @ gx-handles gx-offsets 4 gx-params 16
  gxq-gx @ gxq-gy @ 1 gxq-tx @ 1 1 ['] metal-group-encode catch ?dup if
    >r gxq-ctx @ gx-abort r> throw
  then
  1 gxq-ctx @ GX-OFF-DISPATCHES + +! ;

\ Encode one pre-projection slot j (0..3) onto open `ctx`.
: mt-encode-pre-slot ( ctx j -- )
  { ctx j | tid kind M K oslot }
  mlp-tids j cells + @ to tid
  mlp-kinds j cells + @ to kind
  kind 0= if exit then
  tid 0 brain-tensor-ne to K
  tid 1 brain-tensor-ne to M
  M mlp-ms j cells + !
  GX-SLOT-PRE0 j + to oslot
  kind 1 = if
    tid brain-tensor-data drop M K mt-resolve-weight mlp-wo ! to mlp-wb
    mlp-b @ M K mt-select-dispatch-k mlp-tx ! mlp-gy ! mlp-gx ! to mlp-pipe
    ctx mlp-pipe mlp-gx @ mlp-gy @ mlp-tx @
    mlp-wb mlp-wo @ GX-SLOT-IN-Q8 oslot mlp-b @ M K gx-rec-q8-proj
    1 mt-gpu-calls +!
    mlp-b @ 1 = if 1 mt-gemv-calls +! else 1 mt-gemm-calls +! then
    mlp-b @ mt-gpu-token-projections +!
  else
    tid brain-tensor-data drop M K mt-resolve-weight-bf16 mlp-wo ! to mlp-wb
    mlp-b @ M mt-select-dispatch-bf16 mlp-tx ! mlp-gy ! mlp-gx ! to mlp-pipe
    mt-bf16-nbuf @ 4 = if
      ctx mlp-pipe mlp-gx @ mlp-gy @ mlp-tx @
      mlp-wb mlp-wo @ GX-SLOT-NORM oslot mlp-b @ M K mt-gx-rec-bf16-proj-a7
    else
      ctx mlp-pipe mlp-gx @ mlp-gy @ mlp-tx @
      mlp-wb mlp-wo @ GX-SLOT-NORM oslot mlp-b @ M K gx-rec-bf16-proj
    then
    1 mt-bf16-gpu-calls +!
    mlp-b @ 1 = if 1 mt-bf16-gemv-calls +! else 1 mt-bf16-gemm-calls +! then
  then ;

\ Run remaining CPU pre-projections (kind == 0) using host `xnorm`.
: mt-run-cpu-pre-slots ( -- )
  mlp-b @ 1 = if q35-prep-reset else q35-bprep-reset then
  4 0 ?do
    mlp-tids i cells + @ { tid }
    tid 0>= mlp-kinds i cells + @ 0= and if
      mlp-b @ 1 = if
        tid mlp-xnorm @ mlp-outs i cells + @ q35-gemv-shared
      else
        tid mlp-xnorm @ mlp-outs i cells + @ mlp-b @ q35-gemm-shared
      then
    then
  loop ;


\ ---------------------------------------------------------------------------
\ R003.F.4C.3 GPU-resident linear-attention chain (graph=3)
\ ---------------------------------------------------------------------------
 Variable mlc-qkv Variable mlc-z Variable mlc-beta Variable mlc-alpha Variable mlc-gated
Variable mlc-b Variable mlc-blk Variable mlc-pos Variable mlc-ctx
Variable mlc-conv-wbuf Variable mlc-conv-woff
Variable mlc-dt-wbuf   Variable mlc-dt-woff
Variable mlc-a-wbuf    Variable mlc-a-woff
Variable mlc-norm-wbuf Variable mlc-norm-woff
Variable mpo-gpu-gated

: mt-xt-named? ( xt ca cu -- flag )
  { xt sa su }
  sa su find-name ?dup if name>interpret xt = else drop false then ;

: mt-rec-bindings-ok? ( -- flag )
  action-of op-ssm-delta { xd }
  xd s" ssm-delta-f32-native" mt-xt-named?
  xd s" ssm-delta-f32"        mt-xt-named? or
  xd s" pool-ssm-delta"       mt-xt-named? or 0= if false exit then
  action-of op-ssm-conv { xc }
  xc s" ssm-conv-f32-forth-neon" mt-xt-named?
  xc s" ssm-conv-f32"            mt-xt-named? or
  xc s" pool-ssm-conv"           mt-xt-named? or 0= if false exit then
  action-of op-ssm-l2 { xl2 }
  xl2 s" ssm-l2-f32" mt-xt-named? 0= if false exit then
  action-of op-ssm-sigmoid { xsig }
  xsig s" ssm-sigmoid-f32" mt-xt-named? 0= if false exit then
  action-of op-ssm-gate { xgate }
  xgate s" ssm-gate-f32" mt-xt-named? 0= if false exit then
  action-of q35r-conv-hook ['] 2drop <> if false exit then
  mt-ffn-silu-ok? 0= if false exit then
  mt-rmsnorm-ok? ;

: mt-rec-eligible-dims? ( -- flag )
  q35r-ready @ 0= if false exit then
  q35r-s-k @ 128 <> if false exit then
  q35r-n-v @ 0<= q35r-n-k @ 0<= or if false exit then
  q35r-n-v @ q35r-n-k @ mod 0<> if false exit then
  q35r-conv-dim @ 0<= if false exit then
  q35r-kernel @ 1 < if false exit then
  q35r-n-linear @ 0<= if false exit then
  true ;

: mt-rec-core-eligible? ( B blk pos -- flag )
  { B blk pos }
  mt-graph-enabled @ MT-GRAPH-REC <> if false exit then
  mt-ready @ 0= if false exit then
  gx-default-ctx 0= if false exit then
  mt-device-arith-ok @ 0= if false exit then
  mt-grouping-enabled @ 0= if false exit then
  mt-grp-state @ 0<> if false exit then
  B dup 1 < swap MT-MAX-QUALIFIED-BATCH > or if false exit then
  blk 0< blk q35-n-layer @ >= or if false exit then
  blk q35-full? if false exit then
  mt-rec-eligible-dims? 0= if false exit then
  q35r-valid @ 0= if false exit then
  q35r-sig-matches? 0= if false exit then
  mt-rec-bindings-ok? 0= if false exit then
  action-of op-matvec-q8_0 ['] (metal-gemv) <> if false exit then
  action-of op-matmul-q8_0 ['] (metal-gemm) <> if false exit then
  mt-ffn-quant-ok? 0= if false exit then
  mt-vec-add-ok? 0= if false exit then
  mt-bf16-bindings-ok? ;

: mt-rec-ensure-state ( -- )
  { | ctx nlin cdim nh nv nk sk need-ensure? owner }
  q35r-ready @ 0= if exit then
  gx-default-ctx 0= if exit then
  gx-default-ctx to ctx
  q35r-n-linear @ to nlin
  q35r-conv-dim @ to cdim
  q35r-kernel @ 1- 0 max to nh
  q35r-n-v @ to nv
  q35r-n-k @ to nk
  q35r-s-k @ to sk
  ctx GX-OFF-REC-STATE-BUF + @ 0=
  ctx GX-OFF-REC-NLAYER + @ nlin <> or
  ctx GX-OFF-REC-CDIM + @ cdim <> or
  ctx GX-OFF-REC-NH + @ nh <> or
  ctx GX-OFF-REC-NV + @ nv <> or
  ctx GX-OFF-REC-NK + @ nk <> or
  ctx GX-OFF-REC-SK + @ sk <> or to need-ensure?
  ctx gx-rec-owner to owner
  owner GX-REC-GPU = need-ensure? 0= and if exit then
  owner GX-REC-BOTH-CLEAN = need-ensure? 0= and if exit then
  ctx GX-OFF-STATE + @ GX-IDLE <> if
    s" metal: cannot prepare recurrent state while group is open" exception throw
  then
  need-ensure? if
    ctx nlin cdim nh nv nk sk gx-rec-ensure
  then
  mt-fault-rec-upload @ 0<> if
    s" metal: injected recurrent state upload failure" exception throw
  then
  ctx q35r-conv-base q35r-rec-base gx-rec-upload-from-cpu
  1 mt-rec-state-uploads +! ;

: mt-rec-state-sync ( -- )
  { | ctx }
  gx-default-ctx 0= if exit then
  gx-default-ctx to ctx
  ctx GX-OFF-REC-STATE-BUF + @ 0= if exit then
  q35r-ready @ 0= if ctx gx-rec-mark-cpu exit then
  ctx mt-drop-empty-group
  ctx gx-rec-owner GX-REC-GPU = if
    mt-fault-rec-download @ 0<> if
      s" metal: injected recurrent state download failure" exception throw
    then
    ctx q35r-conv-base q35r-rec-base gx-rec-download-to-cpu
    1 mt-rec-state-downloads +!
  then
  ctx gx-rec-mark-cpu ;

: mt-rec-state-reset ( -- )
  gx-default-ctx ?dup 0= if exit then
  { ctx }
  ctx GX-OFF-REC-STATE-BUF + @ 0= if exit then
  ctx GX-OFF-STATE + @ GX-IDLE <> if ctx gx-abort then
  ctx gx-rec-zero ;

: mt-rec-state-invalidate ( -- )
  gx-default-ctx ?dup if gx-rec-invalidate then ;

: mt-rec-resolve-weights ( -- )
  { | blk nv sk conv_dim kernel }
  mlc-blk @ to blk
  q35r-n-v @ to nv
  q35r-s-k @ to sk
  q35r-conv-dim @ to conv_dim
  q35r-kernel @ to kernel
  blk 10 s" ssm_conv1d.weight" q35r-rtid brain-tensor-data drop
    conv_dim kernel * mt-resolve-weight-f32
    mlc-conv-woff ! mlc-conv-wbuf !
  blk 11 s" ssm_dt.bias" q35r-rtid brain-tensor-data drop
    nv mt-resolve-weight-f32 mlc-dt-woff ! mlc-dt-wbuf !
  blk 12 s" ssm_a" q35r-rtid brain-tensor-data drop
    nv mt-resolve-weight-f32 mlc-a-woff ! mlc-a-wbuf !
  blk 13 s" ssm_norm.weight" q35r-rtid brain-tensor-data drop
    sk mt-resolve-weight-f32 mlc-norm-woff ! mlc-norm-wbuf ! ;

: mt-rec-tap ( tap slot rowlen -- )
  { tap slot rowlen }
  mlc-ctx @ tap slot mlc-b @ rowlen mlc-blk @ mlc-pos @ 14 true
  mt-tap-maybe-split drop ;

\ R003.G.2D optimized recurrent recorders (stats bindings).
Variable gxrso-ctx Variable gxrso-pipe Variable gxrso-rs Variable gxrso-os Variable gxrso-count Variable gxrso-stats Variable gxrso-soff
: gx-rec-ssm-sigmoid-opt ( ctx pipe raw-slot out-slot count stats stats-off -- )
  gxrso-soff ! gxrso-stats ! gxrso-count ! gxrso-os ! gxrso-rs ! gxrso-pipe ! gxrso-ctx !
  gxrso-count @ 0<= if exit then
  gxrso-ctx @ gxrso-rs @ gx-check-slot  gxrso-ctx @ gxrso-os @ gx-check-slot
  gxrso-ctx @ gxrso-rs @ gx-bit gxrso-os @ gx-bit gx-hazard-check
  gxrso-ctx @ GX-OP-SSM-SIGMOID gxrso-rs @ gx-bit gxrso-os @ gx-bit TIER-SCALAR 1 gxrso-count @ 1 gx-log-op
  gxrso-ctx @ gxrso-rs @ gx-slot-buf gx-handles 0 cells + !
  gxrso-ctx @ gxrso-os @ gx-slot-buf gx-handles 1 cells + !
  gxrso-stats @ gx-handles 2 cells + !
  0 gx-offsets 0 cells + !
  0 gx-offsets 1 cells + !
  gxrso-soff @ gx-offsets 2 cells + !
  gx-params 16 0 fill  gxrso-count @ gx-params l!
  gxrso-count @ 127 + 128 / 128 * { gx }
  gxrso-ctx @ GX-OFF-GROUP + @ gxrso-pipe @ gx-handles gx-offsets 3 gx-params 16
  gx 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r gxrso-ctx @ gx-abort r> throw
  then
  1 gxrso-ctx @ GX-OFF-DISPATCHES + +! ;

Variable gxrgo-ctx Variable gxrgo-pipe Variable gxrgo-al Variable gxrgo-db Variable gxrgo-do
Variable gxrgo-ab Variable gxrgo-ao Variable gxrgo-gs Variable gxrgo-ds Variable gxrgo-b Variable gxrgo-nv Variable gxrgo-stats
: gx-rec-ssm-gate-decay-opt ( ctx pipe alpha-slot dtb-buf dtb-off a-buf a-off g-slot dec-slot B n-v stats -- )
  gxrgo-stats ! gxrgo-nv ! gxrgo-b ! gxrgo-ds ! gxrgo-gs ! gxrgo-ao ! gxrgo-ab ! gxrgo-do ! gxrgo-db ! gxrgo-al ! gxrgo-pipe ! gxrgo-ctx !
  gxrgo-b @ gxrgo-nv @ * { tot }
  tot 0<= if exit then
  gxrgo-ctx @ gxrgo-al @ gx-check-slot
  gxrgo-ctx @ gxrgo-gs @ gx-check-slot
  gxrgo-ctx @ gxrgo-ds @ gx-check-slot
  gxrgo-ctx @ gxrgo-al @ gx-bit gxrgo-gs @ gx-bit gxrgo-ds @ gx-bit or gx-hazard-check
  gxrgo-ctx @ GX-OP-SSM-GATE gxrgo-al @ gx-bit gxrgo-gs @ gx-bit gxrgo-ds @ gx-bit or
  TIER-SCALAR gxrgo-b @ gxrgo-nv @ 1 gx-log-op
  gxrgo-ctx @ gxrgo-al @ gx-slot-buf gx-handles 0 cells + !
  gxrgo-db @ gx-handles 1 cells + !
  gxrgo-ab @ gx-handles 2 cells + !
  gxrgo-ctx @ gxrgo-gs @ gx-slot-buf gx-handles 3 cells + !
  gxrgo-ctx @ gxrgo-ds @ gx-slot-buf gx-handles 4 cells + !
  gxrgo-stats @ gx-handles 5 cells + !
  0 gx-offsets 0 cells + !
  gxrgo-do @ gx-offsets 1 cells + !
  gxrgo-ao @ gx-offsets 2 cells + !
  0 gx-offsets 3 cells + !
  0 gx-offsets 4 cells + !
  0 gx-offsets 5 cells + !
  gx-params 16 0 fill
  gxrgo-b @ gx-params l!  gxrgo-nv @ gx-params 4 + l!
  gxrgo-ctx @ GX-OFF-GROUP + @ gxrgo-pipe @ gx-handles gx-offsets 6 gx-params 16
  tot 127 + 128 / 128 * 1 1 128 1 1 ['] metal-group-encode catch ?dup if
    >r gxrgo-ctx @ gx-abort r> throw
  then
  1 gxrgo-ctx @ GX-OFF-DISPATCHES + +! ;

: mt-rec-opt-wanted? ( -- flag ) mt-rec-kernel-id @ MT-RECK-OPT = ;
: mt-rec-gate-use-opt? ( -- flag ) mt-rec-opt-wanted? mt-pipe-ssm-gate-opt 0<> and ;
: mt-rec-sig-use-opt? ( -- flag ) mt-rec-opt-wanted? mt-pipe-ssm-sigmoid-opt 0<> and ;

: mt-rec-encode-core ( -- )
  { | ctx B blk nv nk sk key_dim value_dim conv_dim kernel nh slot
      hist_off state_off g-int? }
  mlc-ctx @ to ctx
  mlc-b @ to B
  mlc-blk @ to blk
  q35r-n-v @ to nv
  q35r-n-k @ to nk
  q35r-s-k @ to sk
  nk sk * to key_dim
  nv sk * to value_dim
  q35r-conv-dim @ to conv_dim
  q35r-kernel @ to kernel
  kernel 1- to nh
  blk q35r-slot to slot
  slot conv_dim * nh * 4 * to hist_off
  slot nv * sk * sk * 4 * to state_off
  mt-rec-resolve-weights

  \ 1. beta = sigmoid(beta_pre); tap BETA
  mt-rec-sig-use-opt? if
    1 mt-rec-sig-opt-calls +!
    ctx mt-pipe-ssm-sigmoid-opt GX-SLOT-PRE2 GX-SLOT-BETA B nv * mt-rec-stats 16 gx-rec-ssm-sigmoid-opt
  else
    mt-rec-opt-wanted? if 1 mt-rec-sig-host-fallbacks +! then
    ctx mt-pipe-ssm-sigmoid GX-SLOT-PRE2 GX-SLOT-BETA B nv * gx-rec-ssm-sigmoid
  then
  GX-TAP-SSM-BETA GX-SLOT-BETA nv mt-rec-tap

  \ 2. gate/decay; tap G (recompute decay after a G intervention)
  mt-rec-gate-use-opt? if
    1 mt-rec-gate-opt-calls +!
    ctx mt-pipe-ssm-gate-opt GX-SLOT-PRE3
      mlc-dt-wbuf @ mlc-dt-woff @ mlc-a-wbuf @ mlc-a-woff @
      GX-SLOT-G GX-SLOT-DECAY B nv mt-rec-stats gx-rec-ssm-gate-decay-opt
  else
    mt-rec-opt-wanted? if 1 mt-rec-gate-host-fallbacks +! then
    ctx mt-pipe-ssm-gate GX-SLOT-PRE3
      mlc-dt-wbuf @ mlc-dt-woff @ mlc-a-wbuf @ mlc-a-woff @
      GX-SLOT-G GX-SLOT-DECAY B nv gx-rec-ssm-gate-decay
  then
  ctx GX-TAP-SSM-G blk mlc-pos @ B gx-tap-int-match? to g-int?
  GX-TAP-SSM-G GX-SLOT-G nv mt-rec-tap
  g-int? if
    ctx mt-pipe-ssm-decay-from-g GX-SLOT-G GX-SLOT-DECAY B nv *
    gx-rec-ssm-decay-from-g
  then

  \ 3. causal Conv1D + SiLU + persistent history; taps PRE-CONV/POST-CONV
  GX-TAP-PRE-CONV GX-SLOT-PRE0 conv_dim mt-rec-tap
  ctx mt-pipe-ssm-conv GX-SLOT-PRE0 hist_off
    mlc-conv-wbuf @ mlc-conv-woff @
    GX-SLOT-CONV GX-SLOT-CONV-NH B conv_dim kernel gx-rec-ssm-conv1d
  GX-TAP-POST-CONV GX-SLOT-CONV conv_dim mt-rec-tap
  nh 0> if
    ctx mt-pipe-ssm-commit GX-SLOT-CONV-NH hist_off conv_dim nh *
    gx-rec-ssm-commit-hist
  then

  \ 4. per-head L2 norm; tap QK
  ctx mt-pipe-ssm-l2 GX-SLOT-CONV GX-SLOT-QK B conv_dim nk sk
  q35r-eps f@ gx-rec-ssm-l2
  GX-TAP-SSM-QK GX-SLOT-QK key_dim 2 * mt-rec-tap

  \ 5. Gated DeltaNet recurrence on persistent GPU state; tap ATTN
  ctx mt-pipe-ssm-delta state_off GX-SLOT-QK GX-SLOT-CONV GX-SLOT-DECAY
    GX-SLOT-BETA GX-SLOT-SSM-ATTN B nv nk sk conv_dim key_dim 2 *
    gx-rec-ssm-delta
  GX-TAP-SSM-ATTN GX-SLOT-SSM-ATTN value_dim mt-rec-tap
  mt-fault-rec-midlayer @ 0<> if
    s" metal: injected mid-layer recurrent failure" exception throw
  then

  \ 6. head-wise RMSNorm; tap NORM
  ctx mt-pipe-ssm-norm GX-SLOT-SSM-ATTN 0
    mlc-norm-wbuf @ mlc-norm-woff @ GX-SLOT-SSM-NORM B nv * sk
  q35r-eps f@ gx-rec-rmsnorm-head
  GX-TAP-SSM-NORM GX-SLOT-SSM-NORM value_dim mt-rec-tap

  \ 7. gated = silu(z) * normed; tap GATED
  ctx mt-pipe-silu-exact GX-SLOT-PRE1 GX-SLOT-SSM-NORM GX-SLOT-GATED
    B value_dim * gx-rec-silu-mul
  GX-TAP-SSM-GATED GX-SLOT-GATED value_dim mt-rec-tap

  \ GATED remains GPU-resident for op-layer-post; PRE-OPEN consumed.
  0 ctx GX-OFF-PRE-OPEN + !
  0 ctx GX-OFF-PRE-BLK + !
  -1 ctx GX-OFF-PRE-POS + !
  0 ctx GX-OFF-PRE-B + !
  1 ctx GX-OFF-GATED-OPEN + !
  blk ctx GX-OFF-GATED-BLK + !
  mlc-pos @ ctx GX-OFF-GATED-POS + !
  B ctx GX-OFF-GATED-B + !
  1 mt-rec-gpu-chains +!
  1 mt-gx-chains +!
  1 mt-gx-saved-waits +! ;

: mt-layer-linear-core ( qkv z beta alpha gated B blk pos -- handled? )
  mlc-pos ! mlc-blk ! mlc-b ! mlc-gated ! mlc-alpha ! mlc-beta ! mlc-z ! mlc-qkv !
  gx-default-ctx 0= if false exit then
  gx-default-ctx mlc-ctx !

  mlc-ctx @ GX-OFF-PRE-OPEN + @ 0<> if
    { | keep? }
    mlc-ctx @ GX-OFF-PRE-BLK + @ mlc-blk @ =
    mlc-ctx @ GX-OFF-PRE-POS + @ mlc-pos @ =
    mlc-ctx @ GX-OFF-PRE-B + @ mlc-b @ =
    and and
    mlc-ctx @ GX-OFF-STATE + @ GX-OPEN = and
    mlc-b @ mlc-blk @ mlc-pos @ mt-rec-core-eligible? and to keep?
    keep? if
      mt-rec-encode-core
      true exit
    then
    \ Materialize the GPU pre-projection outputs into the caller's host
    \ buffers and let the incumbent CPU linear path execute.
    mlc-ctx @ GX-OFF-STATE + @ GX-IDLE <> if
      mlc-ctx @ gx-sync
      mt-record-success
      mt-gx-sync-counters
      1 mt-cmd-buffers +!
      1 mt-cmd-commits +!
      1 mt-sync-waits +!
      1 mt-grouped-cmds +!
    then
    mlc-ctx @ GX-SLOT-PRE0 mlc-qkv @
      mlc-b @ q35r-conv-dim @ * 4 * gx-download-slot
    mlc-ctx @ GX-SLOT-PRE1 mlc-z @
      mlc-b @ q35r-value-dim @ * 4 * gx-download-slot
    mlc-ctx @ GX-SLOT-PRE2 mlc-beta @
      mlc-b @ q35r-n-v @ * 4 * gx-download-slot
    mlc-ctx @ GX-SLOT-PRE3 mlc-alpha @
      mlc-b @ q35r-n-v @ * 4 * gx-download-slot
    0 mlc-ctx @ GX-OFF-PRE-OPEN + !
    0 mlc-ctx @ GX-OFF-PRE-BLK + !
    -1 mlc-ctx @ GX-OFF-PRE-POS + !
    0 mlc-ctx @ GX-OFF-PRE-B + !
    mlc-ctx @ gx-clear-stream-state
    1 mt-rec-cpu-fallbacks +!
    false exit
  then

  \ Non-deferred path (e.g. 0.8B F16 pre-projections computed on CPU):
  \ upload the host pre-projection outputs and run the GPU linear chain.
  mlc-b @ mlc-blk @ mlc-pos @ mt-rec-core-eligible? 0= if
    1 mt-rec-cpu-fallbacks +!
    false exit
  then
  mlc-ctx @ GX-OFF-STATE + @ GX-IDLE <> if
    \ This path expects an idle context; drain any stale open group.
    mlc-ctx @ gx-sync
    mt-record-success
    mt-gx-sync-counters
    1 mt-cmd-buffers +!
    1 mt-cmd-commits +!
    1 mt-sync-waits +!
    1 mt-grouped-cmds +!
  then
  mt-rec-ensure-state
  mlc-ctx @ mlc-b @ mt-ensure-layer-slots
  mlc-ctx @ GX-SLOT-PRE0 mlc-qkv @
    mlc-b @ q35r-conv-dim @ * 4 * gx-upload-slot
  mlc-ctx @ GX-SLOT-PRE1 mlc-z @
    mlc-b @ q35r-value-dim @ * 4 * gx-upload-slot
  mlc-ctx @ GX-SLOT-PRE2 mlc-beta @
    mlc-b @ q35r-n-v @ * 4 * gx-upload-slot
  mlc-ctx @ GX-SLOT-PRE3 mlc-alpha @
    mlc-b @ q35r-n-v @ * 4 * gx-upload-slot
  1 mt-rec-pre-uploads +!
  mlc-ctx @ 13 gx-begin
  mt-rec-encode-core
  true ;
\ Boundary 1: Layer pre-attention (`attn_norm` + pre-projections).
\   Data stack: ( inp xnorm o0 o1 o2 o3 B blk pos full? -- handled? )
: mt-layer-pre ( inp xnorm o0 o1 o2 o3 B blk pos full? -- handled? )
  mlp-full ! mlp-pos ! mlp-blk ! mlp-b !
  mlp-outs 3 cells + ! mlp-outs 2 cells + ! mlp-outs 1 cells + ! mlp-outs 0 cells + !
  mlp-xnorm ! mlp-inp !
  mlp-b @ mt-layer-graph-eligible? 0= if
    mt-materialize-x false exit
  then
  mt-check-brain
  gx-default-ctx { ctx }
  q35-d-model @ { d }

  \ Populate per-slot tensor IDs and GPU/CPU dispatch kinds
  mlp-full @ if
    mlp-blk @ 2 s" attn_q.weight" q35-ftid mlp-tids 0 cells + !
    mlp-blk @ 3 s" attn_k.weight" q35-ftid mlp-tids 1 cells + !
    mlp-blk @ 4 s" attn_v.weight" q35-ftid mlp-tids 2 cells + !
    -1                                      mlp-tids 3 cells + !
  else
    mlp-blk @ 2 s" attn_qkv.weight"  q35r-rtid mlp-tids 0 cells + !
    mlp-blk @ 3 s" attn_gate.weight" q35r-rtid mlp-tids 1 cells + !
    mlp-blk @ 4 s" ssm_beta.weight"  q35r-rtid mlp-tids 2 cells + !
    mlp-blk @ 5 s" ssm_alpha.weight" q35r-rtid mlp-tids 3 cells + !
  then
  0 0 0 { any-gpu any-q8 any-cpu }
  4 0 ?do
    mlp-tids i cells + @ dup 0>= if
      mlp-b @ mt-proj-gpu-kind dup mlp-kinds i cells + !
      dup 0<> if 1 to any-gpu then
      dup 1 = if 1 to any-q8 then
      0= if 1 to any-cpu then
    else
      drop 0 mlp-kinds i cells + !
    then
  loop

  \ Check if `ctx` already holds an open deferred command buffer with GX-SLOT-X == inp
  ctx GX-OFF-DEFERRED + @ 0<>
  ctx GX-OFF-X-VALID + @ 0<> and
  ctx GX-OFF-X-HOST + @ mlp-inp @ = and
  ctx GX-OFF-X-B + @ mlp-b @ = and { have-open }

  have-open 0= if
    mt-graph-flush
    any-gpu 0= if mt-materialize-x false exit then
    ctx mlp-b @ mt-ensure-layer-slots
    \ Only graph=3 with an eligible linear block needs GPU-resident
    \ recurrent state here; graph=2 and CPU-fallback cases must not allocate
    \ or upload recurrent state on every forward call.
    mt-graph-enabled @ MT-GRAPH-REC = if
      mlp-b @ mlp-blk @ mlp-pos @ mt-rec-core-eligible? if
        mt-rec-ensure-state
      then
    then
    ctx GX-SLOT-X mlp-inp @ mlp-b @ d * 4 * gx-upload-slot
    1 mt-input-uploads +!
    1 ctx GX-OFF-X-VALID + !
    mlp-inp @ ctx GX-OFF-X-HOST + !
    mlp-b @ ctx GX-OFF-X-B + !
    d ctx GX-OFF-X-D + !
    ctx 13 gx-begin
  then

  \ Encode strict attn_norm(GX-SLOT-X -> GX-SLOT-NORM)
  mlp-full @ if
    mlp-blk @ 0 s" attn_norm.weight" q35-ftid brain-tensor-data drop
  else
    mlp-blk @ 0 s" attn_norm.weight" q35r-rtid brain-tensor-data drop
  then
  d mt-resolve-weight-f32 mlp-wo ! to mlp-wb
  ctx mt-pipe-rmsnorm GX-SLOT-X 0 mlp-wb mlp-wo @ GX-SLOT-NORM mlp-b @ d
  mlp-full @ if q35-eps f@ else q35r-eps f@ then gx-rec-rmsnorm

  \ Targeted observation/intervention at attn_norm output (GX-TAP-ATTN-NORM)
  ctx GX-TAP-ATTN-NORM GX-SLOT-NORM mlp-b @ d mlp-blk @ mlp-pos @ 13 any-gpu 0<>
  mt-tap-maybe-split { split? }

  \ Quantize GX-SLOT-NORM -> GX-SLOT-IN-Q8 if any pre-proj is Q8_0
  any-q8 if
    ctx mt-pipe-quant-q8 GX-SLOT-NORM GX-SLOT-IN-Q8 mlp-b @ d * gx-rec-quant-q8
  then

  \ Encode all GPU pre-projections onto the same command buffer
  4 0 ?do ctx i mt-encode-pre-slot loop

  \ R003.F.4C.3 graph=3: if this is a linear layer whose four pre-projections
  \ all executed on the GPU, leave the command buffer open and hand the slots
  \ to op-layer-linear-core without a host round-trip or blocking wait.
  mlp-full @ 0= if
    mlp-b @ mlp-blk @ mlp-pos @ mt-rec-core-eligible? if
      any-cpu 0= if
        ctx GX-OFF-STATE + @ GX-OPEN = if
          1 ctx GX-OFF-PRE-OPEN + !
          mlp-blk @ ctx GX-OFF-PRE-BLK + !
          mlp-pos @ ctx GX-OFF-PRE-POS + !
          mlp-b @ ctx GX-OFF-PRE-B + !
          have-open any-gpu and split? 0= and if 1 mt-gx-saved-waits +! then
          true exit
        then
      then
    then
  then

  \ Sync once if command buffer is still open (if !any-gpu and split? occurred, already synced!)
  ctx GX-OFF-STATE + @ GX-IDLE <> if
    ctx gx-sync
    mt-record-success
    mt-gx-sync-counters
    1 mt-cmd-buffers +!
    1 mt-cmd-commits +!
    1 mt-sync-waits +!
    1 mt-grouped-cmds +!
  then
  0 ctx GX-OFF-DEFERRED + !
  have-open any-gpu and split? 0= and if 1 mt-gx-saved-waits +! then

  \ Download GPU pre-projection outputs
  4 0 ?do
    mlp-kinds i cells + @ 0<> if
      ctx GX-SLOT-PRE0 i + mlp-outs i cells + @
      mlp-b @ mlp-ms i cells + @ * 4 * gx-download-slot
    then
  loop

  \ If any pre-proj runs on CPU (e.g. 27B auto B=1 Q/K/V, 27B auto B>=16 K/V, 0.8B F16),
  \ download GX-SLOT-NORM -> xnorm and run the CPU projections now!
  any-cpu if
    ctx GX-SLOT-NORM mlp-xnorm @ mlp-b @ d * 4 * gx-download-slot
    mt-run-cpu-pre-slots
  then
  true ;

Variable mpo-gated Variable mpo-inp Variable mpo-out
Variable mpo-b     Variable mpo-blk Variable mpo-pos Variable mpo-full
Variable mpo-tout  Variable mpo-tpn Variable mpo-tup Variable mpo-tgt Variable mpo-tdn
0 Value mpo-wb  Variable mpo-wo
0 Value mpo-pipe Variable mpo-gx Variable mpo-gy Variable mpo-tx

\ Boundary 2: Layer post-attention + residuals + post_attention_norm + FFN + res2.
\   Data stack: ( gated inp out B blk pos full? -- handled? )
: mt-post-gated-valid? ( -- flag )
  gx-default-ctx 0= if false exit then
  gx-default-ctx { ctx }
  mt-graph-enabled @ MT-GRAPH-REC <> if false exit then
  mpo-full @ 0<> if false exit then
  ctx GX-OFF-GATED-OPEN + @ 0= if false exit then
  ctx GX-OFF-STATE + @ GX-OPEN <> if false exit then
  ctx GX-OFF-GATED-BLK + @ mpo-blk @ = 
  ctx GX-OFF-GATED-POS + @ mpo-pos @ = and
  ctx GX-OFF-GATED-B + @ mpo-b @ = and ;

: mt-materialize-gated ( -- )
  gx-default-ctx ?dup 0= if exit then
  { ctx }
  ctx GX-OFF-GATED-OPEN + @ 0= if exit then
  ctx mt-drop-empty-group
  ctx GX-OFF-STATE + @ GX-IDLE <> if
    ctx gx-sync
    mt-record-success
    mt-gx-sync-counters
    1 mt-cmd-buffers +!
    1 mt-cmd-commits +!
    1 mt-sync-waits +!
    1 mt-grouped-cmds +!
  then
  ctx GX-SLOT-GATED mpo-gated @ mpo-b @ q35r-value-dim @ * 4 * gx-download-slot
  \ The CPU post-attention fallback also consumes the host residual input;
  \ materialize it when a preceding GPU-resident chain held it only on device.
  ctx GX-OFF-X-VALID + @ 0<> ctx GX-OFF-X-HOST + @ mpo-inp @ = and
  ctx GX-OFF-X-B + @ mpo-b @ = and if
    ctx GX-SLOT-X mpo-inp @ mpo-b @ q35-d-model @ * 4 * gx-download-slot
  then
  0 ctx GX-OFF-GATED-OPEN + !
  0 ctx GX-OFF-GATED-BLK + !
  -1 ctx GX-OFF-GATED-POS + !
  0 ctx GX-OFF-GATED-B + !
  ctx gx-clear-stream-state
  1 mt-rec-cpu-fallbacks +! ;

: mt-layer-post ( gated inp out B blk pos full? -- handled? )
  mpo-full ! mpo-pos ! mpo-blk ! mpo-b ! mpo-out ! mpo-inp ! mpo-gated !
  0 mpo-gpu-gated !
  mt-post-gated-valid? if 1 mpo-gpu-gated ! then
  mpo-b @ mt-layer-graph-eligible? 0= if
    mpo-gpu-gated @ if mt-materialize-gated 0 mpo-gpu-gated ! then
    mt-materialize-x false exit
  then

  \ Resolve layer tensors and require all-Q8_0 FFN (0.8B F16 FFN blocks decline cleanly)
  mpo-full @ if
    mpo-blk @ 5  s" attn_output.weight"         q35-ftid mpo-tout !
    mpo-blk @ 1  s" post_attention_norm.weight" q35-ftid mpo-tpn !
    mpo-blk @ 9  s" ffn_up.weight"              q35-ftid mpo-tup !
    mpo-blk @ 8  s" ffn_gate.weight"            q35-ftid mpo-tgt !
    mpo-blk @ 10 s" ffn_down.weight"            q35-ftid mpo-tdn !
  else
    mpo-blk @ 6 s" ssm_out.weight"              q35r-rtid mpo-tout !
    mpo-blk @ 1 s" post_attention_norm.weight"  q35r-rtid mpo-tpn !
    mpo-blk @ 8 s" ffn_up.weight"               q35r-rtid mpo-tup !
    mpo-blk @ 7 s" ffn_gate.weight"             q35r-rtid mpo-tgt !
    mpo-blk @ 9 s" ffn_down.weight"             q35r-rtid mpo-tdn !
  then
  mpo-tup @ brain-tensor-type 8 <>
  mpo-tgt @ brain-tensor-type 8 <> or
  mpo-tdn @ brain-tensor-type 8 <> or if
    mpo-gpu-gated @ if mt-materialize-gated 0 mpo-gpu-gated ! then
    mt-materialize-x false exit
  then

  mt-check-brain
  gx-default-ctx { ctx }
  q35-d-model @ { d }
  q35-d-ff @ { ff }
  mpo-b @ d * { nd }
  mpo-b @ ff * { nf }
  mpo-tout @ 0 brain-tensor-ne { kout }
  mpo-tout @ brain-tensor-type 8 = { out-q8? }
  mpo-gpu-gated @ 0<> out-q8? 0= and if
    mt-materialize-gated
    0 mpo-gpu-gated !
    false exit
  then
  mpo-gpu-gated @ 0= if
    mt-graph-flush
    ctx mpo-b @ mt-ensure-layer-slots
  then

  \ Reuse GPU-resident GX-SLOT-X if already live for `inp`; else upload `inp`
  ctx GX-OFF-X-VALID + @ 0<>
  ctx GX-OFF-X-HOST + @ mpo-inp @ = and
  ctx GX-OFF-X-B + @ mpo-b @ = and 0= if
    mpo-gpu-gated @ if
      mt-materialize-gated
      0 mpo-gpu-gated !
      false exit
    then
    ctx GX-SLOT-X mpo-inp @ nd 4 * gx-upload-slot
    1 mt-input-uploads +!
    1 ctx GX-OFF-X-VALID + !
    mpo-inp @ ctx GX-OFF-X-HOST + !
    mpo-b @ ctx GX-OFF-X-B + !
    d ctx GX-OFF-X-D + !
  then

  \ Step 1: attn_output / ssm_out (GPU Q8_0 or CPU F16 on 0.8B linear)
  out-q8? if
    mpo-gpu-gated @ 0= if
      ctx GX-SLOT-GATED mpo-gated @ mpo-b @ kout * 4 * gx-upload-slot
      1 mt-input-uploads +!
      ctx 13 gx-begin
    then
    mpo-gpu-gated @ if
      0 ctx GX-OFF-GATED-OPEN + !
      0 ctx GX-OFF-GATED-BLK + !
      -1 ctx GX-OFF-GATED-POS + !
      0 ctx GX-OFF-GATED-B + !
    then
    ctx mt-pipe-quant-q8 GX-SLOT-GATED GX-SLOT-IN-Q8 mpo-b @ kout * gx-rec-quant-q8
    mpo-tout @ brain-tensor-data drop d kout mt-resolve-weight mpo-wo ! to mpo-wb
    mpo-b @ d kout mt-select-dispatch-k mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe
    ctx mpo-pipe mpo-gx @ mpo-gy @ mpo-tx @
    mpo-wb mpo-wo @ GX-SLOT-IN-Q8 GX-SLOT-OUT mpo-b @ d kout gx-rec-q8-proj
    1 mt-gpu-calls +!
    mpo-b @ 1 = if 1 mt-gemv-calls +! else 1 mt-gemm-calls +! then
    mpo-b @ mt-gpu-token-projections +!
    1 mt-gx-saved-waits +!
  else
    \ CPU F16 ssm_out on 0.8B linear blocks -> upload result into GX-SLOT-OUT
    mpo-b @ 1 = if
      mpo-tout @ mpo-gated @ q35r-b-out q35-gemv
      ctx GX-SLOT-OUT q35r-b-out nd 4 * gx-upload-slot
    else
      mpo-tout @ mpo-gated @ q35b-norm mpo-b @ q35-gemm
      ctx GX-SLOT-OUT q35b-norm nd 4 * gx-upload-slot
    then
    1 mt-input-uploads +!
    ctx 13 gx-begin
  then

  \ Tap 1: PRE-RES1 (output of attn_output/ssm_out before residual_add_1)
  ctx GX-TAP-PRE-RES1 GX-SLOT-OUT mpo-b @ d mpo-blk @ mpo-pos @ 13 true
  mt-tap-maybe-split drop

  \ Step 2: residual_add_1: GX-SLOT-RES = GX-SLOT-X + GX-SLOT-OUT
  ctx mt-pipe-vec-add GX-SLOT-X GX-SLOT-OUT GX-SLOT-RES nd gx-rec-vec-add

  \ Tap 2: POST-RES1 (res = inp + out_proj)
  ctx GX-TAP-POST-RES1 GX-SLOT-RES mpo-b @ d mpo-blk @ mpo-pos @ 13 true
  mt-tap-maybe-split drop

  \ Step 3: post_attention_norm: GX-SLOT-IN-F32 = RMSNorm(GX-SLOT-RES, w_post)
  mpo-tpn @ brain-tensor-data drop d mt-resolve-weight-f32 mpo-wo ! to mpo-wb
  ctx mt-pipe-rmsnorm GX-SLOT-RES 0 mpo-wb mpo-wo @ GX-SLOT-IN-F32 mpo-b @ d
  mpo-full @ if q35-eps f@ else q35r-eps f@ then gx-rec-rmsnorm

  \ Tap 3: POST-NORM (normalized FFN input)
  ctx GX-TAP-POST-NORM GX-SLOT-IN-F32 mpo-b @ d mpo-blk @ mpo-pos @ 13 true
  mt-tap-maybe-split drop

  \ Step 4: FFN chain: quant -> (up, gate) -> silu_mul -> quant -> down
  ctx mt-pipe-quant-q8 GX-SLOT-IN-F32 GX-SLOT-IN-Q8 nd gx-rec-quant-q8

  mpo-b @ ff d mt-select-dispatch-k mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe
  mpo-tup @ brain-tensor-data drop ff d mt-resolve-weight mpo-wo ! to mpo-wb
  ctx mpo-pipe mpo-gx @ mpo-gy @ mpo-tx @
  mpo-wb mpo-wo @ GX-SLOT-IN-Q8 GX-SLOT-UP mpo-b @ ff d gx-rec-q8-proj
  mpo-tgt @ brain-tensor-data drop ff d mt-resolve-weight mpo-wo ! to mpo-wb
  ctx mpo-pipe mpo-gx @ mpo-gy @ mpo-tx @
  mpo-wb mpo-wo @ GX-SLOT-IN-Q8 GX-SLOT-GATE mpo-b @ ff d gx-rec-q8-proj

  ctx mt-pipe-silu-exact GX-SLOT-GATE GX-SLOT-UP GX-SLOT-SWIGLU nf gx-rec-silu-mul

  \ Tap 0: SWIGLU (plus legacy q35-ffn-act-hook!)
  ctx GX-TAP-SWIGLU GX-SLOT-SWIGLU mpo-b @ ff mpo-blk @ mpo-pos @ 13 true
  mt-tap-maybe-split { ffn-split? }

  ctx mt-pipe-quant-q8 GX-SLOT-SWIGLU GX-SLOT-SWIGLU-Q8 nf gx-rec-quant-q8

  mpo-b @ d ff mt-select-dispatch-k mpo-tx ! mpo-gy ! mpo-gx ! to mpo-pipe
  mpo-tdn @ brain-tensor-data drop d ff mt-resolve-weight mpo-wo ! to mpo-wb
  ctx mpo-pipe mpo-gx @ mpo-gy @ mpo-tx @
  mpo-wb mpo-wo @ GX-SLOT-SWIGLU-Q8 GX-SLOT-OUT mpo-b @ d ff gx-rec-q8-proj

  \ Tap 4: PRE-RES2 (ffn_down before residual_add_2)
  ctx GX-TAP-PRE-RES2 GX-SLOT-OUT mpo-b @ d mpo-blk @ mpo-pos @ 13 true
  mt-tap-maybe-split drop

  \ Step 5: residual_add_2: GX-SLOT-X = GX-SLOT-RES + GX-SLOT-OUT (layer output!)
  ctx mt-pipe-vec-add GX-SLOT-RES GX-SLOT-OUT GX-SLOT-X nd gx-rec-vec-add

  3 mt-gpu-calls +!
  mpo-b @ 1 = if 3 mt-gemv-calls +! else 3 mt-gemm-calls +! then
  mpo-b @ 3 * mt-gpu-token-projections +!
  1 mt-gx-chains +!
  ffn-split? 0= if 1 mt-gx-saved-waits +! then

  \ Decide whether to defer open command buffer across block boundary or sync for hook/tap
  mpo-b @ 1 = action-of q35m-layer-hook ['] q35m-noop-layer-hook <> and { lhk? }
  ctx GX-TAP-POST-RES2 mpo-blk @ mpo-pos @ mpo-b @ gx-tap-obs-match? { o2? }
  ctx GX-TAP-POST-RES2 mpo-blk @ mpo-pos @ mpo-b @ gx-tap-int-match? { i2? }

  lhk? o2? or i2? or if
    ctx gx-sync
    mt-record-success
    mt-gx-sync-counters
    1 mt-cmd-buffers +!
    1 mt-cmd-commits +!
    1 mt-sync-waits +!
    1 mt-grouped-cmds +!
    o2? i2? or if 1 mt-gx-sync-splits +! then
    ctx GX-SLOT-X mpo-out @ nd 4 * gx-download-slot
    o2? if ctx GX-SLOT-X nd gx-obs-capture then
    i2? if
      ctx GX-OFF-INT-POS + @ { cp }
      mpo-b @ 0 ?do
        cp -1 = cp mpo-pos @ i + = or if
          ctx mpo-out @ i d * 4 * + d gx-apply-int
        then
      loop
      ctx GX-SLOT-X mpo-out @ nd 4 * gx-upload-slot
      1 mt-input-uploads +!
    then
    0 ctx GX-OFF-DEFERRED + !
    lhk? if
      \ q35m-layer-hook may mutate host `out` in-place; force next block to re-upload!
      0 ctx GX-OFF-X-VALID + !
    else
      1 ctx GX-OFF-X-VALID + !
      mpo-out @ ctx GX-OFF-X-HOST + !
      mpo-b @ ctx GX-OFF-X-B + !
      d ctx GX-OFF-X-D + !
    then
  else
    \ Keep command buffer OPEN and GX-SLOT-X GPU-resident for next block or final head!
    1 ctx GX-OFF-X-VALID + !
    mpo-out @ ctx GX-OFF-X-HOST + !
    mpo-b @ ctx GX-OFF-X-B + !
    d ctx GX-OFF-X-D + !
    1 ctx GX-OFF-DEFERRED + !
  then
  true ;

\ Boundary 3: Final output_norm (`q35m-final-norm`).
\   Data stack: ( last-x dst-x B blk pos -- handled? )
: mt-final-norm ( last-x dst-x B blk pos -- handled? )
  { lx dx B blk pos | ctx d wbuf woff head-gpu? obsm intm }
  B mt-layer-graph-eligible? 0= if false exit then
  gx-default-ctx to ctx
  q35-d-model @ to d
  ctx GX-OFF-DEFERRED + @ 0= ctx GX-OFF-X-VALID + @ 0= or if
    \ Last block ran on CPU (e.g. 0.8B blk.23 F16 FFN): still honor OUTPUT-NORM tap!
    ctx GX-TAP-OUTPUT-NORM blk pos 1 gx-tap-obs-match? to obsm
    ctx GX-TAP-OUTPUT-NORM blk pos 1 gx-tap-int-match? to intm
    obsm intm or 0= if false exit then
    lx q35m-norm-data dx d q35-eps f@ op-rmsnorm
    obsm if
      ctx GX-SLOT-NORM dx d 4 * gx-upload-slot
      ctx GX-SLOT-NORM d gx-obs-capture
    then
    intm if ctx dx d gx-apply-int then
    true exit
  then
  q35m-norm-data d mt-resolve-weight-f32 to woff to wbuf

  \ Extract last token row (B-1)*d*4 directly from GPU-resident GX-SLOT-X!
  ctx mt-pipe-rmsnorm GX-SLOT-X B 1- d * 4 * wbuf woff GX-SLOT-NORM 1 d
  q35-eps f@ gx-rec-rmsnorm

  \ Will output.weight execute on GPU immediately after?
  q35m-expect-logits @ 0<>
  q35m-out-type @ 30 = 1 q35m-vocab-v @ mt-bf16-use-gpu? and
  q35m-out-type @ 8 = or and to head-gpu?

  \ Targeted observation/intervention at OUTPUT-NORM
  ctx GX-TAP-OUTPUT-NORM GX-SLOT-NORM 1 d blk pos 13 head-gpu?
  mt-tap-maybe-split drop

  head-gpu? if
    1 ctx GX-OFF-FINAL-NORM + !
    dx ctx GX-OFF-FINAL-DST + !
  else
    ctx GX-OFF-STATE + @ GX-IDLE <> if
      ctx gx-sync
      mt-record-success
      mt-gx-sync-counters
      1 mt-cmd-buffers +!
      1 mt-cmd-commits +!
      1 mt-sync-waits +!
      1 mt-grouped-cmds +!
    then
    ctx GX-SLOT-NORM dx d 4 * gx-download-slot
    ctx gx-clear-stream-state
  then
  true ;

\ Boundary 4: Final output.weight projection fused onto deferred output_norm!
\   Data stack: ( logits -- handled? )
: mt-final-logits ( logits -- handled? )
  { logits | ctx d vocab wbuf woff pipe gx gy tx }
  mt-graph-enabled @ dup MT-GRAPH-LAYER = swap MT-GRAPH-REC = or 0= if false exit then
  gx-default-ctx to ctx
  ctx 0= if false exit then
  ctx GX-OFF-FINAL-NORM + @ 0= ctx GX-OFF-DEFERRED + @ 0= or if false exit then
  q35-d-model @ to d
  q35m-vocab-v @ to vocab

  q35m-out-type @ 30 = 1 vocab mt-bf16-use-gpu? and if
    q35m-out-tid @ brain-tensor-data drop vocab d mt-resolve-weight-bf16 to woff to wbuf
    1 vocab mt-select-dispatch-bf16 to tx to gy to gx to pipe
    ctx pipe gx gy tx wbuf woff GX-SLOT-NORM GX-SLOT-LOGITS 1 vocab d gx-rec-bf16-proj
    1 mt-bf16-gpu-calls +!
    1 mt-bf16-gemv-calls +!
  else q35m-out-type @ 8 = if
    ctx mt-pipe-quant-q8 GX-SLOT-NORM GX-SLOT-IN-Q8 d gx-rec-quant-q8
    q35m-out-tid @ brain-tensor-data drop vocab d mt-resolve-weight to woff to wbuf
    1 vocab d mt-select-dispatch-k to tx to gy to gx to pipe
    ctx pipe gx gy tx wbuf woff GX-SLOT-IN-Q8 GX-SLOT-LOGITS 1 vocab d gx-rec-q8-proj
    1 mt-gpu-calls +!
    1 mt-gemv-calls +!
    1 mt-gpu-token-projections +!
  else
    mt-graph-flush false exit
  then then

  ctx gx-sync
  mt-record-success
  mt-gx-sync-counters
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  1 mt-grouped-cmds +!
  1 mt-gx-saved-waits +!
  ctx GX-SLOT-LOGITS logits vocab 4 * gx-download-slot
  ctx GX-OFF-FINAL-DST + @ ?dup if
    >r ctx GX-SLOT-NORM r> d 4 * gx-download-slot
  then
  ctx gx-clear-stream-state
  true ;

: mt-install-rec-state-hooks ( -- )
  ['] mt-rec-state-reset      is op-rec-state-reset
  ['] mt-rec-state-sync       is op-rec-state-sync
  ['] mt-rec-state-invalidate is op-rec-state-invalidate ;

: mt-install-graph-hooks ( -- )
  mt-install-rec-state-hooks
  mt-graph-enabled @ MT-GRAPH-OFF = if
    ['] op-ffn-chain-none    is op-ffn-chain
    ['] op-layer-pre-none    is op-layer-pre
    ['] op-layer-post-none   is op-layer-post
    ['] op-final-norm-none   is op-final-norm
    ['] op-final-logits-none is op-final-logits
    ['] noop                 is op-graph-flush
    ['] op-layer-linear-core-none is op-layer-linear-core
    exit
  then
  ['] mt-ffn-chain is op-ffn-chain
  mt-graph-enabled @ dup MT-GRAPH-LAYER = swap MT-GRAPH-REC = or if
    ['] mt-layer-pre     is op-layer-pre
    ['] mt-layer-post    is op-layer-post
    ['] mt-final-norm    is op-final-norm
    ['] mt-final-logits  is op-final-logits
    ['] mt-graph-flush   is op-graph-flush
    mt-graph-enabled @ MT-GRAPH-REC = if
      ['] mt-layer-linear-core is op-layer-linear-core
    else
      ['] op-layer-linear-core-none is op-layer-linear-core
    then
  else
    ['] op-layer-pre-none    is op-layer-pre
    ['] op-layer-post-none   is op-layer-post
    ['] op-final-norm-none   is op-final-norm
    ['] op-final-logits-none is op-final-logits
    ['] noop                 is op-graph-flush
    ['] op-layer-linear-core-none is op-layer-linear-core
  then ;

: mt-install-group-hooks ( -- )
  mt-grouping-enabled @ if
    ['] mt-group-begin is op-proj-group-begin
    ['] mt-group-commit is op-proj-group-commit
    ['] mt-group-wait is op-proj-group-wait
    ['] mt-group-abort is op-proj-group-abort
    ['] mt-bf16-group-qkv? is op-proj-group-bf16?
  else
    mt-uninstall-group-hooks
  then
  mt-install-graph-hooks ;

: mt-publish-bf16-contract ( -- )
  mt-bf16-overlaid @ 0= if exit then
  mt-bf16-strict-mode? if
    kernel-contract-bf16 ['] (metal-bf16-gemv) ['] (metal-bf16-gemm) ['] (metal-bf16-gemm)
    TIER-FUSED2 contract-qualify-pair
    kernel-contract-bf16 ['] (metal-bf16-gemv) ['] (metal-bf16-gemm) ['] (metal-bf16-gemm)
    ['] (metal-bf16-gemm) 0 TIER-FUSED2 contract-publish-tokens
    kernel-contract-bf16 0 1 1 0 0 MT-MAX-QUALIFIED-BATCH 1 contract-publish-props
    kernel-contract-bf16 s" metal-bf16-a6-cert-mv"
    s" metal-bf16-a6-cert-mm" contract-publish-names
    kernel-contract-bf16 ['] (metal-bf16-gemv) 0 0 contract-publish-actual
  else
    kernel-contract-bf16 ['] (metal-bf16-gemv) ['] (metal-bf16-gemm) ['] (metal-bf16-gemm)
    ['] (metal-bf16-gemm) 0 TIER-EXPERIMENTAL contract-publish-tokens
    kernel-contract-bf16 0 0 1 0 0 0 1 contract-publish-props
    kernel-contract-bf16 s" metal-bf16-approx-exp"
    s" metal-bf16-approx-exp" contract-publish-names
    kernel-contract-bf16 ['] (metal-bf16-gemv) 0 0 contract-publish-actual
  then ;

: mt-overlay-bf16 ( -- )
  ['] (metal-bf16-gemv) to mt-bf16-mv-xt
  ['] (metal-bf16-gemm) to mt-bf16-mm-xt
  mt-bf16-mode @ MT-BF16-OFF = if
    mt-restore-bf16-binding exit
  then
  action-of op-matvec-bf16 mt-bf16-mv-xt <>
  action-of op-matmul-bf16 mt-bf16-mm-xt <> or
  mt-bf16-overlaid @ 0= or if
    action-of op-matvec-bf16 dup mt-bf16-mv-xt <> if
      to mt-save-bf16-mv
    else drop then
    action-of op-matmul-bf16 dup mt-bf16-mm-xt <> if
      to mt-save-bf16-mm
      kernel-contract-bf16 mt-save-bf16-contract /kernel-contract move
    else drop then
    mt-bf16-mv-xt is op-matvec-bf16
    mt-bf16-mm-xt is op-matmul-bf16
    1 mt-bf16-overlaid !
  then
  mt-publish-bf16-contract ;

: metal-use-grouped ( -- )
  mt-group-abort
  1 mt-grouping-enabled !
  mt-ready @ if mt-install-group-hooks then ;

: metal-use-sync ( -- )
  mt-group-abort
  0 mt-grouping-enabled !
  mt-uninstall-group-hooks ;

: metal-use-b1       ( -- ) mt-group-abort MT-KERN-B1       mt-kernel-id ! ;
: metal-use-b4       ( -- ) mt-group-abort MT-KERN-B4       mt-kernel-id ! ;
: metal-use-opt      ( -- ) mt-group-abort MT-KERN-OPT      mt-kernel-id ! ;
: metal-use-q8opt    ( -- ) mt-group-abort MT-KERN-Q8OPT    mt-kernel-id ! ;
: metal-use-bf16-inc   ( -- ) MT-BF16K-INC   mt-bf16-kernel-id ! ;
: metal-use-bf16-a7    ( -- ) MT-BF16K-A7    mt-bf16-kernel-id ! ;
: metal-use-bf16-a7all ( -- ) MT-BF16K-A7ALL mt-bf16-kernel-id ! ;
: metal-use-rec-inc    ( -- ) MT-RECK-INC mt-rec-kernel-id ! ;
: metal-use-rec-opt    ( -- ) MT-RECK-OPT mt-rec-kernel-id ! ;
: metal-use-opt-f1   ( -- ) mt-group-abort MT-KERN-OPT-F1   mt-kernel-id ! ;
: metal-use-simd-exp ( -- ) mt-group-abort MT-KERN-SIMD-EXP mt-kernel-id ! ;
: metal-use-sgmm-exp ( -- ) mt-group-abort MT-KERN-SGMM-EXP mt-kernel-id ! ;

: metal-use-bf16-off     ( -- ) mt-group-abort MT-BF16-OFF     mt-bf16-mode ! mt-ready @ if mt-overlay-bf16 then ;
: metal-use-bf16-auto    ( -- ) mt-group-abort MT-BF16-AUTO    mt-bf16-mode ! mt-ready @ if mt-overlay-bf16 then ;
: metal-use-bf16-output  ( -- ) mt-group-abort MT-BF16-OUTPUT  mt-bf16-mode ! mt-ready @ if mt-overlay-bf16 then ;
: metal-use-bf16-strict  ( -- ) mt-group-abort MT-BF16-STRICT  mt-bf16-mode ! mt-ready @ if mt-overlay-bf16 then ;
: metal-use-bf16-qkv     ( -- ) mt-group-abort MT-BF16-QKV     mt-bf16-mode ! mt-ready @ if mt-overlay-bf16 then ;
: metal-use-bf16-dd-exp  ( -- ) mt-group-abort MT-BF16-DD-EXP  mt-bf16-mode ! mt-ready @ if mt-overlay-bf16 then ;
: metal-use-bf16-f32-exp ( -- ) mt-group-abort MT-BF16-F32-EXP mt-bf16-mode ! mt-ready @ if mt-overlay-bf16 then ;
: metal-use-bf16-group   ( flag -- ) mt-group-abort 0<> if 1 else 0 then mt-bf16-group-enabled ! ;

: metal-use-graph-off    ( -- ) mt-group-abort MT-GRAPH-OFF   mt-graph-enabled ! mt-ready @ if mt-install-graph-hooks then ;
: metal-use-graph-ffn    ( -- ) mt-group-abort MT-GRAPH-FFN   mt-graph-enabled ! mt-ready @ if mt-install-graph-hooks then ;
: metal-use-graph-on     ( -- ) metal-use-graph-ffn ;
: metal-use-graph-layer  ( -- ) mt-group-abort MT-GRAPH-LAYER mt-graph-enabled ! mt-ready @ if mt-install-graph-hooks then ;
: metal-use-graph-rec    ( -- ) mt-group-abort MT-GRAPH-REC   mt-graph-enabled ! mt-ready @ if mt-install-graph-hooks then ;

: metal-use-nocopy ( -- ) mt-group-abort 1 mt-weight-mode ! ;
: metal-use-copy   ( -- ) mt-group-abort mt-release-mapped 0 mt-weight-mode ! ;

: mt-publish-metal-batch-contract ( -- )
  kernel-contract-q8 ['] (metal-gemv) ['] (metal-gemm) ['] (metal-gemm)
  TIER-METAL-FUSED2-EXP contract-qualify-pair
  kernel-contract-q8 ['] (metal-gemv) ['] (metal-gemm) ['] (metal-gemm)
  ['] (metal-gemm) 0 TIER-METAL-FUSED2-EXP contract-publish-tokens
  kernel-contract-q8 0 1 1 1 32 MT-MAX-QUALIFIED-BATCH 1 contract-publish-props
  kernel-contract-q8 s" metal-gemv-q8_0-f32-fused2-exp"
  s" metal-gemm-q8_0-f32-fused2-exp" contract-publish-names
  kernel-contract-q8 ['] (metal-gemv) 0 1 contract-publish-actual
  TIER-METAL-FUSED2-EXP contract-profile! ;

: mt-install-backend-hooks ( -- )
  ['] mt-state-quiescent? is op-backend-state-ok?
  ['] mt-exec-id          is op-backend-exec-id
  ['] mt-reuse-qualified? is op-backend-reuse-ok?
  ['] mt-req-begin        is op-backend-req-begin
  ['] mt-req-end          is op-backend-req-end ;

: mt-overlay-q8 ( -- )
  ?matvec-quiescent
  mt-config-supported? 0= if
    s" metal: experimental backend supports qwen35-0.8b and qwen35-27b only" exception throw
  then
  mt-open
  mt-ensure-mapped
  ['] (metal-gemv) is op-matvec-q8_0
  ['] (metal-gemm) is op-matmul-q8_0
  mt-install-group-hooks
  mt-install-backend-hooks
  mt-publish-metal-batch-contract
  mt-overlay-bf16
  1 metal-backend-active ! ;

: forthbrain-use-metal ( -- )
  ?matvec-quiescent
  mt-config-supported? 0= if
    s" metal: experimental backend supports qwen35-0.8b and qwen35-27b only" exception throw
  then
  (fb-apply-native-workers) 0= if
    s" metal: native CPU backend required for unsupported operations" exception throw
  then
  mt-overlay-q8 ;

: metal-stats ( -- )
  ." Metal (experimental hybrid, model=" arch-config-id type
  ." , mode=" metal-mode$ type
  ." , weights=" metal-weight-mode$ type
  ." , kernel=" metal-kernel$ type
  ." , bf16=" metal-bf16-mode$ type
  ." , bf16_grp=" mt-bf16-group-enabled @ if ." on" else ." off" then
  ." , graph=" metal-graph-mode$ type
  ." , reuse_qualified=" mt-reuse-qualified? if ." yes" else ." no" then ." )" cr
  ."   GPU device: " metal-device$ type cr
  ."   Q8 projections (cum): " mt-gpu-calls @ .
  ."  (gemv=" mt-gemv-calls @ . ."  gemm=" mt-gemm-calls @ .
  ."  tok_proj=" mt-gpu-token-projections @ . ." )"
  ."  dispatches: " mt-gpu-dispatches @ . cr
  ."   Q8 opt dispatch: decode=" mt-q8opt-decode-calls @ .
  ."  r2b8=" mt-q8opt-r2b8-calls @ .
  ."  r4b4=" mt-q8opt-r4b4-calls @ .
  ."  r4b8=" mt-q8opt-r4b8-calls @ .
  ."  fallbacks=" mt-q8opt-fallbacks @ . cr
  ."   BF16 kernel: " metal-bf16-kernel$ type
  ."  a7_calls=" mt-bf16-a7-calls @ .
  ."  a7_fallbacks=" mt-bf16-a7-fallbacks @ .
  ."  l2_rows=" mt-bf16-l2-total @ .
  ."  l3_rows=" mt-bf16-l3-total @ . cr
  ."   REC kernel: " metal-rec-kernel$ type
  ."  gate_opt_calls=" mt-rec-gate-opt-calls @ .
  ."  gate_host_fallbacks=" mt-rec-gate-host-fallbacks @ .
  ."  gate_total=" mt-rec-gate-total @ .
  ."  gate_fallback=" mt-rec-gate-fallback @ .
  ."  gate_guard=" mt-rec-gate-guard @ .
  ."  gate_cert=" mt-rec-gate-cert @ .
  ."  sig_opt_calls=" mt-rec-sig-opt-calls @ .
  ."  sig_total=" mt-rec-sig-total @ .
  ."  sig_fallback=" mt-rec-sig-fallback @ . cr

  ."   BF16 GPU (cum): " mt-bf16-gpu-calls @ .
  ."  (gemv=" mt-bf16-gemv-calls @ . ."  gemm=" mt-bf16-gemm-calls @ . ." )"
  ."  BF16 CPU: " mt-bf16-cpu-calls @ .
  ."  BF16 GPU exec: " mt-bf16-exec-us @ . ."  us" cr
  ."   cmd buffers: " mt-cmd-buffers @ .
  ."  commits: " mt-cmd-commits @ .
  ."  sync waits: " mt-sync-waits @ . cr
  ."   grouped cmds: " mt-grouped-cmds @ .
  ."  overlapped cmds: " mt-overlapped-cmds @ .
  ."  input uploads: " mt-input-uploads @ . cr
  ."   graph chains: " mt-gx-chains @ .
  ."  saved waits: " mt-gx-saved-waits @ .
  ."  barriers: " mt-gx-barriers @ .
  ."  sync splits: " mt-gx-sync-splits @ .
  ."  arena_bytes: " gx-default-ctx gx-arena-bytes . cr
  ."   mapped nocopy: " mt-mapped-bytes @ . ."  bytes"
  ."  (hits=" mt-nocopy-hits @ . ."  copy_hits=" mt-copy-hits @ . ." )" cr
  ."   GPU execution: " mt-gpu-exec-us @ . ."  us" cr
  ."   GPU blocking overhead: " mt-gpu-command-us @ .
  ."  us (encode=" mt-gpu-encode-us @ .
  ."  commit=" mt-gpu-commit-us @ .
  ."  wait=" mt-gpu-wait-us @ . ."  us; execution overlaps wait)" cr
  ."   arith_probe: " metal-arith-ok? if ." ok" else ." MISMATCH" then
  ."  rec_core_gpu_layers: " mt-rec-gpu-chains @ .
  ."  rec_cpu_fallbacks: " mt-rec-cpu-fallbacks @ .
  ."  rec_host_pre_uploads: " mt-rec-pre-uploads @ . cr
  ."   rec_state_uploads: " mt-rec-state-uploads @ .
  ."  rec_state_downloads: " mt-rec-state-downloads @ .
  ."  rec_owner: " gx-default-ctx ?dup if gx-rec-owner else -1 then .
  ."  rec_arena_bytes: " gx-default-ctx ?dup if gx-rec-bytes else 0 then . cr ;

[THEN]
