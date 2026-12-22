\ R003.F.3B experimental hybrid Qwen3.5-0.8B / Qwen3.8-27B Metal execution
\ backend with:
\   - Preserved R003.F.2 2D register-tiled exact-fused2 Q8_0 prefill GEMM
\   - Preserved R003.F.1 SIMD-group Q8_0 decode optimization
\   - NEW: Qualified strict-parity (TIER-FUSED2) Metal BF16 Certified-EFT
\     kernels (bf16_a6_strict_dd_cert_s8 / _b4), dtype-aware zero-copy mmap
\     weight resolution, BF16 Q/K/V command-buffer grouping, shape-specific
\     dispatch policies, and research-only opt-in approximate modes.
\
\ Q8_0 kernel selection (FORTHBRAIN_METAL_KERNEL, unchanged from R003.F.2):
\   opt (default) | opt_f1 | b1 | b4 | simd_exp | sgmm_exp
\
\ BF16 policy selection (FORTHBRAIN_METAL_BF16):
\   off (0)    : CPU BF16 (exact R003.F.2 reproduction)
\   auto (1)   : [DEFAULT] shape-specific strict TIER-FUSED2 dispatch:
\                  output.weight (M >= 65536)          -> GPU a6_cert_s8 (2.21x vs CPU)
\                  attn_q (M >= 8192, B >= 16)         -> GPU a6_cert_s8_b4 (1.18-1.22x vs CPU)
\                  attn_k/v (M < 8192) & attn_q B < 16 -> CPU R002
\   output (2) : strict TIER-FUSED2 GPU for output.weight (M >= 65536) only
\   strict (3) : strict TIER-FUSED2 GPU for all 49 BF16 projections
\   qkv (4)    : strict TIER-FUSED2 GPU for Q/K/V (M < 65536) only
\   dd_exp (5) : [UNQUALIFIED RESEARCH] Double-Single b1_dd_tree_s8/_b4 (no reuse)
\   f32_exp (6): [UNQUALIFIED RESEARCH] FP32 c1_f32_gemv_s32 / c2_f32_gemm_t8 (no reuse)
\
\ BF16 QKV grouping toggle (FORTHBRAIN_METAL_BF16_GROUP):
\   1 (default) | 0 (forces ungrouped sync BF16 QKV to isolate grouping vs offload)
\
\ Scheduling modes (FORTHBRAIN_METAL_MODE): grouped (default) | sync
\ Weight ownership modes (FORTHBRAIN_METAL_WEIGHT_MODE): nocopy (default) | copy

s" metal-backend-active" find-name 0= [IF]
s" experiments/r003f4a-metal-execution-graph/forth/metal.fs" arch-source-abs included
s" experiments/r003f4a-metal-execution-graph/forth/metal-exec-graph.fs" arch-source-abs included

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

\ BF16 mode selectors
0 constant MT-BF16-OFF
1 constant MT-BF16-AUTO
2 constant MT-BF16-OUTPUT
3 constant MT-BF16-STRICT
4 constant MT-BF16-QKV
5 constant MT-BF16-DD-EXP
6 constant MT-BF16-F32-EXP

\ Group entry dtypes
0 constant MT-DTYPE-Q8
1 constant MT-DTYPE-BF16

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
\ BF16 pipelines
0 Value mt-pipe-bf16-a6
0 Value mt-pipe-bf16-a6b4
0 Value mt-pipe-bf16-a5
0 Value mt-pipe-bf16-dd
0 Value mt-pipe-bf16-ddb4
0 Value mt-pipe-bf16-f32v
0 Value mt-pipe-bf16-f32m
\ R003.F.4A exact auxiliary pipelines & default per-context execution graph
0 Value mt-pipe-silu-exact
0 Value mt-pipe-quant-q8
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
0 Value mt-entry-bf16-a6-z
0 Value mt-entry-bf16-a6b4-z
0 Value mt-entry-bf16-a5-z
0 Value mt-entry-bf16-dd-z
0 Value mt-entry-bf16-ddb4-z
0 Value mt-entry-bf16-f32v-z
0 Value mt-entry-bf16-f32m-z
0 Value mt-entry-silu-exact-z
0 Value mt-entry-quant-q8-z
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
Variable mt-kernel-id MT-KERN-OPT mt-kernel-id !
Variable mt-bf16-mode MT-BF16-AUTO mt-bf16-mode !
Variable mt-bf16-group-enabled 1 mt-bf16-group-enabled !
Variable mt-graph-enabled 1 mt-graph-enabled !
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

\ Cumulative counters (Q8 + shared + BF16)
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

Variable mt-bf16-gpu-calls 0 mt-bf16-gpu-calls !
Variable mt-bf16-gemv-calls 0 mt-bf16-gemv-calls !
Variable mt-bf16-gemm-calls 0 mt-bf16-gemm-calls !
Variable mt-bf16-cpu-calls 0 mt-bf16-cpu-calls !
Variable mt-bf16-exec-us 0 mt-bf16-exec-us !

Variable mt-gx-chains 0 mt-gx-chains !
Variable mt-gx-saved-waits 0 mt-gx-saved-waits !
Variable mt-gx-barriers 0 mt-gx-barriers !
Variable mt-gx-sync-splits 0 mt-gx-sync-splits !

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
    2dup s" 0" str= if 2drop 0 mt-graph-enabled ! else
      2dup s" off" str= if 2drop 0 mt-graph-enabled ! else
        2dup s" 1" str= if 2drop 1 mt-graph-enabled ! else
          2dup s" on" str= if 2drop 1 mt-graph-enabled ! else 2drop then
        then
      then
    then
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
  dup MT-KERN-SIMD-EXP = if drop s" simd_exp" exit then
  dup MT-KERN-OPT-F1   = if drop s" opt_f1"   exit then
  MT-KERN-SGMM-EXP     = if      s" sgmm_exp" exit then
  s" unknown" ;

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
  mt-graph-enabled @ if s" ffn-chain" else s" off" then ;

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
  ['] op-ffn-chain-none is op-ffn-chain ;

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
  mt-device mt-hash-step
  mt-pipeline mt-hash-step
  mt-pipeline-batch mt-hash-step
  mt-pipeline-opt-mv mt-hash-step
  mt-pipeline-opt-mm mt-hash-step
  mt-pipeline-opt-mm2 mt-hash-step
  mt-pipeline-opt-mm4 mt-hash-step
  mt-pipeline-simd-exp mt-hash-step
  mt-pipeline-sgmm-exp mt-hash-step
  mt-pipe-bf16-a6 mt-hash-step
  mt-pipe-bf16-a6b4 mt-hash-step
  mt-pipe-bf16-a5 mt-hash-step
  mt-pipe-bf16-dd mt-hash-step
  mt-pipe-bf16-ddb4 mt-hash-step
  mt-pipe-bf16-f32v mt-hash-step
  mt-pipe-bf16-f32m mt-hash-step
  mt-graph-enabled @ 0<> 1 and mt-hash-step
  mt-pipe-silu-exact mt-hash-step
  mt-pipe-quant-q8 mt-hash-step
  gx-default-ctx ?dup if gx-int-gen else 0 then mt-hash-step ;

: mt-state-quiescent? ( -- flag )
  mt-ready @ 0<>
  metal-backend-active @ 0<> and
  mt-grp-state @ 0= and
  mt-grp-handle 0= and
  mt-grp-depth @ 0= and
  gx-default-ctx gx-ctx-quiescent? and
  metal-live-groups 0= and
  mt-weight-gen @ brain-gen-id @ = and ;

: mt-reuse-qualified? ( -- flag )
  mt-state-quiescent? 0= if false exit then
  mt-config-supported? 0= if false exit then
  mt-bf16-approx-mode? if false exit then
  mt-kernel-id @ { kid }
  kid MT-KERN-OPT <>
  kid MT-KERN-OPT-F1 <> and
  kid MT-KERN-B1 <> and if false exit then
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
  0 mt-req-gx-chains ! 0 mt-req-gx-saved-waits ! 0 mt-req-gx-barriers ! 0 mt-req-gx-sync-splits !
  0 mt-req-encode-us !      0 mt-req-commit-us !    0 mt-req-wait-us !
  0 mt-req-command-us !     0 mt-req-exec-us ! ;

: mt-req-begin ( -- )
  mt-req-clear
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
  mt-gpu-exec-us @           mt-base-exec-us @ -          0 max mt-req-exec-us ! ;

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
  mt-pipe-quant-q8 mt-release       0 to mt-pipe-quant-q8
  mt-pipe-silu-exact mt-release     0 to mt-pipe-silu-exact
  mt-pipe-bf16-f32m mt-release      0 to mt-pipe-bf16-f32m
  mt-pipe-bf16-f32v mt-release      0 to mt-pipe-bf16-f32v
  mt-pipe-bf16-ddb4 mt-release      0 to mt-pipe-bf16-ddb4
  mt-pipe-bf16-dd mt-release        0 to mt-pipe-bf16-dd
  mt-pipe-bf16-a5 mt-release        0 to mt-pipe-bf16-a5
  mt-pipe-bf16-a6b4 mt-release      0 to mt-pipe-bf16-a6b4
  mt-pipe-bf16-a6 mt-release        0 to mt-pipe-bf16-a6
  mt-pipeline-sgmm-exp mt-release   0 to mt-pipeline-sgmm-exp
  mt-pipeline-simd-exp mt-release   0 to mt-pipeline-simd-exp
  mt-pipeline-opt-mm4 mt-release    0 to mt-pipeline-opt-mm4
  mt-pipeline-opt-mm2 mt-release    0 to mt-pipeline-opt-mm2
  mt-pipeline-opt-mm mt-release     0 to mt-pipeline-opt-mm
  mt-pipeline-opt-mv mt-release     0 to mt-pipeline-opt-mv
  mt-pipeline-batch mt-release      0 to mt-pipeline-batch
  mt-pipeline mt-release            0 to mt-pipeline
  mt-library mt-release             0 to mt-library
  mt-entry-quant-q8-z mt-free       0 to mt-entry-quant-q8-z
  mt-entry-silu-exact-z mt-free     0 to mt-entry-silu-exact-z
  mt-entry-bf16-f32m-z mt-free      0 to mt-entry-bf16-f32m-z
  mt-entry-bf16-f32v-z mt-free      0 to mt-entry-bf16-f32v-z
  mt-entry-bf16-ddb4-z mt-free      0 to mt-entry-bf16-ddb4-z
  mt-entry-bf16-dd-z mt-free        0 to mt-entry-bf16-dd-z
  mt-entry-bf16-a5-z mt-free        0 to mt-entry-bf16-a5-z
  mt-entry-bf16-a6b4-z mt-free      0 to mt-entry-bf16-a6b4-z
  mt-entry-bf16-a6-z mt-free        0 to mt-entry-bf16-a6-z
  mt-entry-sgmm-exp-z mt-free       0 to mt-entry-sgmm-exp-z
  mt-entry-simd-exp-z mt-free       0 to mt-entry-simd-exp-z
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
  0 mt-bf16-gpu-calls ! 0 mt-bf16-gemv-calls !
  0 mt-bf16-gemm-calls ! 0 mt-bf16-cpu-calls ! 0 mt-bf16-exec-us !
  0 mt-gx-chains ! 0 mt-gx-saved-waits ! 0 mt-gx-barriers ! 0 mt-gx-sync-splits !
  0 mt-nocopy-hits !    0 mt-copy-hits !
  0 mt-gpu-encode-us !  0 mt-gpu-commit-us !
  0 mt-gpu-wait-us !    0 mt-gpu-command-us !
  0 mt-gpu-exec-us !    0 mt-weight-upload-us !
  mt-req-clear ;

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
  s" experiments/r003f4a-metal-execution-graph/metal/kernels.metal"
  load-shader to mt-source-z
  s" q8_0_projection_fused2"          >z to mt-entry-z
  s" q8_0_projection_fused2_b4"       >z to mt-entry-batch-z
  s" q8_0_projection_fused2_s32_r1"   >z to mt-entry-opt-mv-z
  s" q8_0_projection_fused2_t8_r4"    >z to mt-entry-opt-mm-z
  s" q8_0_projection_fused2_t8_r2_b8" >z to mt-entry-opt-mm2-z
  s" q8_0_projection_fused2_t8_r4_b4" >z to mt-entry-opt-mm4-z
  s" q8_0_projection_simd_fast_r4"    >z to mt-entry-simd-exp-z
  s" q8_0_projection_sgmm_f32_exp"    >z to mt-entry-sgmm-exp-z
  s" bf16_a6_strict_dd_cert_s8"       >z to mt-entry-bf16-a6-z
  s" bf16_a6_strict_dd_cert_s8_b4"    >z to mt-entry-bf16-a6b4-z
  s" bf16_a5_strict_s8_u32"           >z to mt-entry-bf16-a5-z
  s" bf16_b1_dd_tree_s8"              >z to mt-entry-bf16-dd-z
  s" bf16_b1_dd_tree_s8_b4"           >z to mt-entry-bf16-ddb4-z
  s" bf16_c1_f32_gemv_s32"            >z to mt-entry-bf16-f32v-z
  s" bf16_c2_f32_gemm_t8_r4_b4"       >z to mt-entry-bf16-f32m-z
  s" silu_mul_f32_exact"              >z to mt-entry-silu-exact-z
  s" quantize_f32_q8_0_exact"         >z to mt-entry-quant-q8-z
  mt-device mt-source-z 0 metal-library to mt-library
  mt-device mt-library mt-entry-z           metal-pipeline to mt-pipeline
  mt-device mt-library mt-entry-batch-z     metal-pipeline to mt-pipeline-batch
  mt-device mt-library mt-entry-opt-mv-z    metal-pipeline to mt-pipeline-opt-mv
  mt-device mt-library mt-entry-opt-mm-z    metal-pipeline to mt-pipeline-opt-mm
  mt-device mt-library mt-entry-opt-mm2-z   metal-pipeline to mt-pipeline-opt-mm2
  mt-device mt-library mt-entry-opt-mm4-z   metal-pipeline to mt-pipeline-opt-mm4
  mt-device mt-library mt-entry-simd-exp-z  metal-pipeline to mt-pipeline-simd-exp
  mt-device mt-library mt-entry-sgmm-exp-z  metal-pipeline to mt-pipeline-sgmm-exp
  mt-device mt-library mt-entry-bf16-a6-z   metal-pipeline to mt-pipe-bf16-a6
  mt-device mt-library mt-entry-bf16-a6b4-z metal-pipeline to mt-pipe-bf16-a6b4
  mt-device mt-library mt-entry-bf16-a5-z   metal-pipeline to mt-pipe-bf16-a5
  mt-device mt-library mt-entry-bf16-dd-z   metal-pipeline to mt-pipe-bf16-dd
  mt-device mt-library mt-entry-bf16-ddb4-z metal-pipeline to mt-pipe-bf16-ddb4
  mt-device mt-library mt-entry-bf16-f32v-z metal-pipeline to mt-pipe-bf16-f32v
  mt-device mt-library mt-entry-bf16-f32m-z metal-pipeline to mt-pipe-bf16-f32m
  mt-device mt-library mt-entry-silu-exact-z metal-pipeline to mt-pipe-silu-exact
  mt-device mt-library mt-entry-quant-q8-z   metal-pipeline to mt-pipe-quant-q8
  mt-device gx-ctx-create to gx-default-ctx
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
  dt MT-DTYPE-BF16 = if M K * 2 * else K 5 rshift 34 * M * then to bytes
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

\ Q8_0 dispatch selector (unchanged from R003.F.2)
: mt-select-dispatch ( B M -- pipeline gx gy tx )
  { B M | kid }
  mt-kernel-id @ to kid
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

\ Shape-specific BF16 offload predicate.
\   Data stack: ( B M -- use-gpu? )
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

\ BF16 dispatch selector.
\   Data stack: ( B M -- pipeline gx gy tx )
: mt-select-dispatch-bf16 ( B M -- pipeline gx gy tx )
  { B M | bm }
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
  \ Strict qualified modes: auto / output / strict / qkv
  B 16 >= M 65536 < and if
    mt-pipe-bf16-a6b4  M 15 + 16 / 128 *  B 3 + 4 /  128
  else
    mt-pipe-bf16-a6    M 15 + 16 / 128 *  B          128
  then ;

\ ---------------------------------------------------------------------------
\ Grouped command buffer lifecycle words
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
  mt-queue  B M mt-select-dispatch  { pipe gx gy tx }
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

  mt-grp-handle  B M mt-select-dispatch { pipe gx gy tx }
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
  mbs-weight mt-handles 0 cells + !
  mt-input   mt-handles 1 cells + !
  mt-output  mt-handles 2 cells + !
  mbs-woff @ mt-offsets 0 cells + !
  0          mt-offsets 1 cells + !
  0          mt-offsets 2 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!  M mt-params 12 + l!
  1 mt-bf16-gpu-calls +!
  1 mt-gpu-dispatches +!
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  mt-prof-on @ if M 65536 >= if 8 else 9 then fbm-prof-set-next-label then
  B M mt-select-dispatch-bf16 mbs-tx ! mbs-gy ! mbs-gx ! to mbs-pipe
  mt-queue mbs-pipe mt-handles mt-offsets 3 mt-params 16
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

  mbg-weight mt-handles 0 cells + !
  mt-input   mt-handles 1 cells + !
  mt-output  mt-handles 2 cells + !
  mbg-woff @ mt-offsets 0 cells + !
  mbg-ioff @ mt-offsets 1 cells + !
  mbg-ooff @ mt-offsets 2 cells + !
  mt-params 16 0 fill
  B mt-params l!  M mt-params 4 + l!  K mt-params 8 + l!  M mt-params 12 + l!

  mt-grp-count @ mbg-slot !
  Y          mt-grp-dst   mbg-slot @ cells + !
  mbg-ooff @ mt-grp-off   mbg-slot @ cells + !
  mbg-out @  mt-grp-bytes mbg-slot @ cells + !

  B M mt-select-dispatch-bf16 mbg-tx ! mbg-gy ! mbg-gx ! to mbg-pipe
  mt-grp-handle mbg-pipe mt-handles mt-offsets 3 mt-params 16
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
\ R003.F.4A Bounded Real-Model GPU-Resident FFN Chain (`op-ffn-chain`)
\   quant_q8_exact(post) -> (ffn_up, ffn_gate) -> silu_mul_exact
\     -> [selective split ONLY if q35-ffn-act-hook / gx-obs / gx-int targets (blk,pos)]
\     -> quant_q8_exact(swiglu) -> ffn_down
\ ---------------------------------------------------------------------------
Variable mfc-tu   Variable mfc-tg   Variable mfc-td
Variable mfc-post Variable mfc-down Variable mfc-b
Variable mfc-d    Variable mfc-ff   Variable mfc-blk  Variable mfc-pos
0 Value mfc-wup   Variable mfc-oup
0 Value mfc-wgt   Variable mfc-ogt
0 Value mfc-wdn   Variable mfc-odn
0 Value mfc-pipe  Variable mfc-gx   Variable mfc-gy  Variable mfc-tx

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

: mt-ffn-chain-eligible? ( -- flag )
  mt-graph-enabled @ 0= if false exit then
  mt-ready @ 0= if false exit then
  gx-default-ctx 0= if false exit then
  mt-grp-state @ 0<> if false exit then
  mt-kernel-id @ { kid }
  kid MT-KERN-OPT <> kid MT-KERN-OPT-F1 <> and kid MT-KERN-B1 <> and if false exit then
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

: mt-ffn-hook-active? ( -- flag )
  mfc-b @ 1 = action-of q35-ffn-act-hook ['] 2drop <> and ;

: mt-ffn-obs-match? ( -- flag )
  gx-default-ctx { ctx }
  ctx GX-OFF-OBS-ON + @ 0= if false exit then
  ctx GX-OFF-OBS-BLK + @ { cb }
  ctx GX-OFF-OBS-POS + @ { cp }
  cb -1 <> cb mfc-blk @ <> and if false exit then
  cp -1 = if true exit then
  cp mfc-pos @ >= cp mfc-pos @ mfc-b @ + < and ;

: mt-ffn-int-match? ( -- flag )
  gx-default-ctx { ctx }
  ctx GX-OFF-INT-ON + @ 0= if false exit then
  ctx GX-OFF-INT-BLK + @ { cb }
  ctx GX-OFF-INT-POS + @ { cp }
  cb -1 <> cb mfc-blk @ <> and if false exit then
  cp -1 = if true exit then
  cp mfc-pos @ >= cp mfc-pos @ mfc-b @ + < and ;

: mt-ffn-apply-split ( -- )
  gx-default-ctx { ctx }
  mfc-b @ mfc-ff @ * { nelem }
  ctx gx-sync
  mt-record-success
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  1 mt-gx-sync-splits +!
  mt-ffn-obs-match? if
    ctx GX-SLOT-SWIGLU nelem gx-obs-capture
  then
  mt-ffn-int-match? if
    ctx GX-SLOT-SWIGLU nelem gx-obs-capture
    \ Apply intervention to each matching token row inside [pos0 .. pos0+B-1]
    ctx GX-OFF-INT-POS + @ { cp }
    mfc-b @ 0 ?do
      cp -1 = cp mfc-pos @ i + = or if
        ctx ctx GX-OFF-OBS-BUF + @ i mfc-ff @ * 4 * + mfc-ff @ gx-apply-int
      then
    loop
    ctx GX-SLOT-SWIGLU ctx GX-OFF-OBS-BUF + @ nelem 4 * gx-upload-slot
    1 mt-input-uploads +!
  then
  mt-ffn-hook-active? if
    \ Legacy single-token hook (`q35-ffn-act-hook` expects host q35-b-swiglu or q35r-b-swiglu)
    ctx GX-SLOT-SWIGLU nelem gx-obs-capture
    ctx GX-OFF-OBS-BUF + @ nelem q35-ffn-act-hook
    ctx GX-SLOT-SWIGLU ctx GX-OFF-OBS-BUF + @ nelem 4 * gx-upload-slot
    1 mt-input-uploads +!
  then
  ctx 12 gx-begin ;

\ Forth-controlled GPU-resident FFN chain (`op-ffn-chain`).
\ Returns true if handled on Metal, false to fall back to incumbent path.
\   Data stack:  ( tu tg td post down B d ff blk pos -- handled? )
\   FP stack:    ( -- )
: mt-ffn-chain ( tu tg td post down B d ff blk pos -- handled? )
  mfc-pos ! mfc-blk ! mfc-ff ! mfc-d ! mfc-b !
  mfc-down ! mfc-post ! mfc-td ! mfc-tg ! mfc-tu !
  mt-ffn-chain-eligible? 0= if false exit then
  mt-check-brain
  gx-default-ctx { ctx }
  ctx GX-OFF-BARRIERS + @ { bar0 }
  mfc-b @ mfc-d @ * { nd }
  mfc-b @ mfc-ff @ * { nf }
  mfc-b @ mfc-d @ 5 rshift 34 * * { q8d }
  mfc-b @ mfc-ff @ 5 rshift 34 * * { q8f }

  \ Resolve zero-copy mmap weight slices (read-only Tier 1)
  mfc-tu @ brain-tensor-data drop mfc-ff @ mfc-d @ mt-resolve-weight mfc-oup ! to mfc-wup
  mfc-tg @ brain-tensor-data drop mfc-ff @ mfc-d @ mt-resolve-weight mfc-ogt ! to mfc-wgt
  mfc-td @ brain-tensor-data drop mfc-d @ mfc-ff @ mt-resolve-weight mfc-odn ! to mfc-wdn

  \ Ensure lazily grown arena slots (Tier 2 per-context)
  ctx GX-SLOT-IN-Q8     q8d    gx-ensure-slot
  ctx GX-SLOT-UP        nf 4 * gx-ensure-slot
  ctx GX-SLOT-GATE      nf 4 * gx-ensure-slot
  ctx GX-SLOT-SWIGLU    nf 4 * gx-ensure-slot
  ctx GX-SLOT-SWIGLU-Q8 q8f    gx-ensure-slot
  ctx GX-SLOT-OUT       nd 4 * gx-ensure-slot

  \ Upload post [B, d] F32 (aliasing-safe even when post == down!)
  ctx GX-SLOT-IN-F32 mfc-post @ nd 4 * gx-upload-slot
  1 mt-input-uploads +!

  \ Record 6-op GPU-resident chain with automatic minimal RAW/WAR/WAW barriers
  ctx 12 gx-begin
  ctx mt-pipe-quant-q8 GX-SLOT-IN-F32 GX-SLOT-IN-Q8 nd gx-rec-quant-q8

  mfc-b @ mfc-ff @ mt-select-dispatch mfc-tx ! mfc-gy ! mfc-gx ! to mfc-pipe
  ctx mfc-pipe mfc-gx @ mfc-gy @ mfc-tx @
  mfc-wup mfc-oup @ GX-SLOT-IN-Q8 GX-SLOT-UP mfc-b @ mfc-ff @ mfc-d @ gx-rec-q8-proj
  ctx mfc-pipe mfc-gx @ mfc-gy @ mfc-tx @
  mfc-wgt mfc-ogt @ GX-SLOT-IN-Q8 GX-SLOT-GATE mfc-b @ mfc-ff @ mfc-d @ gx-rec-q8-proj

  ctx mt-pipe-silu-exact GX-SLOT-GATE GX-SLOT-UP GX-SLOT-SWIGLU nf gx-rec-silu-mul

  \ Selective host synchronization ONLY when hook/obs/int targets this (blk, pos)
  mt-ffn-hook-active? mt-ffn-obs-match? or mt-ffn-int-match? or dup { split? } if
    mt-ffn-apply-split
  then

  ctx mt-pipe-quant-q8 GX-SLOT-SWIGLU GX-SLOT-SWIGLU-Q8 nf gx-rec-quant-q8

  mfc-b @ mfc-d @ mt-select-dispatch mfc-tx ! mfc-gy ! mfc-gx ! to mfc-pipe
  ctx mfc-pipe mfc-gx @ mfc-gy @ mfc-tx @
  mfc-wdn mfc-odn @ GX-SLOT-SWIGLU-Q8 GX-SLOT-OUT mfc-b @ mfc-d @ mfc-ff @ gx-rec-q8-proj

  ctx gx-sync
  mt-record-success
  ctx GX-SLOT-OUT mfc-down @ nd 4 * gx-download-slot

  \ Update counters accurately
  3 mt-gpu-calls +!
  mfc-b @ 1 = if 3 mt-gemv-calls +! else 3 mt-gemm-calls +! then
  mfc-b @ 3 * mt-gpu-token-projections +!
  6 mt-gpu-dispatches +!
  1 mt-cmd-buffers +!
  1 mt-cmd-commits +!
  1 mt-sync-waits +!
  1 mt-grouped-cmds +!
  1 mt-gx-chains +!
  split? 0= if 1 mt-gx-saved-waits +! then
  ctx GX-OFF-BARRIERS + @ bar0 - mt-gx-barriers +!
  true ;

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
  mt-graph-enabled @ if
    ['] mt-ffn-chain is op-ffn-chain
  else
    ['] op-ffn-chain-none is op-ffn-chain
  then ;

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
    \ Unqualified research modes (dd_exp / f32_exp): fail closed in batch/reuse
    \ gates via TIER-EXPERIMENTAL and batch_capable=0, while still allowing
    \ explicit sequential B=1 research evaluation (pool_safe=1, winv=1).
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
: metal-use-graph-on     ( -- ) mt-group-abort 1 mt-graph-enabled ! mt-ready @ if ['] mt-ffn-chain is op-ffn-chain then ;
: metal-use-graph-off    ( -- ) mt-group-abort 0 mt-graph-enabled ! ['] op-ffn-chain-none is op-ffn-chain ;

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
  ."  sync splits: " mt-gx-sync-splits @ . cr
  ."   mapped nocopy: " mt-mapped-bytes @ . ."  bytes"
  ."  (hits=" mt-nocopy-hits @ . ."  copy_hits=" mt-copy-hits @ . ." )" cr
  ."   GPU execution: " mt-gpu-exec-us @ . ."  us" cr
  ."   GPU blocking overhead: " mt-gpu-command-us @ .
  ."  us (encode=" mt-gpu-encode-us @ .
  ."  commit=" mt-gpu-commit-us @ .
  ."  wait=" mt-gpu-wait-us @ . ."  us; execution overlaps wait)" cr ;

[THEN]
