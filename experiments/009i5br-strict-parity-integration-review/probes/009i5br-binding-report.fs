\ FORTHBrain 009I.5B.R — independent binding/record resolution report.
\
\ Independent of the archived smoke probe: this probe PRINTS the resolved
\ execution-token names for every binding and contract field in three states
\ (pooled strict, single strict, incumbent restored) so the review has visible
\ evidence rather than only pass/fail assertions.
\
\ Invoke from the repository root:
\   gforth experiments/009i5br-strict-parity-integration-review/probes/009i5br-binding-report.fs

require ../../../forthbrain.fs
require ../../../src/kernel-contract.fs
require ../../../src/batch-ops.fs

: xt$ ( xt -- ) dup 0= if drop ." <null>" exit then
  >name dup 0= if drop ." <unnamed>" exit then name>string type ;
: sep ( -- ) ."  |  " ;
: nl ( -- ) cr ;

: show-slot ( a u -- ) ."    " type ."  = " ;
: show-xt ( a u xt -- ) show-slot xt$ nl ;

: report ( tag-a tag-u -- )
  ." STATE " type nl
  ."    op-matvec-bf16        = " action-of op-matvec-bf16 xt$ nl
  ."    op-matvec-f16         = " action-of op-matvec-f16  xt$ nl
  ."    op-matmul-bf16        = " action-of op-matmul-bf16 xt$ nl
  ."    op-matmul-f16         = " action-of op-matmul-f16  xt$ nl
  ."    pool-bf16-kernel      = " pool-bf16-kernel @ xt$ nl
  ."    pool-f16-kernel       = " pool-f16-kernel  @ xt$ nl
  ."    pool-bf16-gemm-kernel = " pool-bf16-gemm-kernel @ xt$ nl
  ."    pool-f16-gemm-kernel  = " pool-f16-gemm-kernel  @ xt$ nl
  ."  bf16 record" nl
  ."    tier                  = " kernel-contract-bf16 contract-tier-field @ . nl
  ."    concrete GEMV         = " kernel-contract-bf16 contract-conc-gemv-xt @ xt$ nl
  ."    diagnostics name      = " kernel-contract-bf16 contract-name-a @ kernel-contract-bf16 contract-name-u @ type nl
  ."    GEMM raw              = " kernel-contract-bf16 contract-gemm-raw-xt @ xt$ nl
  ."    GEMM single           = " kernel-contract-bf16 contract-gemm-single-xt @ xt$ nl
  ."    GEMM op-mm            = " kernel-contract-bf16 contract-op-mm-xt @ xt$ nl
  ."    pool GEMV slot        = " kernel-contract-bf16 contract-pool-gemv-slot @ xt$ nl
  ."    max-b                 = " kernel-contract-bf16 contract-max-b @ . nl
  ."    pool-safe             = " kernel-contract-bf16 contract-pool-safe @ . nl
  ."    worker-invariant      = " kernel-contract-bf16 contract-worker-invariant @ . nl
  ."    m-parity              = " kernel-contract-bf16 contract-m-parity @ . nl
  ."    min-k                 = " kernel-contract-bf16 contract-min-k @ . nl
  ."    k-blk                 = " kernel-contract-bf16 contract-k-blk @ . nl
  ."    min-align             = " kernel-contract-bf16 contract-min-align-field @ . nl
  ."    batch-capable         = " kernel-contract-bf16 contract-batch-capable @ . nl
  ."  f16 record" nl
  ."    tier                  = " kernel-contract-f16 contract-tier-field @ . nl
  ."    concrete GEMV         = " kernel-contract-f16 contract-conc-gemv-xt @ xt$ nl
  ."    diagnostics name      = " kernel-contract-f16 contract-name-a @ kernel-contract-f16 contract-name-u @ type nl
  ."    GEMM raw              = " kernel-contract-f16 contract-gemm-raw-xt @ xt$ nl
  ."    GEMM single           = " kernel-contract-f16 contract-gemm-single-xt @ xt$ nl
  ."    GEMM op-mm            = " kernel-contract-f16 contract-op-mm-xt @ xt$ nl
  ."    pool GEMV slot        = " kernel-contract-f16 contract-pool-gemv-slot @ xt$ nl
  ."    max-b                 = " kernel-contract-f16 contract-max-b @ . nl
  ."    pool-safe             = " kernel-contract-f16 contract-pool-safe @ . nl
  ."    worker-invariant      = " kernel-contract-f16 contract-worker-invariant @ . nl
  ."    m-parity              = " kernel-contract-f16 contract-m-parity @ . nl
  ."    min-k                 = " kernel-contract-f16 contract-min-k @ . nl
  ."    k-blk                 = " kernel-contract-f16 contract-k-blk @ . nl
  ."    min-align             = " kernel-contract-f16 contract-min-align-field @ . nl
  ."    batch-capable         = " kernel-contract-f16 contract-batch-capable @ . nl
  ."  pair eligibility (gate)" nl
  ."    bf16 pair eligible    = " kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible? . nl
  ."    f16  pair eligible    = " kernel-contract-f16  action-of op-matvec-f16  action-of op-matmul-f16  contract-pair-eligible? . nl
  ."    q8   pair eligible    = " kernel-contract-q8   action-of op-matvec-q8_0 action-of op-matmul-q8_0 contract-pair-eligible? . nl
  ."    profile               = " kernel-contract-profile @ . nl ;

s" apple-arm64" backend-load drop

." 009I5BR_BINDING_REPORT_START" nl
." TIER-FUSED2 constant = " TIER-FUSED2 . nl

s" pooled-strict (nw=8)" report
8 forthbrain-parallel-r002-strict
s" pooled-strict (nw=8) AFTER forthbrain-parallel-r002-strict" report

forthbrain-use-r002-strict
s" single-strict AFTER forthbrain-use-r002-strict" report

forthbrain-use-native
s" incumbent AFTER forthbrain-use-native (single)" report

8 forthbrain-parallel-on
s" incumbent AFTER forthbrain-parallel-on (nw=8)" report

." 009I5BR_BINDING_REPORT_DONE" nl
bye
