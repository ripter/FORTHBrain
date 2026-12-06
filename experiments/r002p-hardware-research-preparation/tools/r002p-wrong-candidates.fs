\ FORTHBrain R002.P — deliberately incorrect experimental candidate.
\
\ Registers two kernels that MUST be rejected by the harness:
\   1. wrong.bf16.f32acc  — FP32 accumulation (violates the binary64 contract)
\   2. wrong.bf16.offset  — adds a constant offset to every output row
\ These exist only to demonstrate that the harness rejects incorrect results;
\ they are never used in production and are not part of any backend.
\
\ Load via FB_R002P_KERNEL_FILE, then select e.g.
\   FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.f32acc
\   FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.offset

\ FP32-accumulating BF16 GEMV: rounds each partial product sum to FP32.
\ Same operand reads as fused2 but a different (contract-violating) tree.
Create r002p-f32acc 4 allot
: wrong-gemv-bf16-f32acc ( W x y M K -- )
  { W x y M K }
  K 2 * { rowbytes }
  M 0 ?do
    0e r002p-f32acc sf!
    K 0 ?do
      W i rowbytes * + j 2 * + w@ bf16>f32
      x j 4 * + sf@
      f* r002p-f32acc sf@ f+ r002p-f32acc sf!
    loop
    r002p-f32acc sf@ y i 4 * + sf!
  loop ;

\ Offset-corrupting BF16 GEMV: identical tree plus a spurious +1.0 on each row.
: wrong-gemv-bf16-offset ( W x y M K -- )
  { W x y M K }
  K 2 * { rowbytes }
  M 0 ?do
    0e r002p-f32acc sf!
    K 0 ?do
      W i rowbytes * + j 2 * + w@ bf16>f32
      x j 4 * + sf@
      f* r002p-f32acc sf@ f+ r002p-f32acc sf!
    loop
    r002p-f32acc sf@ 1e0 f+ y i 4 * + sf!
  loop ;

' wrong-gemv-bf16-f32acc s" wrong.bf16.f32acc" 0 r002p-register
' wrong-gemv-bf16-offset  s" wrong.bf16.offset"  0 r002p-register
