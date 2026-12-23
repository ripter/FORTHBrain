// R003.G.2A — Non-production negative-control kernels used ONLY inside the
// qualification harness to prove the harness detects indexing, arithmetic
// order, GQA mapping, causal length, output corruption, and guard-write bugs.
// NOT part of metal/kernels.metal production assembly.

// 1. Incorrect output indexing: shifts d by one within each head.
kernel void neg_vsum_wrong_index(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint row = gid.y;
    if (row >= p.B * p.nh || d >= p.hd) return;
    uint b = row / p.nh, h = row % p.nh;
    uint hkv = h / (p.nh / p.nkv);
    uint nvalid = p.slot0 + b + 1u;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    uint acc = 0u;
    for (uint i = 0u; i < nvalid; ++i)
        acc = r4d_f32_fma_bits(pr[i], kv_v[(ulong)i * p.kvdim + (ulong)hkv * p.hd + d], acc);
    uint dw = (d + 1u) % p.hd;
    out_bits[(ulong)b * p.qdim + (ulong)h * p.hd + dw] = acc;
}

// 2. Changed accumulation order: reverse position order.
kernel void neg_vsum_changed_order(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, row = gid.y;
    if (row >= p.B * p.nh || d >= p.hd) return;
    uint b = row / p.nh, h = row % p.nh;
    uint hkv = h / (p.nh / p.nkv);
    uint nvalid = p.slot0 + b + 1u;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    uint acc = 0u;
    for (uint i = nvalid; i-- > 0u; )
        acc = r4d_f32_fma_bits(pr[i], kv_v[(ulong)i * p.kvdim + (ulong)hkv * p.hd + d], acc);
    out_bits[(ulong)b * p.qdim + (ulong)h * p.hd + d] = acc;
}

// 3. Wrong query-to-KV head mapping (modulo instead of grouped floor).
kernel void neg_vsum_wrong_gqa(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, row = gid.y;
    if (row >= p.B * p.nh || d >= p.hd) return;
    uint b = row / p.nh, h = row % p.nh;
    uint hkv = h % p.nkv;
    uint nvalid = p.slot0 + b + 1u;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    uint acc = 0u;
    for (uint i = 0u; i < nvalid; ++i)
        acc = r4d_f32_fma_bits(pr[i], kv_v[(ulong)i * p.kvdim + (ulong)hkv * p.hd + d], acc);
    out_bits[(ulong)b * p.qdim + (ulong)h * p.hd + d] = acc;
}

// 4. Incorrect causal length: all rows use max batch causal length.
kernel void neg_vsum_wrong_causal(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, row = gid.y;
    if (row >= p.B * p.nh || d >= p.hd) return;
    uint b = row / p.nh, h = row % p.nh;
    uint hkv = h / (p.nh / p.nkv);
    uint nvalid = p.slot0 + p.B;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    uint acc = 0u;
    for (uint i = 0u; i < nvalid; ++i)
        acc = r4d_f32_fma_bits(pr[i], kv_v[(ulong)i * p.kvdim + (ulong)hkv * p.hd + d], acc);
    out_bits[(ulong)b * p.qdim + (ulong)h * p.hd + d] = acc;
}

// 5. Output corruption: flips LSB of every output word.
kernel void neg_vsum_corrupt_output(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, row = gid.y;
    if (row >= p.B * p.nh || d >= p.hd) return;
    uint b = row / p.nh, h = row % p.nh;
    uint hkv = h / (p.nh / p.nkv);
    uint nvalid = p.slot0 + b + 1u;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    uint acc = 0u;
    for (uint i = 0u; i < nvalid; ++i)
        acc = r4d_f32_fma_bits(pr[i], kv_v[(ulong)i * p.kvdim + (ulong)hkv * p.hd + d], acc);
    out_bits[(ulong)b * p.qdim + (ulong)h * p.hd + d] = acc ^ 1u;
}

// 6. Guard-write corruption: correct output plus one write before the bound
// output region (must be caught by prefix guard canary).
kernel void neg_vsum_guard_write(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, row = gid.y;
    if (row >= p.B * p.nh || d >= p.hd) return;
    uint b = row / p.nh, h = row % p.nh;
    uint hkv = h / (p.nh / p.nkv);
    uint nvalid = p.slot0 + b + 1u;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    uint acc = 0u;
    for (uint i = 0u; i < nvalid; ++i)
        acc = r4d_f32_fma_bits(pr[i], kv_v[(ulong)i * p.kvdim + (ulong)hkv * p.hd + d], acc);
    out_bits[(ulong)b * p.qdim + (ulong)h * p.hd + d] = acc;
    if (row == 0u && d == 0u) out_bits[-1] = 0xDEADBEEFu;
}
