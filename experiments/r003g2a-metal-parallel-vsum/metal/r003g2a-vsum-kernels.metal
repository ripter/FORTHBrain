// R003.G.2A — Production-quality strict output-parallel V accumulation.
//
// Appended after the archived R003.F.4D shader by tools/assemble_kernels.py,
// so R4dVsumParams and the exact guarded f32 FMA helper r4d_f32_fma_bits are
// available unchanged. Not compiled with fast-math (compile_flags = 0).
//
// Semantics: one thread owns one independent output element (b, h, d) and
// executes the incumbent sequential accumulation order over all causal
// positions i = 0..nvalid-1:
//     acc = r4d_f32_fma_bits(prob[i], V[i, hkv, d], acc),  acc initial +0.0f
// No cross-thread reduction, no reassociation, no shared memory, no overlap
// between output elements. The only change from r4d_attn_vsum_f32_exact is
// the parallel decomposition (output elements instead of 64-dim groups).
//
// Dispatch contract: grid = (p.hd, p.B * p.nh, 1), threads = (32, 1, 1).
// Buffer layout/addressing is identical to the incumbent:
//   probs_bits : [B*nh rows][p.prob_stride] f32 bits, rows b*nh+h
//   kv_v       : [capacity positions][p.kvdim] f32 bits, GQA hkv = h/(nh/nkv)
//   out_bits   : [B][p.qdim] f32 bits, p.qdim = nh*hd
kernel void r4d_attn_vsum_f32_exact_perdim(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x;
    uint row = gid.y;
    if (row >= p.B * p.nh || d >= p.hd) return;
    uint b = row / p.nh;
    uint h = row % p.nh;
    uint grp = p.nh / p.nkv;
    uint hkv = h / grp;
    uint nvalid = p.slot0 + b + 1u;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    uint acc = 0u; // +0.0f bits, identical to incumbent accumulator init
    for (uint i = 0u; i < nvalid; ++i) {
        uint pb = pr[i];
        uint vv = kv_v[(ulong)i * (ulong)p.kvdim
                       + (ulong)hkv * (ulong)p.hd + (ulong)d];
        acc = r4d_f32_fma_bits(pb, vv, acc);
    }
    out_bits[(ulong)b * (ulong)p.qdim
             + (ulong)h * (ulong)p.hd + (ulong)d] = acc;
}
