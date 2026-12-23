// R003.G.1 — Non-production diagnostic alternative kernels.
// Appended after the archived production shader source only inside R003.G.1
// diagnostic harnesses. They compare strict production operations against
// conventional native-GPU arithmetic to quantify fidelity cost. None of these
// kernels is integrated into production inference or used to relax gates.

static inline float diag_f64_bits_to_f32(uint64_t b) {
    uint sign = (uint)(b >> 63) & 1u;
    int be = (int)((b >> 52) & 0x7ffu);
    uint64_t mant = b & 0x000fffffffffffffUL;
    uint out = sign << 31;
    if (be == 0) {
        return as_type<float>(out);
    }
    if (be == 0x7ff) {
        if (mant == 0UL) return as_type<float>(out | 0x7f800000u);
        return as_type<float>(out | 0x7fc00000u);
    }
    int e = be - 1023 + 127;
    if (e >= 255) return as_type<float>(out | 0x7f800000u);
    if (e <= 0) {
        if (e < -23) return as_type<float>(out);
        uint sig = (uint)((mant | (1UL << 52)) >> (52 - 23)); // 24 bits
        uint sh = (uint)(1 - e);
        uint frac = sig >> sh;
        // truncation conversion; adequate for native diagnostic contrast
        return as_type<float>(out | frac);
    }
    uint frac = (uint)(mant >> (52 - 23));
    return as_type<float>(out | ((uint)e << 23) | frac);
}

// ---------------------------------------------------------------------------
// Attention scores: native float32 FMA lanes (same 4-lane structure as the
// strict production kernel, no exact scalar fallback or FTZ-preserving paths).
// ---------------------------------------------------------------------------
kernel void diag_attn_scores_f32_native(
        device const uint *q_bits [[buffer(0)]],
        device const uint *kv_k   [[buffer(1)]],
        device uint *probs_bits   [[buffer(2)]],
        constant R4dScoresParams &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    uint bh = gid.y;
    uint rows = p.B * p.nh;
    if (bh >= rows) return;
    uint b = bh / p.nh;
    uint h = bh % p.nh;
    uint nvalid = p.slot0 + b + 1u;
    if (i >= nvalid || i >= p.max_nvalid) return;
    uint grp = p.nh / p.nkv;
    uint hkv = h / grp;
    device const uint *qv = q_bits + (ulong)b * (ulong)p.qdim + (ulong)h * (ulong)p.hd;
    device const uint *kv = kv_k + (ulong)i * (ulong)p.kvdim + (ulong)hkv * (ulong)p.hd;
    uint hd = p.hd;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    uint j = 0u;
    for (; j + 4u <= hd; j += 4u) {
        l0 = fma(as_type<float>(qv[j + 0u]), as_type<float>(kv[j + 0u]), l0);
        l1 = fma(as_type<float>(qv[j + 1u]), as_type<float>(kv[j + 1u]), l1);
        l2 = fma(as_type<float>(qv[j + 2u]), as_type<float>(kv[j + 2u]), l2);
        l3 = fma(as_type<float>(qv[j + 3u]), as_type<float>(kv[j + 3u]), l3);
    }
    float s = (l0 + l1) + (l2 + l3);
    for (; j < hd; ++j) {
        s = fma(as_type<float>(qv[j]), as_type<float>(kv[j]), s);
    }
    s = s * as_type<float>(p.scale_bits);
    probs_bits[(ulong)bh * (ulong)p.prob_stride + (ulong)i] = as_type<uint>(s);
}

// ---------------------------------------------------------------------------
// Attention exp: native Metal float exponential writing f32 bits.
// ---------------------------------------------------------------------------
kernel void diag_attn_exp_f32_stage(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *max_bits   [[buffer(1)]],
        device uint *exp_out          [[buffer(2)]],
        constant R4dExpF64Params &p   [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    uint row = gid.y;
    if (row >= p.B * p.nh) return;
    uint b = row / p.nh;
    uint nvalid = p.slot0 + b + 1u;
    if (i >= nvalid) return;
    uint sbits = probs_bits[(ulong)row * (ulong)p.prob_stride + (ulong)i];
    float x = as_type<float>(sbits) - as_type<float>(max_bits[row]);
    exp_out[(ulong)row * (ulong)p.prob_stride + (ulong)i] = as_type<uint>(exp(x));
}

// ---------------------------------------------------------------------------
// Conventional fused f32 softmax: one thread per row, native float exp().
// ---------------------------------------------------------------------------
kernel void diag_attn_softmax_native_f32(
        device uint *probs_bits [[buffer(0)]],
        constant R4dSoftmaxParams &p [[buffer(1)]],
        uint row [[thread_position_in_grid]]) {
    if (row >= p.B * p.nh) return;
    uint b = row / p.nh;
    uint nvalid = p.slot0 + b + 1u;
    device uint *src = probs_bits + (ulong)row * (ulong)p.prob_stride;
    float m = as_type<float>(src[0]);
    for (uint i = 1u; i < nvalid; ++i) {
        float v = as_type<float>(src[i]);
        m = fmax(m, v);
    }
    float sum = 0.0f;
    for (uint i = 0u; i < nvalid; ++i) {
        float e = exp(as_type<float>(src[i]) - m);
        src[i] = as_type<uint>(e);
        sum += e;
    }
    float inv = 1.0f / sum;
    for (uint i = 0u; i < nvalid; ++i) {
        float e = as_type<float>(src[i]);
        src[i] = as_type<uint>(e * inv);
    }
}

// ---------------------------------------------------------------------------
// Attention V accumulation: native float32 with production thread mapping
// (one thread per (row, 64-dim group)).
// ---------------------------------------------------------------------------
kernel void diag_attn_vsum_f32_native(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint row = gid.y;
    uint g = gid.x;
    if (row >= p.B * p.nh || g >= p.groups) return;
    uint b = row / p.nh;
    uint h = row % p.nh;
    uint grp = p.nh / p.nkv;
    uint hkv = h / grp;
    uint nvalid = p.slot0 + b + 1u;
    uint d0 = g * 64u;
    if (d0 >= p.hd) return;
    uint cnt = (p.hd - d0 < 64u) ? (p.hd - d0) : 64u;
    float acc[64];
    for (uint j = 0u; j < cnt; ++j) acc[j] = 0.0f;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    for (uint i = 0u; i < nvalid; ++i) {
        float pb = as_type<float>(pr[i]);
        device const uint *vv = kv_v + (ulong)i * (ulong)p.kvdim
                              + (ulong)hkv * (ulong)p.hd + (ulong)d0;
        for (uint j = 0u; j < cnt; ++j) {
            acc[j] = fma(pb, as_type<float>(vv[j]), acc[j]);
        }
    }
    device uint *dst = out_bits + (ulong)b * (ulong)p.qdim
                     + (ulong)h * (ulong)p.hd + (ulong)d0;
    for (uint j = 0u; j < cnt; ++j) dst[j] = as_type<uint>(acc[j]);
}

// Conventional output-parallel V accumulation: one thread per (b,h,d),
// sequential position loop, native float32 FMA.
kernel void diag_attn_vsum_f32_perdim(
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
    float acc = 0.0f;
    for (uint i = 0u; i < nvalid; ++i) {
        float pb = as_type<float>(pr[i]);
        float vv = as_type<float>(kv_v[(ulong)i * (ulong)p.kvdim
                                       + (ulong)hkv * (ulong)p.hd + (ulong)d]);
        acc = fma(pb, vv, acc);
    }
    out_bits[(ulong)b * (ulong)p.qdim + (ulong)h * (ulong)p.hd + (ulong)d] = as_type<uint>(acc);
}

// ---------------------------------------------------------------------------
// Attention gate native f32 sigmoid multiply.
// ---------------------------------------------------------------------------
kernel void diag_attn_gate_f32_native(
        device const uint *x_bits  [[buffer(0)]],
        device const uint *qg_bits [[buffer(1)]],
        device uint *dst_bits      [[buffer(2)]],
        constant R4dGateParams &p  [[buffer(3)]],
        uint idx [[thread_position_in_grid]]) {
    uint total = p.B * p.qdim;
    if (idx >= total) return;
    uint b = idx / p.qdim;
    uint r = idx % p.qdim;
    uint h = r / p.hd;
    uint d = r % p.hd;
    ulong gidx = (ulong)b * (ulong)(2u * p.qdim)
               + (ulong)h * (ulong)(2u * p.hd) + (ulong)p.hd + (ulong)d;
    float x = as_type<float>(x_bits[idx]);
    float g = as_type<float>(qg_bits[gidx]);
    float s = 1.0f / (1.0f + exp(-g));
    dst_bits[idx] = as_type<uint>(x * s);
}

// ---------------------------------------------------------------------------
// Attention head RMSNorm conventional native f32.
// ---------------------------------------------------------------------------
kernel void diag_attn_rmsnorm_head_f32_native(
        device const uint *x_bits [[buffer(0)]],
        device const uint *w_bits [[buffer(1)]],
        device uint *y_bits       [[buffer(2)]],
        constant R4dHeadNormParams &p [[buffer(3)]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg_g [[simdgroup_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    uint row = tgid * 4u + sg_g;
    if (row >= p.rows || p.cols == 0u) return;
    device const uint *rx = x_bits + (ulong)row * (ulong)p.x_stride;
    device uint *ry = y_bits + (ulong)row * (ulong)p.y_stride;
    float acc = 0.0f;
    for (uint i = lane; i < p.cols; i += 32u) {
        float x = as_type<float>(rx[i]);
        acc = fma(x, x, acc);
    }
    float sum = simd_sum(acc);
    uint64_t ebits = ((uint64_t)p.eps_hi << 32) | (uint64_t)p.eps_lo;
    float eps = diag_f64_bits_to_f32(ebits);
    float inv = rsqrt(sum / (float)p.cols + eps);
    for (uint i = lane; i < p.cols; i += 32u) {
        float x = as_type<float>(rx[i]);
        float w = as_type<float>(w_bits[i]);
        ry[i] = as_type<uint>((x * inv) * w);
    }
}

// ---------------------------------------------------------------------------
// Full-row RMSNorm conventional native f32 (256 threads/row).
// ---------------------------------------------------------------------------
kernel void diag_rmsnorm_f32_native(
        device const uint *x_bits [[buffer(0)]],
        device const uint *w_bits [[buffer(1)]],
        device uint *y_bits       [[buffer(2)]],
        constant RmsNormParams &p [[buffer(3)]],
        uint tid [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg [[simdgroup_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.rows || p.cols == 0u) return;
    device const uint *rx = x_bits + (ulong)tgid * (ulong)p.cols;
    device uint *ry = y_bits + (ulong)tgid * (ulong)p.cols;
    threadgroup float sg_sum[8];
    float acc = 0.0f;
    for (uint i = tid; i < p.cols; i += 256u) {
        float x = as_type<float>(rx[i]);
        acc = fma(x, x, acc);
    }
    float ss = simd_sum(acc);
    if (lane == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint s = 0u; s < 8u; ++s) tot += sg_sum[s];
        uint64_t ebits = ((uint64_t)p.eps_hi << 32) | (uint64_t)p.eps_lo;
        float eps = diag_f64_bits_to_f32(ebits);
        sg_sum[0] = rsqrt(tot / (float)p.cols + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sg_sum[0];
    for (uint i = tid; i < p.cols; i += 256u) {
        float x = as_type<float>(rx[i]);
        float w = as_type<float>(w_bits[i]);
        ry[i] = as_type<uint>((x * inv) * w);
    }
}

// ---------------------------------------------------------------------------
// DeltaNet recurrence conventional native f32 (same 32-lane row mapping as
// production for s_k=128; no exact guards/fallback; decay converted to f32).
// ---------------------------------------------------------------------------
kernel void diag_ssm_delta_f32_native(
        device uint *state_bits         [[buffer(0)]],
        device const uint *qk_bits      [[buffer(1)]],
        device const uint *v_src_bits   [[buffer(2)]],
        device const ulong *decay_bits  [[buffer(3)]],
        device const uint *beta_bits    [[buffer(4)]],
        device uint *out_bits           [[buffer(5)]],
        constant DeltaNetParams &p      [[buffer(6)]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg_g [[simdgroup_index_in_threadgroup]],
        uint tgid [[threadgroup_position_in_grid]]) {
    uint row_global = tgid * 4u + sg_g;
    uint total_rows = p.n_v * p.s_k;
    if (row_global >= total_rows || p.B == 0u || p.s_k != 128u) return;
    uint h = row_global / p.s_k;
    uint row = row_global - h * p.s_k;
    uint hk = h % p.n_k;
    uint key_dim = p.n_k * p.s_k;
    uint value_dim = p.n_v * p.s_k;
    device uint *row_ptr = state_bits + ((ulong)h * (ulong)p.s_k + (ulong)row) * (ulong)p.s_k;
    float m0 = as_type<float>(row_ptr[lane]);
    float m1 = as_type<float>(row_ptr[lane + 32u]);
    float m2 = as_type<float>(row_ptr[lane + 64u]);
    float m3 = as_type<float>(row_ptr[lane + 96u]);
    float scale = rsqrt(128.0f);
    for (uint t = 0u; t < p.B; t++) {
        float dec = diag_f64_bits_to_f32(decay_bits[(ulong)t * (ulong)p.n_v + (ulong)h]);
        float bet = as_type<float>(beta_bits[(ulong)t * (ulong)p.n_v + (ulong)h]);
        float v = as_type<float>(v_src_bits[(ulong)t * (ulong)p.v_stride
                                            + (ulong)p.v_col_offset + (ulong)h * 128u + (ulong)row]);
        device const uint *q_ptr = qk_bits + (ulong)t * (ulong)p.qk_stride + (ulong)hk * 128u;
        device const uint *k_ptr = qk_bits + (ulong)t * (ulong)p.qk_stride + (ulong)key_dim + (ulong)hk * 128u;
        m0 *= dec; m1 *= dec; m2 *= dec; m3 *= dec;
        float k0 = as_type<float>(k_ptr[lane]);
        float k1 = as_type<float>(k_ptr[lane + 32u]);
        float k2 = as_type<float>(k_ptr[lane + 64u]);
        float k3 = as_type<float>(k_ptr[lane + 96u]);
        float dot = fma(m0, k0, fma(m1, k1, fma(m2, k2, m3 * k3)));
        dot = simd_sum(dot);
        float delta = (v - dot) * bet;
        m0 = fma(delta, k0, m0);
        m1 = fma(delta, k1, m1);
        m2 = fma(delta, k2, m2);
        m3 = fma(delta, k3, m3);
        float q0 = as_type<float>(q_ptr[lane]);
        float q1 = as_type<float>(q_ptr[lane + 32u]);
        float q2 = as_type<float>(q_ptr[lane + 64u]);
        float q3 = as_type<float>(q_ptr[lane + 96u]);
        float o = fma(m0, q0, fma(m1, q1, fma(m2, q2, m3 * q3)));
        o = simd_sum(o) * scale;
        if (lane == 0u) {
            out_bits[(ulong)t * (ulong)value_dim + (ulong)h * 128u + (ulong)row] = as_type<uint>(o);
        }
    }
    row_ptr[lane]       = as_type<uint>(m0);
    row_ptr[lane + 32u] = as_type<uint>(m1);
    row_ptr[lane + 64u] = as_type<uint>(m2);
    row_ptr[lane + 96u] = as_type<uint>(m3);
}

// ---------------------------------------------------------------------------
// Attention RoPE native f32 alternative (same cached sin/cos table converted
// to f32; native f32 multiply/add instead of exact binary64 operations).
// ---------------------------------------------------------------------------
kernel void diag_attn_rope_f32_native(device uint *vec [[buffer(0)]],
                                      device const ulong *tbl [[buffer(1)]],
                                      constant R4dRopeParams &p [[buffer(2)]],
                                      uint idx [[thread_position_in_grid]]) {
    uint total_pairs = p.B * p.heads * p.n_pairs;
    if (idx >= total_pairs) return;
    uint kk = idx % p.n_pairs;
    uint bh = idx / p.n_pairs;
    uint h = bh % p.heads;
    uint b = bh / p.heads;
    uint pos = p.pos0 + b;
    ulong sidx = ((ulong)pos * (ulong)p.n_pairs + (ulong)kk) * 2UL;
    float sv = diag_f64_bits_to_f32(tbl[sidx]);
    float cv = diag_f64_bits_to_f32(tbl[sidx + 1UL]);
    uint base = (b * p.heads + h) * p.head_stride;
    uint i0 = base + kk;
    uint i1 = i0 + (p.n_rot >> 1);
    float x0 = as_type<float>(vec[i0]);
    float x1 = as_type<float>(vec[i1]);
    float r0 = fma(x0, cv, -(x1 * sv));
    float r1 = fma(x0, sv, x1 * cv);
    vec[i0] = as_type<uint>(r0);
    vec[i1] = as_type<uint>(r1);
}

// ---------------------------------------------------------------------------
// Diagnostic strict-contract-compatible V accumulation: exact same sequential
// r4d_f32_fma_bits order per (b,h,d), but parallelizes over output dimensions
// (one thread per output element) instead of one thread per 64 dimensions.
// Outputs are bit-identical to r4d_attn_vsum_f32_exact.
// ---------------------------------------------------------------------------
kernel void diag_attn_vsum_f32_exact_perdim(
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
    uint acc = 0u;
    for (uint i = 0u; i < nvalid; ++i) {
        uint pb = pr[i];
        uint vv = kv_v[(ulong)i * (ulong)p.kvdim + (ulong)hkv * (ulong)p.hd + (ulong)d];
        acc = r4d_f32_fma_bits(pb, vv, acc);
    }
    out_bits[(ulong)b * (ulong)p.qdim + (ulong)h * (ulong)p.hd + (ulong)d] = acc;
}

// ---------------------------------------------------------------------------
// Diagnostic SIMD-group reduction over positions: one 32-lane SIMD group per
// (b,h,d), lanes stride positions then simd_sum. This intentionally exercises
// a SIMD-group reduction alternative (different accumulation order; strided
// position access) for the fidelity-cost contrast.
// ---------------------------------------------------------------------------
kernel void diag_attn_vsum_f32_simd_pos(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *kv_v       [[buffer(1)]],
        device uint *out_bits         [[buffer(2)]],
        constant R4dVsumParams &p     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    uint d = gid.x >> 5;
    uint row = gid.y;
    if (row >= p.B * p.nh || d >= p.hd) return;
    uint b = row / p.nh;
    uint h = row % p.nh;
    uint grp = p.nh / p.nkv;
    uint hkv = h / grp;
    uint nvalid = p.slot0 + b + 1u;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    float acc = 0.0f;
    for (uint i = lane; i < nvalid; i += 32u) {
        float pb = as_type<float>(pr[i]);
        float vv = as_type<float>(kv_v[(ulong)i * (ulong)p.kvdim
                                       + (ulong)hkv * (ulong)p.hd + (ulong)d]);
        acc = fma(pb, vv, acc);
    }
    float s = simd_sum(acc);
    if (lane == 0u) {
        out_bits[(ulong)b * (ulong)p.qdim + (ulong)h * (ulong)p.hd + (ulong)d] = as_type<uint>(s);
    }
}
