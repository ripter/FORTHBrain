// R003.G.2B strict Q8_0 projection optimization candidates.
//
// Appended verbatim after the production R003.G.2A shader; relies on the
// existing q8_0_scale_h / q8_0_sub_dot / q8_0_* helpers defined there.
// Numerical contract: exact fused2 arithmetic order, 2-byte aligned loads,
// int32 sub-dot accumulation, fast math OFF.

// ---------------------------------------------------------------------------
// Decode candidate D1: s32_r1_u16
// 32 threads/row, 16 blocks (544 contiguous bytes) per main-loop iteration.
// Each lane computes two 8-block groups (block+blk_idx and block+8+blk_idx)
// to increase memory/compute ILP; the eight accumulation lanes perform the
// exact ascending even/odd fma chain (blocks 0,2,4,6,8,10,12,14 or
// 1,3,5,7,9,11,13,15) followed by identical pair/tail/epilogue handling.
// Dispatch: grid_x = M * 32, grid_y = B, threads_x multiple of 32 (128).
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_s32_r1_u16(device const uchar *weights [[buffer(0)]],
                                              device const uchar *input [[buffer(1)]],
                                              device float *output [[buffer(2)]],
                                              constant Q8ProjectionParams &p [[buffer(3)]],
                                              uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 5;
    const uint batch = gid.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    uint block = 0;
    for (; block + 15 < blocks; block += 16) {
        const ulong off0 = (ulong)(block + blk_idx) * 34;
        const ulong off1 = (ulong)(block + 8 + blk_idx) * 34;
        const float s0 = q8_0_scale_h(weight_row + off0) * q8_0_scale_h(input_row + off0);
        const int   d0 = q8_0_sub_dot(weight_row + off0, input_row + off0, sub);
        const float s1 = q8_0_scale_h(weight_row + off1) * q8_0_scale_h(input_row + off1);
        const int   d1 = q8_0_sub_dot(weight_row + off1, input_row + off1, sub);

        const float s0_1 = simd_shuffle_down(s0, 8);
        const float s0_2 = simd_shuffle_down(s0, 16);
        const float s0_3 = simd_shuffle_down(s0, 24);
        const int   d0_1 = simd_shuffle_down(d0, 8);
        const int   d0_2 = simd_shuffle_down(d0, 16);
        const int   d0_3 = simd_shuffle_down(d0, 24);
        const float s1_1 = simd_shuffle_down(s1, 8);
        const float s1_2 = simd_shuffle_down(s1, 16);
        const float s1_3 = simd_shuffle_down(s1, 24);
        const int   d1_1 = simd_shuffle_down(d1, 8);
        const int   d1_2 = simd_shuffle_down(d1, 16);
        const int   d1_3 = simd_shuffle_down(d1, 24);
        if (lane < 8) {
            acc = fma((float)d0,   s0,   acc);
            acc = fma((float)d0_1, s0_1, acc);
            acc = fma((float)d0_2, s0_2, acc);
            acc = fma((float)d0_3, s0_3, acc);
            acc = fma((float)d1,   s1,   acc);
            acc = fma((float)d1_1, s1_1, acc);
            acc = fma((float)d1_2, s1_2, acc);
            acc = fma((float)d1_3, s1_3, acc);
        }
    }
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int   d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int   d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int   d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d,  s,  acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) {
        acc = acc + odd_val;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

// ---------------------------------------------------------------------------
// Decode candidate D2: s16_r1
// 16 threads/row (2 rows per 32-thread SIMD group), 4 blocks (136B) per
// iteration. Lanes 0..7 of each half-group accumulate exact even/odd chains
// with 2 fmas per iteration; only two shuffle_down operands (delta 8).
// Dispatch: grid_x = ceil(M / 4) * 64, grid_y = B, threads_x = 64.
// Rows beyond M are clamped to row 0 and predicated off at store.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_s16_r1(device const uchar *weights [[buffer(0)]],
                                          device const uchar *input [[buffer(1)]],
                                          device float *output [[buffer(2)]],
                                          constant Q8ProjectionParams &p [[buffer(3)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 4;
    const uint batch = gid.y;
    if (batch >= p.batch) return;
    const uint lane = gid.x & 15;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const bool valid_row = (row < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)(valid_row ? row : 0) * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    uint block = 0;
    for (; block + 3 < blocks; block += 4) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int   d1 = simd_shuffle_down(d, 8);
        if (lane < 8) {
            acc = fma((float)d,  s,  acc);
            acc = fma((float)d1, s1, acc);
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) {
        acc = acc + odd_val;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0 && valid_row) output[(ulong)batch * p.rows + row] = acc + peer2;
}

// ---------------------------------------------------------------------------
// Decode candidate D3: s32_r1_u32
// 32 threads/row, 32 blocks (1088 contiguous bytes) per iteration, four
// 8-block groups per lane, exact ascending accumulation order.
// Dispatch: grid_x = M * 32, grid_y = B, threads_x = 128.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_s32_r1_u32(device const uchar *weights [[buffer(0)]],
                                              device const uchar *input [[buffer(1)]],
                                              device float *output [[buffer(2)]],
                                              constant Q8ProjectionParams &p [[buffer(3)]],
                                              uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 5;
    const uint batch = gid.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    uint block = 0;
    for (; block + 31 < blocks; block += 32) {
        for (uint g = 0; g < 4; ++g) {
            const uint base = block + g * 8;
            const ulong off = (ulong)(base + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            const float s1 = simd_shuffle_down(s, 8);
            const int   d1 = simd_shuffle_down(d, 8);
            const float s2 = simd_shuffle_down(s, 16);
            const int   d2 = simd_shuffle_down(d, 16);
            const float s3 = simd_shuffle_down(s, 24);
            const int   d3 = simd_shuffle_down(d, 24);
            if (lane < 8) {
                acc = fma((float)d,  s,  acc);
                acc = fma((float)d1, s1, acc);
                acc = fma((float)d2, s2, acc);
                acc = fma((float)d3, s3, acc);
            }
        }
    }
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int   d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int   d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int   d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d,  s,  acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) {
        acc = acc + odd_val;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

// ---------------------------------------------------------------------------
// Prefill candidate G1: t8_r4_b4_x
// Same 4-row x 4-token register tile and exact arithmetic as production
// t8_r4_b4, but converts activation char4 chunks to short4 once per token
// and reuses them across all four weight rows (4x fewer conversion ops).
// ---------------------------------------------------------------------------
static inline void q8_0_unpack_sub_x_s4(device const uchar *x_blk, uint sub,
                                        thread short4 &xa, thread short4 &xb) {
    device const short *xs = (device const short *)(x_blk + 2);
    const uint i0 = sub * 2;
    const uint i1 = 8 + sub * 2;
    const char2 x0 = as_type<char2>(xs[i0]);
    const char2 x1 = as_type<char2>(xs[i0 + 1]);
    const char2 x2 = as_type<char2>(xs[i1]);
    const char2 x3 = as_type<char2>(xs[i1 + 1]);
    xa = short4((short)x0.x, (short)x0.y, (short)x1.x, (short)x1.y);
    xb = short4((short)x2.x, (short)x2.y, (short)x3.x, (short)x3.y);
}

static inline int q8_0_dot8_s4_s4(short4 wa, short4 wb, short4 xa, short4 xb) {
    const short4 pa = wa * xa;
    const short4 pb = wb * xb;
    return (int)pa.x + (int)pa.y + (int)pa.z + (int)pa.w
         + (int)pb.x + (int)pb.y + (int)pb.z + (int)pb.w;
}

kernel void q8_0_projection_fused2_t8_r4_b4_x(device const uchar *weights [[buffer(0)]],
                                              device const uchar *input [[buffer(1)]],
                                              device float *output [[buffer(2)]],
                                              constant Q8ProjectionParams &p [[buffer(3)]],
                                              uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 4;
    const uint b0 = gid.y * 4;
    const uint count = (b0 < p.batch) ? min(4u, p.batch - b0) : 0u;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const bool v0 = (row0 < p.rows);
    const bool v1 = (row0 + 1 < p.rows);
    const bool v2 = (row0 + 2 < p.rows);
    const bool v3 = (row0 + 3 < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *w0 = weights + (ulong)(v0 ? row0 : 0) * row_bytes;
    device const uchar *w1 = weights + (ulong)(v1 ? (row0 + 1) : 0) * row_bytes;
    device const uchar *w2 = weights + (ulong)(v2 ? (row0 + 2) : 0) * row_bytes;
    device const uchar *w3 = weights + (ulong)(v3 ? (row0 + 3) : 0) * row_bytes;
    device const uchar *input_base = input + (ulong)b0 * row_bytes;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (v0) {
        if (count == 4) {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
#pragma unroll
                for (uint b = 0; b < 4; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    short4 xa, xb4;
                    q8_0_unpack_sub_x_s4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    short4 xa, xb4;
                    q8_0_unpack_sub_x_s4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 4; ++b) {
        const float o0 = simd_shuffle_xor(a0[b], 4);
        const float o1 = simd_shuffle_xor(a1[b], 4);
        const float o2 = simd_shuffle_xor(a2[b], 4);
        const float o3 = simd_shuffle_xor(a3[b], 4);
        if (parity == 0) { a0[b] += o0; a1[b] += o1; a2[b] += o2; a3[b] += o3; }
    }
    if (parity == 0 && v0 && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws0 = q8_0_scale_h(w0 + off);
        short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
        q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
        float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
        if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
        if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
        if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float xs = q8_0_scale_h(xb);
            short4 xa, xb4;
            q8_0_unpack_sub_x_s4(xb, sub, xa, xb4);
            a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
            if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
            if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
            if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 4; ++b) {
        const float p1_0 = simd_shuffle_xor(a0[b], 1);
        const float p1_1 = simd_shuffle_xor(a1[b], 1);
        const float p1_2 = simd_shuffle_xor(a2[b], 1);
        const float p1_3 = simd_shuffle_xor(a3[b], 1);
        if (sub == 0 || sub == 2) { a0[b] += p1_0; a1[b] += p1_1; a2[b] += p1_2; a3[b] += p1_3; }
        const float p2_0 = simd_shuffle_xor(a0[b], 2);
        const float p2_1 = simd_shuffle_xor(a1[b], 2);
        const float p2_2 = simd_shuffle_xor(a2[b], 2);
        const float p2_3 = simd_shuffle_xor(a3[b], 2);
        if (sub8 == 0 && b < count) {
            const ulong base = (ulong)(b0 + b) * p.rows + row0;
            if (v0) output[base]     = a0[b] + p2_0;
            if (v1) output[base + 1] = a1[b] + p2_1;
            if (v2) output[base + 2] = a2[b] + p2_2;
            if (v3) output[base + 3] = a3[b] + p2_3;
        }
    }
}

// ---------------------------------------------------------------------------
// Decode candidate D4: s32_r1_p2
// Same 32-thread/row 8-block mapping as production s32_r1, but loads two
// adjacent signed shorts per 2-byte-aligned 32-bit quant chunk via
// packed_short2 (alignment 2 explicit), halving the number of quant load
// instructions. Exact bitwise fused2 arithmetic order preserved.
// ---------------------------------------------------------------------------
static inline int q8_0_dot4_packed(packed_short2 w, packed_short2 x) {
    const short2 ws = short2(w);
    const short2 xs = short2(x);
    const char2 wa = as_type<char2>(ws.x), wb = as_type<char2>(ws.y);
    const char2 xa = as_type<char2>(xs.x), xb = as_type<char2>(xs.y);
    return (int)(short(wa.x) * short(xa.x)) + (int)(short(wa.y) * short(xa.y))
         + (int)(short(wb.x) * short(xb.x)) + (int)(short(wb.y) * short(xb.y));
}

static inline int q8_0_sub_dot_p2(device const uchar *w_blk,
                                  device const uchar *x_blk,
                                  uint sub) {
    device const packed_short2 *ws = (device const packed_short2 *)(w_blk + 2);
    device const packed_short2 *xs = (device const packed_short2 *)(x_blk + 2);
    return q8_0_dot4_packed(ws[sub], xs[sub])
         + q8_0_dot4_packed(ws[4 + sub], xs[4 + sub]);
}

kernel void q8_0_projection_fused2_s32_r1_p2(device const uchar *weights [[buffer(0)]],
                                             device const uchar *input [[buffer(1)]],
                                             device float *output [[buffer(2)]],
                                             constant Q8ProjectionParams &p [[buffer(3)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 5;
    const uint batch = gid.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    uint block = 0;
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot_p2(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int   d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int   d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int   d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d,  s,  acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot_p2(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) {
        acc = acc + odd_val;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot_p2(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

// ---------------------------------------------------------------------------
// Decode candidate D5: s32_r1_u16_p2
// Combines 16-block unroll ILP with packed_short2 quant loads.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_s32_r1_u16_p2(device const uchar *weights [[buffer(0)]],
                                                 device const uchar *input [[buffer(1)]],
                                                 device float *output [[buffer(2)]],
                                                 constant Q8ProjectionParams &p [[buffer(3)]],
                                                 uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 5;
    const uint batch = gid.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    uint block = 0;
    for (; block + 15 < blocks; block += 16) {
        const ulong off0 = (ulong)(block + blk_idx) * 34;
        const ulong off1 = (ulong)(block + 8 + blk_idx) * 34;
        const float s0 = q8_0_scale_h(weight_row + off0) * q8_0_scale_h(input_row + off0);
        const int   d0 = q8_0_sub_dot_p2(weight_row + off0, input_row + off0, sub);
        const float s1 = q8_0_scale_h(weight_row + off1) * q8_0_scale_h(input_row + off1);
        const int   d1 = q8_0_sub_dot_p2(weight_row + off1, input_row + off1, sub);
        const float s0_1 = simd_shuffle_down(s0, 8);
        const float s0_2 = simd_shuffle_down(s0, 16);
        const float s0_3 = simd_shuffle_down(s0, 24);
        const int   d0_1 = simd_shuffle_down(d0, 8);
        const int   d0_2 = simd_shuffle_down(d0, 16);
        const int   d0_3 = simd_shuffle_down(d0, 24);
        const float s1_1 = simd_shuffle_down(s1, 8);
        const float s1_2 = simd_shuffle_down(s1, 16);
        const float s1_3 = simd_shuffle_down(s1, 24);
        const int   d1_1 = simd_shuffle_down(d1, 8);
        const int   d1_2 = simd_shuffle_down(d1, 16);
        const int   d1_3 = simd_shuffle_down(d1, 24);
        if (lane < 8) {
            acc = fma((float)d0,   s0,   acc);
            acc = fma((float)d0_1, s0_1, acc);
            acc = fma((float)d0_2, s0_2, acc);
            acc = fma((float)d0_3, s0_3, acc);
            acc = fma((float)d1,   s1,   acc);
            acc = fma((float)d1_1, s1_1, acc);
            acc = fma((float)d1_2, s1_2, acc);
            acc = fma((float)d1_3, s1_3, acc);
        }
    }
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot_p2(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int   d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int   d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int   d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d,  s,  acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot_p2(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) {
        acc = acc + odd_val;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot_p2(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

// ---------------------------------------------------------------------------
// Decode candidate D6: s32_r1_v2
// Packs the float scale bits and int dot into uint2 so each reduction step
// issues one vector simd_shuffle_down(uint2) instead of two scalar shuffles.
// Exact bitwise semantics via as_type<uint>/as_type<float>.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_s32_r1_v2(device const uchar *weights [[buffer(0)]],
                                             device const uchar *input [[buffer(1)]],
                                             device float *output [[buffer(2)]],
                                             constant Q8ProjectionParams &p [[buffer(3)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 5;
    const uint batch = gid.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    uint block = 0;
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const uint2 p0 = uint2(as_type<uint>(s), (uint)d);
        const uint2 p1 = simd_shuffle_down(p0, 8);
        const uint2 p2 = simd_shuffle_down(p0, 16);
        const uint2 p3 = simd_shuffle_down(p0, 24);
        if (lane < 8) {
            acc = fma((float)d, s, acc);
            acc = fma((float)(int)p1.y, as_type<float>(p1.x), acc);
            acc = fma((float)(int)p2.y, as_type<float>(p2.x), acc);
            acc = fma((float)(int)p3.y, as_type<float>(p3.x), acc);
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) {
        acc = acc + odd_val;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

// ---------------------------------------------------------------------------
// Decode candidate D7: s32_r1_u24
// 32 threads/row, 24 blocks (816 contiguous bytes) per iteration (3x8 groups).
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_s32_r1_u24(device const uchar *weights [[buffer(0)]],
                                              device const uchar *input [[buffer(1)]],
                                              device float *output [[buffer(2)]],
                                              constant Q8ProjectionParams &p [[buffer(3)]],
                                              uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 5;
    const uint batch = gid.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    uint block = 0;
    for (; block + 23 < blocks; block += 24) {
#pragma unroll
        for (uint g = 0; g < 3; ++g) {
            const uint base = block + g * 8;
            const ulong off = (ulong)(base + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            const float s1 = simd_shuffle_down(s, 8);
            const int   d1 = simd_shuffle_down(d, 8);
            const float s2 = simd_shuffle_down(s, 16);
            const int   d2 = simd_shuffle_down(d, 16);
            const float s3 = simd_shuffle_down(s, 24);
            const int   d3 = simd_shuffle_down(d, 24);
            if (lane < 8) {
                acc = fma((float)d,  s,  acc);
                acc = fma((float)d1, s1, acc);
                acc = fma((float)d2, s2, acc);
                acc = fma((float)d3, s3, acc);
            }
        }
    }
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int   d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int   d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int   d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d,  s,  acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) {
        acc = acc + odd_val;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)d, s, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

// ---------------------------------------------------------------------------
// Decode candidate D8: s32_r1_u16_m16
// 16-block unroll with no remainder loops; valid only when
// (p.cols / 32) % 16 == 0 (all real 27B/0.8B Q8_0 projection K values).
// Forth selector must fall back otherwise; isolated qualification checks the
// supported domain and fallback policy.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_s32_r1_u16_m16(device const uchar *weights [[buffer(0)]],
                                                  device const uchar *input [[buffer(1)]],
                                                  device float *output [[buffer(2)]],
                                                  constant Q8ProjectionParams &p [[buffer(3)]],
                                                  uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 5;
    const uint batch = gid.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    for (uint block = 0; block < blocks; block += 16) {
        const ulong off0 = (ulong)(block + blk_idx) * 34;
        const ulong off1 = (ulong)(block + 8 + blk_idx) * 34;
        const float s0 = q8_0_scale_h(weight_row + off0) * q8_0_scale_h(input_row + off0);
        const int   d0 = q8_0_sub_dot(weight_row + off0, input_row + off0, sub);
        const float s1 = q8_0_scale_h(weight_row + off1) * q8_0_scale_h(input_row + off1);
        const int   d1 = q8_0_sub_dot(weight_row + off1, input_row + off1, sub);
        const float s0_1 = simd_shuffle_down(s0, 8);
        const float s0_2 = simd_shuffle_down(s0, 16);
        const float s0_3 = simd_shuffle_down(s0, 24);
        const int   d0_1 = simd_shuffle_down(d0, 8);
        const int   d0_2 = simd_shuffle_down(d0, 16);
        const int   d0_3 = simd_shuffle_down(d0, 24);
        const float s1_1 = simd_shuffle_down(s1, 8);
        const float s1_2 = simd_shuffle_down(s1, 16);
        const float s1_3 = simd_shuffle_down(s1, 24);
        const int   d1_1 = simd_shuffle_down(d1, 8);
        const int   d1_2 = simd_shuffle_down(d1, 16);
        const int   d1_3 = simd_shuffle_down(d1, 24);
        if (lane < 8) {
            acc = fma((float)d0,   s0,   acc);
            acc = fma((float)d0_1, s0_1, acc);
            acc = fma((float)d0_2, s0_2, acc);
            acc = fma((float)d0_3, s0_3, acc);
            acc = fma((float)d1,   s1,   acc);
            acc = fma((float)d1_1, s1_1, acc);
            acc = fma((float)d1_2, s1_2, acc);
            acc = fma((float)d1_3, s1_3, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) acc = acc + odd_val;
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

// ---------------------------------------------------------------------------
// Prefill candidates G2/G3: packed_short2 + hoisted short4 activation unpack.
// Same exact arithmetic and register tiles as t8_r4_b4 / t8_r4_b8; halves
// quant load instructions and converts each activation chunk once per token.
// ---------------------------------------------------------------------------
static inline void q8_0_unpack_sub_w_p2(device const uchar *w_blk, uint sub,
                                        thread short4 &wa, thread short4 &wb) {
    device const packed_short2 *ws = (device const packed_short2 *)(w_blk + 2);
    const short2 a = short2(ws[sub]);
    const short2 b = short2(ws[4 + sub]);
    const char2 a0 = as_type<char2>(a.x), a1 = as_type<char2>(a.y);
    const char2 b0 = as_type<char2>(b.x), b1 = as_type<char2>(b.y);
    wa = short4((short)a0.x, (short)a0.y, (short)a1.x, (short)a1.y);
    wb = short4((short)b0.x, (short)b0.y, (short)b1.x, (short)b1.y);
}

static inline void q8_0_unpack_sub_x_s4_p2(device const uchar *x_blk, uint sub,
                                           thread short4 &xa, thread short4 &xb) {
    device const packed_short2 *xs = (device const packed_short2 *)(x_blk + 2);
    const short2 a = short2(xs[sub]);
    const short2 b = short2(xs[4 + sub]);
    const char2 a0 = as_type<char2>(a.x), a1 = as_type<char2>(a.y);
    const char2 b0 = as_type<char2>(b.x), b1 = as_type<char2>(b.y);
    xa = short4((short)a0.x, (short)a0.y, (short)a1.x, (short)a1.y);
    xb = short4((short)b0.x, (short)b0.y, (short)b1.x, (short)b1.y);
}

kernel void q8_0_projection_fused2_t8_r4_b4_p2x(device const uchar *weights [[buffer(0)]],
                                                device const uchar *input [[buffer(1)]],
                                                device float *output [[buffer(2)]],
                                                constant Q8ProjectionParams &p [[buffer(3)]],
                                                uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 4;
    const uint b0 = gid.y * 4;
    const uint count = (b0 < p.batch) ? min(4u, p.batch - b0) : 0u;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const bool v0 = (row0 < p.rows);
    const bool v1 = (row0 + 1 < p.rows);
    const bool v2 = (row0 + 2 < p.rows);
    const bool v3 = (row0 + 3 < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *w0 = weights + (ulong)(v0 ? row0 : 0) * row_bytes;
    device const uchar *w1 = weights + (ulong)(v1 ? (row0 + 1) : 0) * row_bytes;
    device const uchar *w2 = weights + (ulong)(v2 ? (row0 + 2) : 0) * row_bytes;
    device const uchar *w3 = weights + (ulong)(v3 ? (row0 + 3) : 0) * row_bytes;
    device const uchar *input_base = input + (ulong)b0 * row_bytes;

    float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float a3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (v0) {
        if (count == 4) {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w_p2(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w_p2(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w_p2(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w_p2(w3 + off, sub, wa3, wb3); }
#pragma unroll
                for (uint b = 0; b < 4; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    short4 xa, xb4;
                    q8_0_unpack_sub_x_s4_p2(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w_p2(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w_p2(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w_p2(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w_p2(w3 + off, sub, wa3, wb3); }
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    short4 xa, xb4;
                    q8_0_unpack_sub_x_s4_p2(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 4; ++b) {
        const float o0 = simd_shuffle_xor(a0[b], 4);
        const float o1 = simd_shuffle_xor(a1[b], 4);
        const float o2 = simd_shuffle_xor(a2[b], 4);
        const float o3 = simd_shuffle_xor(a3[b], 4);
        if (parity == 0) { a0[b] += o0; a1[b] += o1; a2[b] += o2; a3[b] += o3; }
    }
    if (parity == 0 && v0 && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws0 = q8_0_scale_h(w0 + off);
        short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
        q8_0_unpack_sub_w_p2(w0 + off, sub, wa0, wb0);
        float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
        if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w_p2(w1 + off, sub, wa1, wb1); }
        if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w_p2(w2 + off, sub, wa2, wb2); }
        if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w_p2(w3 + off, sub, wa3, wb3); }
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float xs = q8_0_scale_h(xb);
            short4 xa, xb4;
            q8_0_unpack_sub_x_s4_p2(xb, sub, xa, xb4);
            a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
            if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
            if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
            if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 4; ++b) {
        const float p1_0 = simd_shuffle_xor(a0[b], 1);
        const float p1_1 = simd_shuffle_xor(a1[b], 1);
        const float p1_2 = simd_shuffle_xor(a2[b], 1);
        const float p1_3 = simd_shuffle_xor(a3[b], 1);
        if (sub == 0 || sub == 2) { a0[b] += p1_0; a1[b] += p1_1; a2[b] += p1_2; a3[b] += p1_3; }
        const float p2_0 = simd_shuffle_xor(a0[b], 2);
        const float p2_1 = simd_shuffle_xor(a1[b], 2);
        const float p2_2 = simd_shuffle_xor(a2[b], 2);
        const float p2_3 = simd_shuffle_xor(a3[b], 2);
        if (sub8 == 0 && b < count) {
            const ulong base = (ulong)(b0 + b) * p.rows + row0;
            if (v0) output[base]     = a0[b] + p2_0;
            if (v1) output[base + 1] = a1[b] + p2_1;
            if (v2) output[base + 2] = a2[b] + p2_2;
            if (v3) output[base + 3] = a3[b] + p2_3;
        }
    }
}

kernel void q8_0_projection_fused2_t8_r4_b8_p2x(device const uchar *weights [[buffer(0)]],
                                                device const uchar *input [[buffer(1)]],
                                                device float *output [[buffer(2)]],
                                                constant Q8ProjectionParams &p [[buffer(3)]],
                                                uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 4;
    const uint b0 = gid.y * 8;
    const uint count = (b0 < p.batch) ? min(8u, p.batch - b0) : 0u;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const bool v0 = (row0 < p.rows);
    const bool v1 = (row0 + 1 < p.rows);
    const bool v2 = (row0 + 2 < p.rows);
    const bool v3 = (row0 + 3 < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *w0 = weights + (ulong)(v0 ? row0 : 0) * row_bytes;
    device const uchar *w1 = weights + (ulong)(v1 ? (row0 + 1) : 0) * row_bytes;
    device const uchar *w2 = weights + (ulong)(v2 ? (row0 + 2) : 0) * row_bytes;
    device const uchar *w3 = weights + (ulong)(v3 ? (row0 + 3) : 0) * row_bytes;
    device const uchar *input_base = input + (ulong)b0 * row_bytes;

    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (v0) {
        if (count == 8) {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w_p2(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w_p2(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w_p2(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w_p2(w3 + off, sub, wa3, wb3); }
#pragma unroll
                for (uint b = 0; b < 8; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    short4 xa, xb4;
                    q8_0_unpack_sub_x_s4_p2(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w_p2(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w_p2(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w_p2(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w_p2(w3 + off, sub, wa3, wb3); }
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    short4 xa, xb4;
                    q8_0_unpack_sub_x_s4_p2(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 8; ++b) {
        const float o0 = simd_shuffle_xor(a0[b], 4);
        const float o1 = simd_shuffle_xor(a1[b], 4);
        const float o2 = simd_shuffle_xor(a2[b], 4);
        const float o3 = simd_shuffle_xor(a3[b], 4);
        if (parity == 0) { a0[b] += o0; a1[b] += o1; a2[b] += o2; a3[b] += o3; }
    }
    if (parity == 0 && v0 && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws0 = q8_0_scale_h(w0 + off);
        short4 wa0, wb0, wa1 = short4(0), wb1 = short4(0), wa2 = short4(0), wb2 = short4(0), wa3 = short4(0), wb3 = short4(0);
        q8_0_unpack_sub_w_p2(w0 + off, sub, wa0, wb0);
        float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
        if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w_p2(w1 + off, sub, wa1, wb1); }
        if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w_p2(w2 + off, sub, wa2, wb2); }
        if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w_p2(w3 + off, sub, wa3, wb3); }
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float xs = q8_0_scale_h(xb);
            short4 xa, xb4;
            q8_0_unpack_sub_x_s4_p2(xb, sub, xa, xb4);
            a0[b] = fma((float)q8_0_dot8_s4_s4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
            if (v1) a1[b] = fma((float)q8_0_dot8_s4_s4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
            if (v2) a2[b] = fma((float)q8_0_dot8_s4_s4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
            if (v3) a3[b] = fma((float)q8_0_dot8_s4_s4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 8; ++b) {
        const float p1_0 = simd_shuffle_xor(a0[b], 1);
        const float p1_1 = simd_shuffle_xor(a1[b], 1);
        const float p1_2 = simd_shuffle_xor(a2[b], 1);
        const float p1_3 = simd_shuffle_xor(a3[b], 1);
        if (sub == 0 || sub == 2) { a0[b] += p1_0; a1[b] += p1_1; a2[b] += p1_2; a3[b] += p1_3; }
        const float p2_0 = simd_shuffle_xor(a0[b], 2);
        const float p2_1 = simd_shuffle_xor(a1[b], 2);
        const float p2_2 = simd_shuffle_xor(a2[b], 2);
        const float p2_3 = simd_shuffle_xor(a3[b], 2);
        if (sub8 == 0 && b < count) {
            const ulong base = (ulong)(b0 + b) * p.rows + row0;
            if (v0) output[base]     = a0[b] + p2_0;
            if (v1) output[base + 1] = a1[b] + p2_1;
            if (v2) output[base + 2] = a2[b] + p2_2;
            if (v3) output[base + 3] = a3[b] + p2_3;
        }
    }
}
