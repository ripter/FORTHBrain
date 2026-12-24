// R003.G.2B qualification negative controls (test-only; never in production
// pipelines). Appended after the production shader for verification runs.
// Each control intentionally violates one strict contract property from the
// same s32_r1_u16 decode structure so the qualification harness must detect it.

kernel void q8_0_neg_wrong_block(device const uchar *weights [[buffer(0)]],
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
    for (uint block = 0; block < blocks; block += 8) {
        // WRONG: permutes block addressing within each 8-block window.
        const uint b = block + ((blk_idx + 1) & 7);
        const ulong off = (ulong)(b < blocks ? b : blocks - 1) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d, s, acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) acc = acc + odd_val;
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

kernel void q8_0_neg_int16_accum(device const uchar *weights [[buffer(0)]],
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
    for (uint block = 0; block < blocks; block += 8) {
        const uint b = block + blk_idx;
        if (b >= blocks) continue;
        const ulong off = (ulong)b * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        // WRONG: narrows the 8-product sub-dot through signed 16-bit wrap.
        const int exact = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const int d = (int)(short)exact;
        const float s1 = simd_shuffle_down(s, 8);
        const int d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d, s, acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) acc = acc + odd_val;
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

kernel void q8_0_neg_wrong_scale(device const uchar *weights [[buffer(0)]],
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
    for (uint block = 0; block < blocks; block += 8) {
        const uint b = block + blk_idx;
        if (b >= blocks) continue;
        const ulong off = (ulong)b * 34;
        // WRONG: omits input activation scale.
        const float s = q8_0_scale_h(weight_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d, s, acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (lane < 4) acc = acc + odd_val;
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) output[(ulong)batch * p.rows + row] = acc + peer2;
}

kernel void q8_0_neg_rounding_order(device const uchar *weights [[buffer(0)]],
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
        const float s0_1 = simd_shuffle_down(s0, 8), s0_2 = simd_shuffle_down(s0, 16), s0_3 = simd_shuffle_down(s0, 24);
        const int   d0_1 = simd_shuffle_down(d0, 8), d0_2 = simd_shuffle_down(d0, 16), d0_3 = simd_shuffle_down(d0, 24);
        const float s1_1 = simd_shuffle_down(s1, 8), s1_2 = simd_shuffle_down(s1, 16), s1_3 = simd_shuffle_down(s1, 24);
        const int   d1_1 = simd_shuffle_down(d1, 8), d1_2 = simd_shuffle_down(d1, 16), d1_3 = simd_shuffle_down(d1, 24);
        if (lane < 8) {
            // WRONG: accumulate the 16-block window in reverse order.
            acc = fma((float)d1_3, s1_3, acc);
            acc = fma((float)d1_2, s1_2, acc);
            acc = fma((float)d1_1, s1_1, acc);
            acc = fma((float)d1,   s1,   acc);
            acc = fma((float)d0_3, s0_3, acc);
            acc = fma((float)d0_2, s0_2, acc);
            acc = fma((float)d0_1, s0_1, acc);
            acc = fma((float)d0,   s0,   acc);
        }
    }
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8), s2 = simd_shuffle_down(s, 16), s3 = simd_shuffle_down(s, 24);
        const int   d1 = simd_shuffle_down(d, 8), d2 = simd_shuffle_down(d, 16), d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d3, s3, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d,  s,  acc);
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

kernel void q8_0_neg_wrong_placement(device const uchar *weights [[buffer(0)]],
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
    for (uint block = 0; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d, s, acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    // WRONG: rotates output row placement.
    if (lane == 0) {
        const uint dst_row = (row + 1 < p.rows) ? row + 1 : 0;
        output[(ulong)batch * p.rows + dst_row] = acc + peer2;
    }
}

kernel void q8_0_neg_oob_write(device const uchar *weights [[buffer(0)]],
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
    for (uint block = 0; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float s = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
        const int d = q8_0_sub_dot(weight_row + off, input_row + off, sub);
        const float s1 = simd_shuffle_down(s, 8);
        const int d1 = simd_shuffle_down(d, 8);
        const float s2 = simd_shuffle_down(s, 16);
        const int d2 = simd_shuffle_down(d, 16);
        const float s3 = simd_shuffle_down(s, 24);
        const int d3 = simd_shuffle_down(d, 24);
        if (lane < 8) {
            acc = fma((float)d, s, acc);
            acc = fma((float)d1, s1, acc);
            acc = fma((float)d2, s2, acc);
            acc = fma((float)d3, s3, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (lane == 0 || lane == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (lane == 0) {
        output[(ulong)batch * p.rows + row] = acc + peer2;
        // WRONG: writes past the valid output domain into the guard area.
        if (row == 0 && batch == 0) output[(ulong)p.batch * p.rows + 4] = 1.0f;
    }
}
