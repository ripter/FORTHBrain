// R003.F.1 experimental binary32 Metal Q8_0 projection kernels.
// Preserves all R003.E shaders and adds bounded SIMD-group / vectorized
// decode optimization candidates.
//
// Alignment invariants:
//   sizeof(block_q8_0) == 34 bytes (2-byte aligned, NOT 4-byte aligned).
//   Every odd block starts at an odd multiple of 2 bytes.  All typed loads
//   use ONLY `half` (2B) or `short` (2B, unpacked as char2).  No 4B casts.
//
// Integer dot overflow invariant:
//   (-128) * (-128) = 16384 fits in signed 16-bit `short` (max 32767),
//   whereas the sum of two such products (32768) does NOT.  Every product
//   is widened to 32-bit `int` BEFORE accumulation.
//
// SIMD shuffle invariant:
//   All `simd_shuffle*` and `simd_sum` calls execute unconditionally across
//   all 32 lanes.  Forth always dispatches grid_x and threads_x as exact
//   multiples of 32 for SIMD kernels.  Fast math is OFF (compile_flags = 0).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct VectorParams { uint count; };
struct GemvParams { uint rows; uint cols; };
struct GemmParams { uint batch; uint rows; uint cols; uint inner; };
struct Q8ProjectionParams { uint batch; uint rows; uint cols; uint reserved; };

kernel void vector_add(device const float *lhs [[buffer(0)]],
                       device const float *rhs [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant VectorParams &p [[buffer(3)]],
                       uint index [[thread_position_in_grid]]) {
    if (index < p.count) output[index] = lhs[index] + rhs[index];
}

kernel void dot_product(device const float *lhs [[buffer(0)]],
                        device const float *rhs [[buffer(1)]],
                        device float *output [[buffer(2)]],
                        constant VectorParams &p [[buffer(3)]],
                        uint lane [[thread_position_in_threadgroup]],
                        uint lanes [[threads_per_threadgroup]]) {
    threadgroup float partial[256];
    float sum = 0.0f;
    for (uint index = lane; index < p.count; index += lanes) {
        sum += lhs[index] * rhs[index];
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = lanes / 2; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) output[0] = partial[0];
}

kernel void dense_gemv(device const float *weights [[buffer(0)]],
                       device const float *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant GemvParams &p [[buffer(3)]],
                       uint row [[thread_position_in_grid]]) {
    if (row >= p.rows) return;
    const device float *weight_row = weights + (ulong)row * p.cols;
    float sum = 0.0f;
    for (uint col = 0; col < p.cols; ++col) {
        sum += weight_row[col] * input[col];
    }
    output[row] = sum;
}

kernel void dense_batched_gemm(device const float *weights [[buffer(0)]],
                               device const float *input [[buffer(1)]],
                               device float *output [[buffer(2)]],
                               constant GemmParams &p [[buffer(3)]],
                               uint3 index [[thread_position_in_grid]]) {
    const uint col = index.x;
    const uint row = index.y;
    const uint batch = index.z;
    if (batch >= p.batch || row >= p.rows || col >= p.cols) return;
    const device float *weight_row = weights + (ulong)row * p.inner;
    const device float *input_batch = input + (ulong)batch * p.inner * p.cols;
    float sum = 0.0f;
    for (uint inner = 0; inner < p.inner; ++inner) {
        sum += weight_row[inner] * input_batch[(ulong)inner * p.cols + col];
    }
    output[((ulong)batch * p.rows + row) * p.cols + col] = sum;
}

static inline float q8_0_scale(device const uchar *block) {
    const ushort bits = (ushort)block[0] | ((ushort)block[1] << 8);
    return (float)as_type<half>(bits);
}

// 2-byte aligned scale load (every Q8_0 block offset is even).
static inline float q8_0_scale_h(device const uchar *block) {
    return (float)(*(device const half *)block);
}

// 2-byte aligned pair of signed int8 values multiplied and widened safely to int.
static inline int q8_0_dot2_short(short w_s, short x_s) {
    const char2 w = as_type<char2>(w_s);
    const char2 x = as_type<char2>(x_s);
    return (int)(short(w.x) * short(x.x)) + (int)(short(w.y) * short(x.y));
}

// Exact SDOT lane `sub` (0..3) using 2-byte aligned short loads.
// Mirrors bytes [2 + sub*4 .. 5 + sub*4] and [18 + sub*4 .. 21 + sub*4].
static inline int q8_0_sub_dot(device const uchar *w_blk,
                               device const uchar *x_blk,
                               uint sub) {
    device const short *ws = (device const short *)(w_blk + 2);
    device const short *xs = (device const short *)(x_blk + 2);
    const uint i0 = sub * 2;
    const uint i1 = 8 + sub * 2;
    return q8_0_dot2_short(ws[i0],     xs[i0])
         + q8_0_dot2_short(ws[i0 + 1], xs[i0 + 1])
         + q8_0_dot2_short(ws[i1],     xs[i1])
         + q8_0_dot2_short(ws[i1 + 1], xs[i1 + 1]);
}

// Same as q8_0_sub_dot, with preloaded activation shorts for multi-row reuse.
static inline int q8_0_sub_dot_xreg(device const uchar *w_blk,
                                    short x0, short x1, short x2, short x3,
                                    uint sub) {
    device const short *ws = (device const short *)(w_blk + 2);
    const uint i0 = sub * 2;
    const uint i1 = 8 + sub * 2;
    return q8_0_dot2_short(ws[i0],     x0)
         + q8_0_dot2_short(ws[i0 + 1], x1)
         + q8_0_dot2_short(ws[i1],     x2)
         + q8_0_dot2_short(ws[i1 + 1], x3);
}

// ===========================================================================
// Preserved R003.E reference kernels
// ===========================================================================

kernel void q8_0_projection(device const uchar *weights [[buffer(0)]],
                            device const uchar *input [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant Q8ProjectionParams &p [[buffer(3)]],
                            uint2 index [[thread_position_in_grid]]) {
    const uint row = index.x;
    const uint batch = index.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint blocks = p.cols / 32;
    device const uchar *weight_row = weights + (ulong)row * blocks * 34;
    device const uchar *input_row = input + (ulong)batch * blocks * 34;
    float sum = 0.0f;
    for (uint block = 0; block < blocks; ++block) {
        device const uchar *weight_block = weight_row + block * 34;
        device const uchar *input_block = input_row + block * 34;
        int integer_dot = 0;
        for (uint element = 0; element < 32; ++element) {
            integer_dot += (int)(char)weight_block[2 + element] *
                           (int)(char)input_block[2 + element];
        }
        sum += q8_0_scale(weight_block) * q8_0_scale(input_block) *
               (float)integer_dot;
    }
    output[(ulong)batch * p.rows + row] = sum;
}

kernel void q8_0_projection_simd(device const uchar *weights [[buffer(0)]],
                                 device const uchar *input [[buffer(1)]],
                                 device float *output [[buffer(2)]],
                                 constant Q8ProjectionParams &p [[buffer(3)]],
                                 uint3 lane3 [[thread_position_in_threadgroup]],
                                 uint3 group [[threadgroup_position_in_grid]]) {
    const uint lane = lane3.x;
    const uint row = group.x;
    const uint batch = group.y;
    if (row >= p.rows || batch >= p.batch || lane >= 32) return;
    const uint blocks = p.cols / 32;
    device const uchar *weight_row = weights + (ulong)row * blocks * 34;
    device const uchar *input_row = input + (ulong)batch * blocks * 34;
    float sum = 0.0f;
    for (uint block = lane; block < blocks; block += 32) {
        device const uchar *weight_block = weight_row + block * 34;
        device const uchar *input_block = input_row + block * 34;
        int integer_dot = 0;
#pragma unroll
        for (uint element = 0; element < 32; ++element) {
            integer_dot += (int)(char)weight_block[2 + element] *
                           (int)(char)input_block[2 + element];
        }
        sum += q8_0_scale(weight_block) * q8_0_scale(input_block) *
               (float)integer_dot;
    }
    sum = simd_sum(sum);
    if (lane == 0) output[(ulong)batch * p.rows + row] = sum;
}

static inline int4 q8_0_sdot_lanes(device const uchar *weight_block,
                                   device const uchar *input_block) {
    int4 dots = int4(0);
#pragma unroll
    for (uint lane = 0; lane < 4; ++lane) {
#pragma unroll
        for (uint element = 0; element < 4; ++element) {
            const uint first = 2 + lane * 4 + element;
            const uint second = 18 + lane * 4 + element;
            dots[lane] += (int)(char)weight_block[first] *
                          (int)(char)input_block[first];
            dots[lane] += (int)(char)weight_block[second] *
                          (int)(char)input_block[second];
        }
    }
    return dots;
}

static inline float4 q8_0_fma_lanes(device const uchar *weight_block,
                                    device const uchar *input_block,
                                    float4 accumulator) {
    const float scale = q8_0_scale(weight_block) * q8_0_scale(input_block);
    return fma(float4(q8_0_sdot_lanes(weight_block, input_block)),
               float4(scale), accumulator);
}

// Incumbent default kernel (`b1`): 1 thread per (row, batch), scalar uchar loads.
kernel void q8_0_projection_fused2(device const uchar *weights [[buffer(0)]],
                                   device const uchar *input [[buffer(1)]],
                                   device float *output [[buffer(2)]],
                                   constant Q8ProjectionParams &p [[buffer(3)]],
                                   uint2 index [[thread_position_in_grid]]) {
    const uint row = index.x;
    const uint batch = index.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint blocks = p.cols / 32;
    device const uchar *weight_row = weights + (ulong)row * blocks * 34;
    device const uchar *input_row = input + (ulong)batch * blocks * 34;
    float4 even = float4(0.0f);
    float4 odd = float4(0.0f);
    uint block = 0;
    for (; block + 1 < blocks; block += 2) {
        even = q8_0_fma_lanes(weight_row + block * 34,
                              input_row + block * 34, even);
        odd = q8_0_fma_lanes(weight_row + (block + 1) * 34,
                             input_row + (block + 1) * 34, odd);
    }
    float4 accumulator = even + odd;
    if (block < blocks) {
        accumulator = q8_0_fma_lanes(weight_row + block * 34,
                                     input_row + block * 34, accumulator);
    }
    const float first = accumulator.x + accumulator.y;
    const float second = accumulator.z + accumulator.w;
    output[(ulong)batch * p.rows + row] = first + second;
}

static inline void q8_0_load_block(device const uchar *block,
                                   thread float &scale,
                                   thread char (&vals)[32]) {
    scale = q8_0_scale(block);
#pragma unroll
    for (uint i = 0; i < 32; ++i) {
        vals[i] = (char)block[2 + i];
    }
}

static inline int4 q8_0_sdot_lanes_reg(thread const char (&w)[32],
                                       device const uchar *input_block) {
    int4 dots = int4(0);
#pragma unroll
    for (uint lane = 0; lane < 4; ++lane) {
#pragma unroll
        for (uint element = 0; element < 4; ++element) {
            const uint first = lane * 4 + element;
            const uint second = 16 + lane * 4 + element;
            dots[lane] += (int)w[first] * (int)(char)input_block[2 + first];
            dots[lane] += (int)w[second] * (int)(char)input_block[2 + second];
        }
    }
    return dots;
}

static inline float4 q8_0_fma_lanes_reg(thread const char (&w)[32],
                                        float ws,
                                        device const uchar *input_block,
                                        float4 accumulator) {
    const float scale = ws * q8_0_scale(input_block);
    return fma(float4(q8_0_sdot_lanes_reg(w, input_block)),
               float4(scale), accumulator);
}

static inline float q8_0_reduce4(float4 accumulator) {
    const float first = accumulator.x + accumulator.y;
    const float second = accumulator.z + accumulator.w;
    return first + second;
}

// Archived diagnostic kernel (`b4`): 4-token register tile, bit-identical to b1.
kernel void q8_0_projection_fused2_b4(device const uchar *weights [[buffer(0)]],
                                      device const uchar *input [[buffer(1)]],
                                      device float *output [[buffer(2)]],
                                      constant Q8ProjectionParams &p [[buffer(3)]],
                                      uint2 index [[thread_position_in_grid]]) {
    const uint row = index.x;
    const uint b0 = index.y * 4;
    if (row >= p.rows || b0 >= p.batch) return;
    const uint count = min(4u, p.batch - b0);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *in0 = input + (ulong)b0 * row_bytes;
    device const uchar *in1 = in0 + row_bytes;
    device const uchar *in2 = in1 + row_bytes;
    device const uchar *in3 = in2 + row_bytes;

    float4 even0 = float4(0.0f), odd0 = float4(0.0f);
    float4 even1 = float4(0.0f), odd1 = float4(0.0f);
    float4 even2 = float4(0.0f), odd2 = float4(0.0f);
    float4 even3 = float4(0.0f), odd3 = float4(0.0f);

    float ws0, ws1;
    char w0[32], w1[32];
    uint block = 0;
    for (; block + 1 < blocks; block += 2) {
        const ulong off0 = (ulong)block * 34;
        const ulong off1 = off0 + 34;
        q8_0_load_block(weight_row + off0, ws0, w0);
        q8_0_load_block(weight_row + off1, ws1, w1);
        even0 = q8_0_fma_lanes_reg(w0, ws0, in0 + off0, even0);
        odd0  = q8_0_fma_lanes_reg(w1, ws1, in0 + off1, odd0);
        if (count > 1) {
            even1 = q8_0_fma_lanes_reg(w0, ws0, in1 + off0, even1);
            odd1  = q8_0_fma_lanes_reg(w1, ws1, in1 + off1, odd1);
        }
        if (count > 2) {
            even2 = q8_0_fma_lanes_reg(w0, ws0, in2 + off0, even2);
            odd2  = q8_0_fma_lanes_reg(w1, ws1, in2 + off1, odd2);
        }
        if (count > 3) {
            even3 = q8_0_fma_lanes_reg(w0, ws0, in3 + off0, even3);
            odd3  = q8_0_fma_lanes_reg(w1, ws1, in3 + off1, odd3);
        }
    }
    float4 acc0 = even0 + odd0;
    float4 acc1 = even1 + odd1;
    float4 acc2 = even2 + odd2;
    float4 acc3 = even3 + odd3;
    if (block < blocks) {
        const ulong off = (ulong)block * 34;
        q8_0_load_block(weight_row + off, ws0, w0);
        acc0 = q8_0_fma_lanes_reg(w0, ws0, in0 + off, acc0);
        if (count > 1) acc1 = q8_0_fma_lanes_reg(w0, ws0, in1 + off, acc1);
        if (count > 2) acc2 = q8_0_fma_lanes_reg(w0, ws0, in2 + off, acc2);
        if (count > 3) acc3 = q8_0_fma_lanes_reg(w0, ws0, in3 + off, acc3);
    }
    output[(ulong)b0 * p.rows + row] = q8_0_reduce4(acc0);
    if (count > 1) output[(ulong)(b0 + 1) * p.rows + row] = q8_0_reduce4(acc1);
    if (count > 2) output[(ulong)(b0 + 2) * p.rows + row] = q8_0_reduce4(acc2);
    if (count > 3) output[(ulong)(b0 + 3) * p.rows + row] = q8_0_reduce4(acc3);
}

// ===========================================================================
// R003.F.1 Candidate 1: `f2_vec` (ablation)
// 1 thread per (row, batch), 2-byte aligned half/short loads, exact fused2.
// Isolates load/unpack vectorization without changing thread mapping.
// ===========================================================================
static inline float4 q8_0_fma_lanes_vec(device const uchar *w_blk,
                                        device const uchar *x_blk,
                                        float4 acc) {
    const float scale = q8_0_scale_h(w_blk) * q8_0_scale_h(x_blk);
    const int4 dots = int4(q8_0_sub_dot(w_blk, x_blk, 0),
                           q8_0_sub_dot(w_blk, x_blk, 1),
                           q8_0_sub_dot(w_blk, x_blk, 2),
                           q8_0_sub_dot(w_blk, x_blk, 3));
    return fma(float4(dots), float4(scale), acc);
}

kernel void q8_0_projection_fused2_vec(device const uchar *weights [[buffer(0)]],
                                       device const uchar *input [[buffer(1)]],
                                       device float *output [[buffer(2)]],
                                       constant Q8ProjectionParams &p [[buffer(3)]],
                                       uint2 index [[thread_position_in_grid]]) {
    const uint row = index.x;
    const uint batch = index.y;
    if (row >= p.rows || batch >= p.batch) return;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)row * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;
    float4 even = float4(0.0f);
    float4 odd = float4(0.0f);
    uint block = 0;
    for (; block + 1 < blocks; block += 2) {
        even = q8_0_fma_lanes_vec(weight_row + (ulong)block * 34,
                                  input_row + (ulong)block * 34, even);
        odd  = q8_0_fma_lanes_vec(weight_row + (ulong)(block + 1) * 34,
                                  input_row + (ulong)(block + 1) * 34, odd);
    }
    float4 acc = even + odd;
    if (block < blocks) {
        acc = q8_0_fma_lanes_vec(weight_row + (ulong)block * 34,
                                 input_row + (ulong)block * 34, acc);
    }
    output[(ulong)batch * p.rows + row] = (acc.x + acc.y) + (acc.z + acc.w);
}

// ===========================================================================
// R003.F.1 Candidate 2: `f2_t8_r1`
// Exact fused2, 8 threads/row (4 rows per 32-thread SIMD group).
// sub8 0..3 accumulate EVEN blocks for SDOT lanes 0..3;
// sub8 4..7 accumulate ODD  blocks for SDOT lanes 0..3.
// ZERO shuffles inside the K loop. 68B contiguous weight reads per 8 threads.
// Dispatch: grid_x = ((M + 3) / 4) * 32, tg_x = multiple of 32.
// ===========================================================================
kernel void q8_0_projection_fused2_t8_r1(device const uchar *weights [[buffer(0)]],
                                         device const uchar *input [[buffer(1)]],
                                         device float *output [[buffer(2)]],
                                         constant Q8ProjectionParams &p [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint batch = gid.y;
    if (batch >= p.batch) return;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const bool valid_row = (row < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)(valid_row ? row : 0) * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float acc = 0.0f;
    uint block = 0;
    if (valid_row) {
        for (; block + 1 < blocks; block += 2) {
            const ulong off = (ulong)(block + parity) * 34;
            const float scale = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int dot = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)dot, scale, acc);
        }
    }
    const float odd_val = simd_shuffle_xor(acc, 4);
    if (parity == 0) {
        acc = acc + odd_val;
        if (valid_row && (blocks & 1)) {
            const ulong off = (ulong)(blocks - 1) * 34;
            const float scale = q8_0_scale_h(weight_row + off) * q8_0_scale_h(input_row + off);
            const int dot = q8_0_sub_dot(weight_row + off, input_row + off, sub);
            acc = fma((float)dot, scale, acc);
        }
    }
    const float peer1 = simd_shuffle_xor(acc, 1);
    if (sub == 0 || sub == 2) acc = acc + peer1;
    const float peer2 = simd_shuffle_xor(acc, 2);
    if (sub8 == 0 && valid_row) {
        output[(ulong)batch * p.rows + row] = acc + peer2;
    }
}

// ===========================================================================
// R003.F.1 Candidate 3: `f2_t8_r4`
// Exact fused2, 8 threads per 4 rows (16 rows per 32-thread SIMD group).
// 4x activation reuse in registers, ZERO shuffles inside K loop.
// Dispatch: grid_x = ((M + 15) / 16) * 32, tg_x = multiple of 32.
// ===========================================================================
kernel void q8_0_projection_fused2_t8_r4(device const uchar *weights [[buffer(0)]],
                                         device const uchar *input [[buffer(1)]],
                                         device float *output [[buffer(2)]],
                                         constant Q8ProjectionParams &p [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 4;
    const uint batch = gid.y;
    if (batch >= p.batch) return;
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
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    const uint i0 = sub * 2;
    const uint i1 = 8 + sub * 2;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint block = 0;
    if (v0) {
        for (; block + 1 < blocks; block += 2) {
            const ulong off = (ulong)(block + parity) * 34;
            const float xs = q8_0_scale_h(input_row + off);
            device const short *xsp = (device const short *)(input_row + off + 2);
            const short x0 = xsp[i0], x1 = xsp[i0 + 1], x2 = xsp[i1], x3 = xsp[i1 + 1];

            a0 = fma((float)q8_0_sub_dot_xreg(w0 + off, x0, x1, x2, x3, sub),
                     q8_0_scale_h(w0 + off) * xs, a0);
            if (v1) a1 = fma((float)q8_0_sub_dot_xreg(w1 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w1 + off) * xs, a1);
            if (v2) a2 = fma((float)q8_0_sub_dot_xreg(w2 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w2 + off) * xs, a2);
            if (v3) a3 = fma((float)q8_0_sub_dot_xreg(w3 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w3 + off) * xs, a3);
        }
    }
    const float o0 = simd_shuffle_xor(a0, 4);
    const float o1 = simd_shuffle_xor(a1, 4);
    const float o2 = simd_shuffle_xor(a2, 4);
    const float o3 = simd_shuffle_xor(a3, 4);
    if (parity == 0) {
        a0 += o0; a1 += o1; a2 += o2; a3 += o3;
        if (v0 && (blocks & 1)) {
            const ulong off = (ulong)(blocks - 1) * 34;
            const float xs = q8_0_scale_h(input_row + off);
            device const short *xsp = (device const short *)(input_row + off + 2);
            const short x0 = xsp[i0], x1 = xsp[i0 + 1], x2 = xsp[i1], x3 = xsp[i1 + 1];
            a0 = fma((float)q8_0_sub_dot_xreg(w0 + off, x0, x1, x2, x3, sub),
                     q8_0_scale_h(w0 + off) * xs, a0);
            if (v1) a1 = fma((float)q8_0_sub_dot_xreg(w1 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w1 + off) * xs, a1);
            if (v2) a2 = fma((float)q8_0_sub_dot_xreg(w2 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w2 + off) * xs, a2);
            if (v3) a3 = fma((float)q8_0_sub_dot_xreg(w3 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w3 + off) * xs, a3);
        }
    }
    const float p1_0 = simd_shuffle_xor(a0, 1);
    const float p1_1 = simd_shuffle_xor(a1, 1);
    const float p1_2 = simd_shuffle_xor(a2, 1);
    const float p1_3 = simd_shuffle_xor(a3, 1);
    if (sub == 0 || sub == 2) { a0 += p1_0; a1 += p1_1; a2 += p1_2; a3 += p1_3; }
    const float p2_0 = simd_shuffle_xor(a0, 2);
    const float p2_1 = simd_shuffle_xor(a1, 2);
    const float p2_2 = simd_shuffle_xor(a2, 2);
    const float p2_3 = simd_shuffle_xor(a3, 2);
    if (sub8 == 0) {
        const ulong base = (ulong)batch * p.rows + row0;
        if (v0) output[base]     = a0 + p2_0;
        if (v1) output[base + 1] = a1 + p2_1;
        if (v2) output[base + 2] = a2 + p2_2;
        if (v3) output[base + 3] = a3 + p2_3;
    }
}

// ===========================================================================
// R003.F.1 Candidate 4: `f2_s32_r1`
// Exact fused2, 32 threads/row (1 SIMD group per row).
// Each main loop iteration reads 8 consecutive blocks (272 contiguous bytes)
// and reduces them via simd_shuffle_down into exact even/odd FMA order.
// Dispatch: grid_x = M * 32, tg_x = multiple of 32.
// ===========================================================================
kernel void q8_0_projection_fused2_s32_r1(device const uchar *weights [[buffer(0)]],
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

// ===========================================================================
// R003.F.1 Candidate 5: `f2_s32_r2`
// Exact fused2, 32 threads per 2 rows (1 SIMD group per 2 rows).
// 2x activation reuse in registers, 272B contiguous weight loads/row.
// Dispatch: grid_x = ((M + 1) / 2) * 32, tg_x = multiple of 32.
// ===========================================================================
kernel void q8_0_projection_fused2_s32_r2(device const uchar *weights [[buffer(0)]],
                                          device const uchar *input [[buffer(1)]],
                                          device float *output [[buffer(2)]],
                                          constant Q8ProjectionParams &p [[buffer(3)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 5) * 2;
    const uint batch = gid.y;
    if (row0 >= p.rows || batch >= p.batch) return;
    const bool v1 = (row0 + 1 < p.rows);
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint i0 = sub * 2;
    const uint i1 = 8 + sub * 2;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *w0 = weights + (ulong)row0 * row_bytes;
    device const uchar *w1 = weights + (ulong)(v1 ? (row0 + 1) : row0) * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float a0 = 0.0f, a1 = 0.0f;
    uint block = 0;
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float xs = q8_0_scale_h(input_row + off);
        device const short *xsp = (device const short *)(input_row + off + 2);
        const short x0 = xsp[i0], x1 = xsp[i0 + 1], x2 = xsp[i1], x3 = xsp[i1 + 1];

        const float s0 = q8_0_scale_h(w0 + off) * xs;
        const int   d0 = q8_0_sub_dot_xreg(w0 + off, x0, x1, x2, x3, sub);
        const float s1 = v1 ? (q8_0_scale_h(w1 + off) * xs) : 0.0f;
        const int   d1 = v1 ? q8_0_sub_dot_xreg(w1 + off, x0, x1, x2, x3, sub) : 0;

        const float s0_1 = simd_shuffle_down(s0, 8),  s0_2 = simd_shuffle_down(s0, 16), s0_3 = simd_shuffle_down(s0, 24);
        const int   d0_1 = simd_shuffle_down(d0, 8),  d0_2 = simd_shuffle_down(d0, 16), d0_3 = simd_shuffle_down(d0, 24);
        const float s1_1 = simd_shuffle_down(s1, 8),  s1_2 = simd_shuffle_down(s1, 16), s1_3 = simd_shuffle_down(s1, 24);
        const int   d1_1 = simd_shuffle_down(d1, 8),  d1_2 = simd_shuffle_down(d1, 16), d1_3 = simd_shuffle_down(d1, 24);
        if (lane < 8) {
            a0 = fma((float)d0,   s0,   a0);
            a0 = fma((float)d0_1, s0_1, a0);
            a0 = fma((float)d0_2, s0_2, a0);
            a0 = fma((float)d0_3, s0_3, a0);
            if (v1) {
                a1 = fma((float)d1,   s1,   a1);
                a1 = fma((float)d1_1, s1_1, a1);
                a1 = fma((float)d1_2, s1_2, a1);
                a1 = fma((float)d1_3, s1_3, a1);
            }
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float xs = q8_0_scale_h(input_row + off);
            device const short *xsp = (device const short *)(input_row + off + 2);
            const short x0 = xsp[i0], x1 = xsp[i0 + 1], x2 = xsp[i1], x3 = xsp[i1 + 1];
            a0 = fma((float)q8_0_sub_dot_xreg(w0 + off, x0, x1, x2, x3, sub),
                     q8_0_scale_h(w0 + off) * xs, a0);
            if (v1) a1 = fma((float)q8_0_sub_dot_xreg(w1 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w1 + off) * xs, a1);
        }
    }
    const float o0 = simd_shuffle_xor(a0, 4);
    const float o1 = simd_shuffle_xor(a1, 4);
    if (lane < 4) {
        a0 += o0; a1 += o1;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float xs = q8_0_scale_h(input_row + off);
            device const short *xsp = (device const short *)(input_row + off + 2);
            const short x0 = xsp[i0], x1 = xsp[i0 + 1], x2 = xsp[i1], x3 = xsp[i1 + 1];
            a0 = fma((float)q8_0_sub_dot_xreg(w0 + off, x0, x1, x2, x3, sub),
                     q8_0_scale_h(w0 + off) * xs, a0);
            if (v1) a1 = fma((float)q8_0_sub_dot_xreg(w1 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w1 + off) * xs, a1);
        }
    }
    const float p1_0 = simd_shuffle_xor(a0, 1);
    const float p1_1 = simd_shuffle_xor(a1, 1);
    if (lane == 0 || lane == 2) { a0 += p1_0; a1 += p1_1; }
    const float p2_0 = simd_shuffle_xor(a0, 2);
    const float p2_1 = simd_shuffle_xor(a1, 2);
    if (lane == 0) {
        const ulong base = (ulong)batch * p.rows + row0;
        output[base] = a0 + p2_0;
        if (v1) output[base + 1] = a1 + p2_1;
    }
}

// ===========================================================================
// R003.F.1 Candidate 6: `f2_s32_r4`
// Exact fused2, 32 threads per 4 rows (1 SIMD group per 4 rows).
// 4x activation reuse in registers, 272B contiguous weight loads/row.
// Dispatch: grid_x = ((M + 3) / 4) * 32, tg_x = multiple of 32.
// ===========================================================================
kernel void q8_0_projection_fused2_s32_r4(device const uchar *weights [[buffer(0)]],
                                          device const uchar *input [[buffer(1)]],
                                          device float *output [[buffer(2)]],
                                          constant Q8ProjectionParams &p [[buffer(3)]],
                                          uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 5) * 4;
    const uint batch = gid.y;
    if (row0 >= p.rows || batch >= p.batch) return;
    const bool v1 = (row0 + 1 < p.rows);
    const bool v2 = (row0 + 2 < p.rows);
    const bool v3 = (row0 + 3 < p.rows);
    const uint lane = gid.x & 31;
    const uint blk_idx = lane >> 2;
    const uint sub = lane & 3;
    const uint i0 = sub * 2;
    const uint i1 = 8 + sub * 2;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *w0 = weights + (ulong)row0 * row_bytes;
    device const uchar *w1 = weights + (ulong)(v1 ? (row0 + 1) : row0) * row_bytes;
    device const uchar *w2 = weights + (ulong)(v2 ? (row0 + 2) : row0) * row_bytes;
    device const uchar *w3 = weights + (ulong)(v3 ? (row0 + 3) : row0) * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint block = 0;
    for (; block + 7 < blocks; block += 8) {
        const ulong off = (ulong)(block + blk_idx) * 34;
        const float xs = q8_0_scale_h(input_row + off);
        device const short *xsp = (device const short *)(input_row + off + 2);
        const short x0 = xsp[i0], x1 = xsp[i0 + 1], x2 = xsp[i1], x3 = xsp[i1 + 1];

        const float s0 = q8_0_scale_h(w0 + off) * xs;
        const int   d0 = q8_0_sub_dot_xreg(w0 + off, x0, x1, x2, x3, sub);
        const float s1 = v1 ? (q8_0_scale_h(w1 + off) * xs) : 0.0f;
        const int   d1 = v1 ? q8_0_sub_dot_xreg(w1 + off, x0, x1, x2, x3, sub) : 0;
        const float s2 = v2 ? (q8_0_scale_h(w2 + off) * xs) : 0.0f;
        const int   d2 = v2 ? q8_0_sub_dot_xreg(w2 + off, x0, x1, x2, x3, sub) : 0;
        const float s3 = v3 ? (q8_0_scale_h(w3 + off) * xs) : 0.0f;
        const int   d3 = v3 ? q8_0_sub_dot_xreg(w3 + off, x0, x1, x2, x3, sub) : 0;

        {
            const float sa = simd_shuffle_down(s0, 8), sb = simd_shuffle_down(s0, 16), sc = simd_shuffle_down(s0, 24);
            const int   da = simd_shuffle_down(d0, 8), db = simd_shuffle_down(d0, 16), dc = simd_shuffle_down(d0, 24);
            if (lane < 8) {
                a0 = fma((float)d0, s0, a0);
                a0 = fma((float)da, sa, a0);
                a0 = fma((float)db, sb, a0);
                a0 = fma((float)dc, sc, a0);
            }
        }
        {
            const float sa = simd_shuffle_down(s1, 8), sb = simd_shuffle_down(s1, 16), sc = simd_shuffle_down(s1, 24);
            const int   da = simd_shuffle_down(d1, 8), db = simd_shuffle_down(d1, 16), dc = simd_shuffle_down(d1, 24);
            if (lane < 8 && v1) {
                a1 = fma((float)d1, s1, a1);
                a1 = fma((float)da, sa, a1);
                a1 = fma((float)db, sb, a1);
                a1 = fma((float)dc, sc, a1);
            }
        }
        {
            const float sa = simd_shuffle_down(s2, 8), sb = simd_shuffle_down(s2, 16), sc = simd_shuffle_down(s2, 24);
            const int   da = simd_shuffle_down(d2, 8), db = simd_shuffle_down(d2, 16), dc = simd_shuffle_down(d2, 24);
            if (lane < 8 && v2) {
                a2 = fma((float)d2, s2, a2);
                a2 = fma((float)da, sa, a2);
                a2 = fma((float)db, sb, a2);
                a2 = fma((float)dc, sc, a2);
            }
        }
        {
            const float sa = simd_shuffle_down(s3, 8), sb = simd_shuffle_down(s3, 16), sc = simd_shuffle_down(s3, 24);
            const int   da = simd_shuffle_down(d3, 8), db = simd_shuffle_down(d3, 16), dc = simd_shuffle_down(d3, 24);
            if (lane < 8 && v3) {
                a3 = fma((float)d3, s3, a3);
                a3 = fma((float)da, sa, a3);
                a3 = fma((float)db, sb, a3);
                a3 = fma((float)dc, sc, a3);
            }
        }
    }
    for (; block + 1 < blocks; block += 2) {
        if (lane < 8) {
            const ulong off = (ulong)(block + blk_idx) * 34;
            const float xs = q8_0_scale_h(input_row + off);
            device const short *xsp = (device const short *)(input_row + off + 2);
            const short x0 = xsp[i0], x1 = xsp[i0 + 1], x2 = xsp[i1], x3 = xsp[i1 + 1];
            a0 = fma((float)q8_0_sub_dot_xreg(w0 + off, x0, x1, x2, x3, sub),
                     q8_0_scale_h(w0 + off) * xs, a0);
            if (v1) a1 = fma((float)q8_0_sub_dot_xreg(w1 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w1 + off) * xs, a1);
            if (v2) a2 = fma((float)q8_0_sub_dot_xreg(w2 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w2 + off) * xs, a2);
            if (v3) a3 = fma((float)q8_0_sub_dot_xreg(w3 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w3 + off) * xs, a3);
        }
    }
    const float o0 = simd_shuffle_xor(a0, 4);
    const float o1 = simd_shuffle_xor(a1, 4);
    const float o2 = simd_shuffle_xor(a2, 4);
    const float o3 = simd_shuffle_xor(a3, 4);
    if (lane < 4) {
        a0 += o0; a1 += o1; a2 += o2; a3 += o3;
        if (block < blocks) {
            const ulong off = (ulong)block * 34;
            const float xs = q8_0_scale_h(input_row + off);
            device const short *xsp = (device const short *)(input_row + off + 2);
            const short x0 = xsp[i0], x1 = xsp[i0 + 1], x2 = xsp[i1], x3 = xsp[i1 + 1];
            a0 = fma((float)q8_0_sub_dot_xreg(w0 + off, x0, x1, x2, x3, sub),
                     q8_0_scale_h(w0 + off) * xs, a0);
            if (v1) a1 = fma((float)q8_0_sub_dot_xreg(w1 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w1 + off) * xs, a1);
            if (v2) a2 = fma((float)q8_0_sub_dot_xreg(w2 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w2 + off) * xs, a2);
            if (v3) a3 = fma((float)q8_0_sub_dot_xreg(w3 + off, x0, x1, x2, x3, sub),
                             q8_0_scale_h(w3 + off) * xs, a3);
        }
    }
    const float p1_0 = simd_shuffle_xor(a0, 1);
    const float p1_1 = simd_shuffle_xor(a1, 1);
    const float p1_2 = simd_shuffle_xor(a2, 1);
    const float p1_3 = simd_shuffle_xor(a3, 1);
    if (lane == 0 || lane == 2) { a0 += p1_0; a1 += p1_1; a2 += p1_2; a3 += p1_3; }
    const float p2_0 = simd_shuffle_xor(a0, 2);
    const float p2_1 = simd_shuffle_xor(a1, 2);
    const float p2_2 = simd_shuffle_xor(a2, 2);
    const float p2_3 = simd_shuffle_xor(a3, 2);
    if (lane == 0) {
        const ulong base = (ulong)batch * p.rows + row0;
        output[base] = a0 + p2_0;
        if (v1) output[base + 1] = a1 + p2_1;
        if (v2) output[base + 2] = a2 + p2_2;
        if (v3) output[base + 3] = a3 + p2_3;
    }
}

// ===========================================================================
// R003.F.1 Candidate 7 (UNQUALIFIED research contrast): `simd_fast_r4`
// Free-order simd_sum, 32 threads per 4 rows, 2-byte aligned half/short loads.
// Measures hardware bandwidth ceiling and reduction-order logit divergence.
// Dispatch: grid_x = ((M + 3) / 4) * 32, tg_x = multiple of 32.
// ===========================================================================
static inline int q8_0_block_dot_xreg(device const uchar *w_blk,
                                      thread const short (&x)[16]) {
    device const short *ws = (device const short *)(w_blk + 2);
    int dot = 0;
#pragma unroll
    for (uint i = 0; i < 16; ++i) {
        dot += q8_0_dot2_short(ws[i], x[i]);
    }
    return dot;
}

kernel void q8_0_projection_simd_fast_r4(device const uchar *weights [[buffer(0)]],
                                         device const uchar *input [[buffer(1)]],
                                         device float *output [[buffer(2)]],
                                         constant Q8ProjectionParams &p [[buffer(3)]],
                                         uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 5) * 4;
    const uint batch = gid.y;
    if (row0 >= p.rows || batch >= p.batch) return;
    const bool v1 = (row0 + 1 < p.rows);
    const bool v2 = (row0 + 2 < p.rows);
    const bool v3 = (row0 + 3 < p.rows);
    const uint lane = gid.x & 31;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *w0 = weights + (ulong)row0 * row_bytes;
    device const uchar *w1 = weights + (ulong)(v1 ? (row0 + 1) : row0) * row_bytes;
    device const uchar *w2 = weights + (ulong)(v2 ? (row0 + 2) : row0) * row_bytes;
    device const uchar *w3 = weights + (ulong)(v3 ? (row0 + 3) : row0) * row_bytes;
    device const uchar *input_row = input + (ulong)batch * row_bytes;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint block = lane; block < blocks; block += 32) {
        const ulong off = (ulong)block * 34;
        const float xs = q8_0_scale_h(input_row + off);
        device const short *xsp = (device const short *)(input_row + off + 2);
        short x[16];
#pragma unroll
        for (uint i = 0; i < 16; ++i) x[i] = xsp[i];

        s0 = fma((float)q8_0_block_dot_xreg(w0 + off, x), q8_0_scale_h(w0 + off) * xs, s0);
        if (v1) s1 = fma((float)q8_0_block_dot_xreg(w1 + off, x), q8_0_scale_h(w1 + off) * xs, s1);
        if (v2) s2 = fma((float)q8_0_block_dot_xreg(w2 + off, x), q8_0_scale_h(w2 + off) * xs, s2);
        if (v3) s3 = fma((float)q8_0_block_dot_xreg(w3 + off, x), q8_0_scale_h(w3 + off) * xs, s3);
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    s3 = simd_sum(s3);
    if (lane == 0) {
        const ulong base = (ulong)batch * p.rows + row0;
        output[base] = s0;
        if (v1) output[base + 1] = s1;
        if (v2) output[base + 2] = s2;
        if (v3) output[base + 3] = s3;
    }
}


// ===========================================================================
// R003.F.2 — Bounded Tiled Metal Q8_0 Prefill GEMM Candidates
//
// Preserves all R003.E and R003.F.1 kernels verbatim above.
// Adds 7 exact-`fused2` tiled kernels + 1 hardware simdgroup_float8x8
// research contrast (`sgmm_f32_exp`, strictly unqualified).
//
// Invariants for ALL exact-`fused2` tiled kernels:
//   1. 2-byte aligned device loads ONLY (`half`, `short`). No 4B casts.
//   2. Overflow-free int32 dot: `short4` products in [-16256, 16384] widened
//      to `int` before addition.
//   3. Zero early returns before `threadgroup_barrier` or `simd_shuffle_xor`.
//   4. Fast math OFF (`compile_flags = 0`).
//   5. Exact even/odd ascending `block += 2` FMA order, `xor 4` combine,
//      optional odd tail `(blocks & 1)` on `parity == 0`, then `xor 1` / `xor 2`.
// ===========================================================================

static inline void q8_0_unpack_sub_w(device const uchar *w_blk, uint sub,
                                     thread short4 &wa, thread short4 &wb) {
    device const short *ws = (device const short *)(w_blk + 2);
    const uint i0 = sub * 2;
    const uint i1 = 8 + sub * 2;
    const char2 w0 = as_type<char2>(ws[i0]);
    const char2 w1 = as_type<char2>(ws[i0 + 1]);
    const char2 w2 = as_type<char2>(ws[i1]);
    const char2 w3 = as_type<char2>(ws[i1 + 1]);
    wa = short4((short)w0.x, (short)w0.y, (short)w1.x, (short)w1.y);
    wb = short4((short)w2.x, (short)w2.y, (short)w3.x, (short)w3.y);
}

static inline void q8_0_unpack_sub_x_c4(device const uchar *x_blk, uint sub,
                                        thread char4 &xa, thread char4 &xb) {
    device const short *xs = (device const short *)(x_blk + 2);
    const uint i0 = sub * 2;
    const uint i1 = 8 + sub * 2;
    const char2 x0 = as_type<char2>(xs[i0]);
    const char2 x1 = as_type<char2>(xs[i0 + 1]);
    const char2 x2 = as_type<char2>(xs[i1]);
    const char2 x3 = as_type<char2>(xs[i1 + 1]);
    xa = char4(x0.x, x0.y, x1.x, x1.y);
    xb = char4(x2.x, x2.y, x3.x, x3.y);
}

static inline int q8_0_dot8_s4_c4(short4 wa, short4 wb, char4 xa, char4 xb) {
    const short4 pa = wa * short4(xa);
    const short4 pb = wb * short4(xb);
    return (int)pa.x + (int)pa.y + (int)pa.z + (int)pa.w
         + (int)pb.x + (int)pb.y + (int)pb.z + (int)pb.w;
}

static inline int q8_0_dot8_wreg_xdev(short4 wa, short4 wb,
                                      device const uchar *x_blk, uint sub) {
    char4 xa, xb;
    q8_0_unpack_sub_x_c4(x_blk, sub, xa, xb);
    return q8_0_dot8_s4_c4(wa, wb, xa, xb);
}

static inline void q8_0_load_full_blk_tg(device const uchar *blk,
                                         threadgroup float &s_dst,
                                         threadgroup char4 *q_dst) {
    s_dst = q8_0_scale_h(blk);
    device const short *sp = (device const short *)(blk + 2);
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const char2 c0 = as_type<char2>(sp[i * 2]);
        const char2 c1 = as_type<char2>(sp[i * 2 + 1]);
        q_dst[i] = char4(c0.x, c0.y, c1.x, c1.y);
    }
}

static inline void q8_0_load_half_blk_tg(device const uchar *blk,
                                         uint half_sel,
                                         threadgroup float &s_dst,
                                         threadgroup char4 *q_dst) {
    if (half_sel == 0) {
        s_dst = q8_0_scale_h(blk);
    }
    device const short *sp = (device const short *)(blk + 2);
    const uint base = half_sel * 4;
#pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint si = (base + i) * 2;
        const char2 c0 = as_type<char2>(sp[si]);
        const char2 c1 = as_type<char2>(sp[si + 1]);
        q_dst[base + i] = char4(c0.x, c0.y, c1.x, c1.y);
    }
}

// ---------------------------------------------------------------------------
// R003.F.2 Candidate 1: `f2_t8_r1_b8`
// Exact fused2, 8 threads/row, 8-token register tile (8x weight reuse).
// Dispatch: gx = ((M + tx/8 - 1) / (tx/8)) * tx, gy = (B + 7) / 8, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_r1_b8(device const uchar *weights [[buffer(0)]],
                                            device const uchar *input [[buffer(1)]],
                                            device float *output [[buffer(2)]],
                                            constant Q8ProjectionParams &p [[buffer(3)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint b0 = gid.y * 8;
    const uint count = (b0 < p.batch) ? min(8u, p.batch - b0) : 0u;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const bool valid_row = (row < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)(valid_row ? row : 0) * row_bytes;
    device const uchar *input_base = input + (ulong)b0 * row_bytes;

    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_row) {
        if (count == 8) {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws = q8_0_scale_h(weight_row + off);
                short4 wa, wb;
                q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
#pragma unroll
                for (uint b = 0; b < 8; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float s = ws * q8_0_scale_h(xb);
                    const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
                    a[b] = fma((float)d, s, a[b]);
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws = q8_0_scale_h(weight_row + off);
                short4 wa, wb;
                q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float s = ws * q8_0_scale_h(xb);
                    const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
                    a[b] = fma((float)d, s, a[b]);
                }
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 8; ++b) {
        const float odd_val = simd_shuffle_xor(a[b], 4);
        if (parity == 0) a[b] += odd_val;
    }
    if (parity == 0 && valid_row && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws = q8_0_scale_h(weight_row + off);
        short4 wa, wb;
        q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float s = ws * q8_0_scale_h(xb);
            const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
            a[b] = fma((float)d, s, a[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 8; ++b) {
        const float peer1 = simd_shuffle_xor(a[b], 1);
        if (sub == 0 || sub == 2) a[b] += peer1;
        const float peer2 = simd_shuffle_xor(a[b], 2);
        if (sub8 == 0 && valid_row && b < count) {
            output[(ulong)(b0 + b) * p.rows + row] = a[b] + peer2;
        }
    }
}

// ---------------------------------------------------------------------------
// R003.F.2 Candidate 2: `f2_t8_r1_b16`
// Exact fused2, 8 threads/row, 16-token register tile (16x weight reuse).
// Dispatch: gx = ((M + tx/8 - 1) / (tx/8)) * tx, gy = (B + 15) / 16, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_r1_b16(device const uchar *weights [[buffer(0)]],
                                             device const uchar *input [[buffer(1)]],
                                             device float *output [[buffer(2)]],
                                             constant Q8ProjectionParams &p [[buffer(3)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint b0 = gid.y * 16;
    const uint count = (b0 < p.batch) ? min(16u, p.batch - b0) : 0u;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const bool valid_row = (row < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)(valid_row ? row : 0) * row_bytes;
    device const uchar *input_base = input + (ulong)b0 * row_bytes;

    float a[16];
#pragma unroll
    for (uint b = 0; b < 16; ++b) a[b] = 0.0f;

    if (valid_row) {
        if (count == 16) {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws = q8_0_scale_h(weight_row + off);
                short4 wa, wb;
                q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
#pragma unroll
                for (uint b = 0; b < 16; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float s = ws * q8_0_scale_h(xb);
                    const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
                    a[b] = fma((float)d, s, a[b]);
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws = q8_0_scale_h(weight_row + off);
                short4 wa, wb;
                q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float s = ws * q8_0_scale_h(xb);
                    const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
                    a[b] = fma((float)d, s, a[b]);
                }
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 16; ++b) {
        const float odd_val = simd_shuffle_xor(a[b], 4);
        if (parity == 0) a[b] += odd_val;
    }
    if (parity == 0 && valid_row && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws = q8_0_scale_h(weight_row + off);
        short4 wa, wb;
        q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float s = ws * q8_0_scale_h(xb);
            const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
            a[b] = fma((float)d, s, a[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 16; ++b) {
        const float peer1 = simd_shuffle_xor(a[b], 1);
        if (sub == 0 || sub == 2) a[b] += peer1;
        const float peer2 = simd_shuffle_xor(a[b], 2);
        if (sub8 == 0 && valid_row && b < count) {
            output[(ulong)(b0 + b) * p.rows + row] = a[b] + peer2;
        }
    }
}

// ---------------------------------------------------------------------------
// R003.F.2 Candidate 3: `f2_t8_r2_b8`
// Exact fused2, 8 threads per 2 rows x 8 tokens (8x W reuse, 2x X reuse).
// Dispatch: gx = ((M + tx/4 - 1) / (tx/4)) * tx, gy = (B + 7) / 8, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_r2_b8(device const uchar *weights [[buffer(0)]],
                                            device const uchar *input [[buffer(1)]],
                                            device float *output [[buffer(2)]],
                                            constant Q8ProjectionParams &p [[buffer(3)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 2;
    const uint b0 = gid.y * 8;
    const uint count = (b0 < p.batch) ? min(8u, p.batch - b0) : 0u;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const bool v0 = (row0 < p.rows);
    const bool v1 = (row0 + 1 < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *w0 = weights + (ulong)(v0 ? row0 : 0) * row_bytes;
    device const uchar *w1 = weights + (ulong)(v1 ? (row0 + 1) : 0) * row_bytes;
    device const uchar *input_base = input + (ulong)b0 * row_bytes;

    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (v0) {
        if (count == 8) {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0;
                q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f;
                short4 wa1 = short4(0), wb1 = short4(0);
                if (v1) {
                    ws1 = q8_0_scale_h(w1 + off);
                    q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1);
                }
#pragma unroll
                for (uint b = 0; b < 8; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0;
                q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f;
                short4 wa1 = short4(0), wb1 = short4(0);
                if (v1) {
                    ws1 = q8_0_scale_h(w1 + off);
                    q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1);
                }
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                }
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 8; ++b) {
        const float o0 = simd_shuffle_xor(a0[b], 4);
        const float o1 = simd_shuffle_xor(a1[b], 4);
        if (parity == 0) { a0[b] += o0; a1[b] += o1; }
    }
    if (parity == 0 && v0 && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws0 = q8_0_scale_h(w0 + off);
        short4 wa0, wb0;
        q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
        float ws1 = 0.0f;
        short4 wa1 = short4(0), wb1 = short4(0);
        if (v1) {
            ws1 = q8_0_scale_h(w1 + off);
            q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1);
        }
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float xs = q8_0_scale_h(xb);
            char4 xa, xb4;
            q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
            a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
            if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 8; ++b) {
        const float p1_0 = simd_shuffle_xor(a0[b], 1);
        const float p1_1 = simd_shuffle_xor(a1[b], 1);
        if (sub == 0 || sub == 2) { a0[b] += p1_0; a1[b] += p1_1; }
        const float p2_0 = simd_shuffle_xor(a0[b], 2);
        const float p2_1 = simd_shuffle_xor(a1[b], 2);
        if (sub8 == 0 && b < count) {
            const ulong base = (ulong)(b0 + b) * p.rows + row0;
            if (v0) output[base]     = a0[b] + p2_0;
            if (v1) output[base + 1] = a1[b] + p2_1;
        }
    }
}

// ---------------------------------------------------------------------------
// R003.F.2 Candidate 4: `f2_t8_r4_b4`
// Exact fused2, 8 threads per 4 rows x 4 tokens (4x W reuse, 4x X reuse).
// Tailored for small/medium batches (B = 2, 3, 4) and partial tails.
// Dispatch: gx = ((M + tx/2 - 1) / (tx/2)) * tx, gy = (B + 3) / 4, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_r4_b4(device const uchar *weights [[buffer(0)]],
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
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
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
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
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
            char4 xa, xb4;
            q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
            a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
            if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
            if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
            if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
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
// R003.F.2 Candidate 5: `f2_t8_tg_r1_b16`
// Exact fused2, 8 threads/row, BK=8 blocks, BT=16 activations staged in
// threadgroup memory (4,608 B), 16x weight reuse.
// Dispatch: gx = ((M + tx/8 - 1) / (tx/8)) * tx, gy = (B + 15) / 16, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_tg_r1_b16(device const uchar *weights [[buffer(0)]],
                                                device const uchar *input [[buffer(1)]],
                                                device float *output [[buffer(2)]],
                                                constant Q8ProjectionParams &p [[buffer(3)]],
                                                uint2 gid [[thread_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint2 tpg [[threads_per_threadgroup]]) {
    threadgroup float tg_xs[16][8];
    threadgroup char4 tg_xq[16][8][8];

    const uint row = gid.x >> 3;
    const uint b0 = gid.y * 16;
    const uint count = (b0 < p.batch) ? min(16u, p.batch - b0) : 0u;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const bool valid_row = (row < p.rows);
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;
    device const uchar *weight_row = weights + (ulong)(valid_row ? row : 0) * row_bytes;
    device const uchar *input_base = input + (ulong)b0 * row_bytes;

    float a[16];
#pragma unroll
    for (uint b = 0; b < 16; ++b) a[b] = 0.0f;

    uint blk0 = 0;
    const uint total_x = count * 8;
    for (; blk0 + 7 < blocks; blk0 += 8) {
        for (uint idx = tid; idx < total_x; idx += tpg.x) {
            const uint b = idx >> 3;
            const uint kb = idx & 7;
            device const uchar *xblk = input_base + (ulong)b * row_bytes + (ulong)(blk0 + kb) * 34;
            q8_0_load_full_blk_tg(xblk, tg_xs[b][kb], tg_xq[b][kb]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_row) {
            if (count == 16) {
#pragma unroll
                for (uint kb = 0; kb < 8; kb += 2) {
                    const uint kidx = kb + parity;
                    const ulong off = (ulong)(blk0 + kidx) * 34;
                    const float ws = q8_0_scale_h(weight_row + off);
                    short4 wa, wb;
                    q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
#pragma unroll
                    for (uint b = 0; b < 16; ++b) {
                        const float s = ws * tg_xs[b][kidx];
                        const int d = q8_0_dot8_s4_c4(wa, wb, tg_xq[b][kidx][sub], tg_xq[b][kidx][4 + sub]);
                        a[b] = fma((float)d, s, a[b]);
                    }
                }
            } else {
#pragma unroll
                for (uint kb = 0; kb < 8; kb += 2) {
                    const uint kidx = kb + parity;
                    const ulong off = (ulong)(blk0 + kidx) * 34;
                    const float ws = q8_0_scale_h(weight_row + off);
                    short4 wa, wb;
                    q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
                    for (uint b = 0; b < count; ++b) {
                        const float s = ws * tg_xs[b][kidx];
                        const int d = q8_0_dot8_s4_c4(wa, wb, tg_xq[b][kidx][sub], tg_xq[b][kidx][4 + sub]);
                        a[b] = fma((float)d, s, a[b]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_row) {
        for (; blk0 + 1 < blocks; blk0 += 2) {
            const ulong off = (ulong)(blk0 + parity) * 34;
            const float ws = q8_0_scale_h(weight_row + off);
            short4 wa, wb;
            q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
            for (uint b = 0; b < count; ++b) {
                device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                const float s = ws * q8_0_scale_h(xb);
                const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
                a[b] = fma((float)d, s, a[b]);
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 16; ++b) {
        const float odd_val = simd_shuffle_xor(a[b], 4);
        if (parity == 0) a[b] += odd_val;
    }
    if (parity == 0 && valid_row && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws = q8_0_scale_h(weight_row + off);
        short4 wa, wb;
        q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float s = ws * q8_0_scale_h(xb);
            const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
            a[b] = fma((float)d, s, a[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 16; ++b) {
        const float peer1 = simd_shuffle_xor(a[b], 1);
        if (sub == 0 || sub == 2) a[b] += peer1;
        const float peer2 = simd_shuffle_xor(a[b], 2);
        if (sub8 == 0 && valid_row && b < count) {
            output[(ulong)(b0 + b) * p.rows + row] = a[b] + peer2;
        }
    }
}

// ---------------------------------------------------------------------------
// R003.F.2 Candidate 6: `f2_t8_tg_2d`
// Exact fused2, 2D cooperative coalesced W + X threadgroup staging.
// Tile: MR=16 rows, BT=16 tokens, BK=8 blocks (9,216 B TG mem), fixed tx=256.
// Each row uses 16 threads split into two 8-thread `t8` groups (b_half 0/1),
// each computing 8 tokens. Zero early returns before barriers/shuffles.
// Dispatch: gx = ((M + 15) / 16) * 256, gy = (B + 15) / 16, tx = 256, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_tg_2d(device const uchar *weights [[buffer(0)]],
                                            device const uchar *input [[buffer(1)]],
                                            device float *output [[buffer(2)]],
                                            constant Q8ProjectionParams &p [[buffer(3)]],
                                            uint2 tgid [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_ws[16][8];
    threadgroup char4 tg_wq[16][8][8];
    threadgroup float tg_xs[16][8];
    threadgroup char4 tg_xq[16][8][8];

    const uint row_base = tgid.x * 16;
    const uint b0 = tgid.y * 16;
    const uint count = (b0 < p.batch) ? min(16u, p.batch - b0) : 0u;
    const uint row_local = tid >> 4;
    const uint b_half = (tid >> 3) & 1;
    const uint sub8 = tid & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const uint row = row_base + row_local;
    const bool valid_row = (row < p.rows);
    const uint b_start = b_half * 8;
    const uint b_cnt = (count > b_start) ? min(8u, count - b_start) : 0u;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;

    const uint blk_idx = tid >> 1;      // 0..127
    const uint r_l = blk_idx >> 3;      // 0..15
    const uint kb_load = blk_idx & 7;   // 0..7
    const uint half_sel = tid & 1;      // 0..1
    const bool w_load_valid = (row_base + r_l < p.rows);
    const bool x_load_valid = (r_l < count);

    device const uchar *w_load_row = weights + (ulong)(w_load_valid ? (row_base + r_l) : 0) * row_bytes;
    device const uchar *x_load_row = input + (ulong)(x_load_valid ? (b0 + r_l) : 0) * row_bytes;
    device const uchar *weight_row = weights + (ulong)(valid_row ? row : 0) * row_bytes;
    device const uchar *input_half = input + (ulong)(b0 + b_start) * row_bytes;

    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint blk0 = 0;
    for (; blk0 + 7 < blocks; blk0 += 8) {
        const ulong load_off = (ulong)(blk0 + kb_load) * 34;
        if (w_load_valid) {
            q8_0_load_half_blk_tg(w_load_row + load_off, half_sel, tg_ws[r_l][kb_load], tg_wq[r_l][kb_load]);
        }
        if (x_load_valid) {
            q8_0_load_half_blk_tg(x_load_row + load_off, half_sel, tg_xs[r_l][kb_load], tg_xq[r_l][kb_load]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_row) {
            if (b_cnt == 8) {
#pragma unroll
                for (uint kb = 0; kb < 8; kb += 2) {
                    const uint kidx = kb + parity;
                    const float ws = tg_ws[row_local][kidx];
                    const short4 wa = short4(tg_wq[row_local][kidx][sub]);
                    const short4 wb = short4(tg_wq[row_local][kidx][4 + sub]);
#pragma unroll
                    for (uint b = 0; b < 8; ++b) {
                        const uint xb = b_start + b;
                        const float s = ws * tg_xs[xb][kidx];
                        const int d = q8_0_dot8_s4_c4(wa, wb, tg_xq[xb][kidx][sub], tg_xq[xb][kidx][4 + sub]);
                        a[b] = fma((float)d, s, a[b]);
                    }
                }
            } else if (b_cnt > 0) {
#pragma unroll
                for (uint kb = 0; kb < 8; kb += 2) {
                    const uint kidx = kb + parity;
                    const float ws = tg_ws[row_local][kidx];
                    const short4 wa = short4(tg_wq[row_local][kidx][sub]);
                    const short4 wb = short4(tg_wq[row_local][kidx][4 + sub]);
                    for (uint b = 0; b < b_cnt; ++b) {
                        const uint xb = b_start + b;
                        const float s = ws * tg_xs[xb][kidx];
                        const int d = q8_0_dot8_s4_c4(wa, wb, tg_xq[xb][kidx][sub], tg_xq[xb][kidx][4 + sub]);
                        a[b] = fma((float)d, s, a[b]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_row && b_cnt > 0) {
        for (; blk0 + 1 < blocks; blk0 += 2) {
            const ulong off = (ulong)(blk0 + parity) * 34;
            const float ws = q8_0_scale_h(weight_row + off);
            short4 wa, wb;
            q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
            for (uint b = 0; b < b_cnt; ++b) {
                device const uchar *xb = input_half + (ulong)b * row_bytes + off;
                const float s = ws * q8_0_scale_h(xb);
                const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
                a[b] = fma((float)d, s, a[b]);
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 8; ++b) {
        const float odd_val = simd_shuffle_xor(a[b], 4);
        if (parity == 0) a[b] += odd_val;
    }
    if (parity == 0 && valid_row && b_cnt > 0 && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws = q8_0_scale_h(weight_row + off);
        short4 wa, wb;
        q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
        for (uint b = 0; b < b_cnt; ++b) {
            device const uchar *xb = input_half + (ulong)b * row_bytes + off;
            const float s = ws * q8_0_scale_h(xb);
            const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
            a[b] = fma((float)d, s, a[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 8; ++b) {
        const float peer1 = simd_shuffle_xor(a[b], 1);
        if (sub == 0 || sub == 2) a[b] += peer1;
        const float peer2 = simd_shuffle_xor(a[b], 2);
        if (sub8 == 0 && valid_row && b < b_cnt) {
            output[(ulong)(b0 + b_start + b) * p.rows + row] = a[b] + peer2;
        }
    }
}

// ---------------------------------------------------------------------------
// R003.F.2 Candidate 7: `f2_t8_tg_2d_b32`
// Exact fused2, 2D cooperative coalesced W + X threadgroup staging.
// Tile: MR=16 rows, BT=32 tokens, BK=8 blocks (13,824 B TG mem), fixed tx=256.
// Each row uses two 8-thread `t8` groups, each computing 16 tokens (32x W reuse).
// Dispatch: gx = ((M + 15) / 16) * 256, gy = (B + 31) / 32, tx = 256, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_tg_2d_b32(device const uchar *weights [[buffer(0)]],
                                                device const uchar *input [[buffer(1)]],
                                                device float *output [[buffer(2)]],
                                                constant Q8ProjectionParams &p [[buffer(3)]],
                                                uint2 tgid [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_ws[16][8];
    threadgroup char4 tg_wq[16][8][8];
    threadgroup float tg_xs[32][8];
    threadgroup char4 tg_xq[32][8][8];

    const uint row_base = tgid.x * 16;
    const uint b0 = tgid.y * 32;
    const uint count = (b0 < p.batch) ? min(32u, p.batch - b0) : 0u;
    const uint row_local = tid >> 4;
    const uint b_half = (tid >> 3) & 1;
    const uint sub8 = tid & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const uint row = row_base + row_local;
    const bool valid_row = (row < p.rows);
    const uint b_start = b_half * 16;
    const uint b_cnt = (count > b_start) ? min(16u, count - b_start) : 0u;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;

    const uint blk_idx = tid >> 1;      // 0..127
    const uint r_l = blk_idx >> 3;      // 0..15
    const uint r_l2 = r_l + 16;         // 16..31
    const uint kb_load = blk_idx & 7;   // 0..7
    const uint half_sel = tid & 1;      // 0..1
    const bool w_load_valid = (row_base + r_l < p.rows);
    const bool x0_load_valid = (r_l < count);
    const bool x1_load_valid = (r_l2 < count);

    device const uchar *w_load_row  = weights + (ulong)(w_load_valid ? (row_base + r_l) : 0) * row_bytes;
    device const uchar *x0_load_row = input + (ulong)(x0_load_valid ? (b0 + r_l) : 0) * row_bytes;
    device const uchar *x1_load_row = input + (ulong)(x1_load_valid ? (b0 + r_l2) : 0) * row_bytes;
    device const uchar *weight_row = weights + (ulong)(valid_row ? row : 0) * row_bytes;
    device const uchar *input_half = input + (ulong)(b0 + b_start) * row_bytes;

    float a[16];
#pragma unroll
    for (uint b = 0; b < 16; ++b) a[b] = 0.0f;

    uint blk0 = 0;
    for (; blk0 + 7 < blocks; blk0 += 8) {
        const ulong load_off = (ulong)(blk0 + kb_load) * 34;
        if (w_load_valid) {
            q8_0_load_half_blk_tg(w_load_row + load_off, half_sel, tg_ws[r_l][kb_load], tg_wq[r_l][kb_load]);
        }
        if (x0_load_valid) {
            q8_0_load_half_blk_tg(x0_load_row + load_off, half_sel, tg_xs[r_l][kb_load], tg_xq[r_l][kb_load]);
        }
        if (x1_load_valid) {
            q8_0_load_half_blk_tg(x1_load_row + load_off, half_sel, tg_xs[r_l2][kb_load], tg_xq[r_l2][kb_load]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_row) {
            if (b_cnt == 16) {
#pragma unroll
                for (uint kb = 0; kb < 8; kb += 2) {
                    const uint kidx = kb + parity;
                    const float ws = tg_ws[row_local][kidx];
                    const short4 wa = short4(tg_wq[row_local][kidx][sub]);
                    const short4 wb = short4(tg_wq[row_local][kidx][4 + sub]);
#pragma unroll
                    for (uint b = 0; b < 16; ++b) {
                        const uint xb = b_start + b;
                        const float s = ws * tg_xs[xb][kidx];
                        const int d = q8_0_dot8_s4_c4(wa, wb, tg_xq[xb][kidx][sub], tg_xq[xb][kidx][4 + sub]);
                        a[b] = fma((float)d, s, a[b]);
                    }
                }
            } else if (b_cnt > 0) {
#pragma unroll
                for (uint kb = 0; kb < 8; kb += 2) {
                    const uint kidx = kb + parity;
                    const float ws = tg_ws[row_local][kidx];
                    const short4 wa = short4(tg_wq[row_local][kidx][sub]);
                    const short4 wb = short4(tg_wq[row_local][kidx][4 + sub]);
                    for (uint b = 0; b < b_cnt; ++b) {
                        const uint xb = b_start + b;
                        const float s = ws * tg_xs[xb][kidx];
                        const int d = q8_0_dot8_s4_c4(wa, wb, tg_xq[xb][kidx][sub], tg_xq[xb][kidx][4 + sub]);
                        a[b] = fma((float)d, s, a[b]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_row && b_cnt > 0) {
        for (; blk0 + 1 < blocks; blk0 += 2) {
            const ulong off = (ulong)(blk0 + parity) * 34;
            const float ws = q8_0_scale_h(weight_row + off);
            short4 wa, wb;
            q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
            for (uint b = 0; b < b_cnt; ++b) {
                device const uchar *xb = input_half + (ulong)b * row_bytes + off;
                const float s = ws * q8_0_scale_h(xb);
                const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
                a[b] = fma((float)d, s, a[b]);
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 16; ++b) {
        const float odd_val = simd_shuffle_xor(a[b], 4);
        if (parity == 0) a[b] += odd_val;
    }
    if (parity == 0 && valid_row && b_cnt > 0 && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws = q8_0_scale_h(weight_row + off);
        short4 wa, wb;
        q8_0_unpack_sub_w(weight_row + off, sub, wa, wb);
        for (uint b = 0; b < b_cnt; ++b) {
            device const uchar *xb = input_half + (ulong)b * row_bytes + off;
            const float s = ws * q8_0_scale_h(xb);
            const int d = q8_0_dot8_wreg_xdev(wa, wb, xb, sub);
            a[b] = fma((float)d, s, a[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 16; ++b) {
        const float peer1 = simd_shuffle_xor(a[b], 1);
        if (sub == 0 || sub == 2) a[b] += peer1;
        const float peer2 = simd_shuffle_xor(a[b], 2);
        if (sub8 == 0 && valid_row && b < b_cnt) {
            output[(ulong)(b0 + b_start + b) * p.rows + row] = a[b] + peer2;
        }
    }
}

// ---------------------------------------------------------------------------
// R003.F.2 Candidate 8 (UNQUALIFIED research contrast): `sgmm_f32_exp`
// Hardware simdgroup_float8x8 matrix multiply-accumulate (MR=32, BT=16, BK=1 blk).
// Dequantizes Q8_0 blocks to float32 in threadgroup memory, then issues 4
// simdgroup_multiply_accumulate steps per block. Measures hardware MMA ceiling
// and numerical divergence versus exact `fused2`. Never default / never reuse.
// Dispatch: gx = ((M + 31) / 32) * 128, gy = (B + 15) / 16, tx = 128, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_sgmm_f32_exp(device const uchar *weights [[buffer(0)]],
                                         device const uchar *input [[buffer(1)]],
                                         device float *output [[buffer(2)]],
                                         constant Q8ProjectionParams &p [[buffer(3)]],
                                         uint2 tgid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg_W[32][32];
    threadgroup float tg_X[32][16];
    threadgroup float tg_Y[32][16];

    const uint row_base = tgid.x * 32;
    const uint b0 = tgid.y * 16;
    const uint count = (b0 < p.batch) ? min(16u, p.batch - b0) : 0u;
    const uint sg = tid >> 5;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;

    const uint wr = tid >> 2;
    const uint wq4 = tid & 3;
    const bool w_valid = (row_base + wr < p.rows);
    device const uchar *w_row = weights + (ulong)(w_valid ? (row_base + wr) : 0) * row_bytes;

    const uint xb = tid >> 3;
    const uint xq8 = tid & 7;
    const bool x_valid = (xb < count);
    device const uchar *x_row = input + (ulong)(x_valid ? (b0 + xb) : 0) * row_bytes;

    simdgroup_float8x8 acc0 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc1 = simdgroup_float8x8(0.0f);

    for (uint block = 0; block < blocks; ++block) {
        const ulong off = (ulong)block * 34;
        if (w_valid) {
            device const uchar *w_blk = w_row + off;
            const float ws = q8_0_scale_h(w_blk);
            device const short *wsp = (device const short *)(w_blk + 2);
            const uint kbase = wq4 * 8;
#pragma unroll
            for (uint i = 0; i < 4; ++i) {
                const char2 c = as_type<char2>(wsp[wq4 * 4 + i]);
                tg_W[wr][kbase + i * 2]     = (float)c.x * ws;
                tg_W[wr][kbase + i * 2 + 1] = (float)c.y * ws;
            }
        } else {
            const uint kbase = wq4 * 8;
#pragma unroll
            for (uint i = 0; i < 8; ++i) tg_W[wr][kbase + i] = 0.0f;
        }
        if (x_valid) {
            device const uchar *x_blk = x_row + off;
            const float xs = q8_0_scale_h(x_blk);
            device const short *xsp = (device const short *)(x_blk + 2);
            const uint kbase = xq8 * 4;
            const char2 c0 = as_type<char2>(xsp[xq8 * 2]);
            const char2 c1 = as_type<char2>(xsp[xq8 * 2 + 1]);
            tg_X[kbase + 0][xb] = (float)c0.x * xs;
            tg_X[kbase + 1][xb] = (float)c0.y * xs;
            tg_X[kbase + 2][xb] = (float)c1.x * xs;
            tg_X[kbase + 3][xb] = (float)c1.y * xs;
        } else {
            const uint kbase = xq8 * 4;
            tg_X[kbase + 0][xb] = 0.0f;
            tg_X[kbase + 1][xb] = 0.0f;
            tg_X[kbase + 2][xb] = 0.0f;
            tg_X[kbase + 3][xb] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 mw, mx0, mx1;
#pragma unroll
        for (uint ks = 0; ks < 32; ks += 8) {
            simdgroup_load(mw,  &tg_W[sg * 8][ks], 32);
            simdgroup_load(mx0, &tg_X[ks][0],      16);
            simdgroup_load(mx1, &tg_X[ks][8],      16);
            simdgroup_multiply_accumulate(acc0, mw, mx0, acc0);
            simdgroup_multiply_accumulate(acc1, mw, mx1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &tg_Y[sg * 8][0], 16);
    simdgroup_store(acc1, &tg_Y[sg * 8][8], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32 * 16; idx += 128) {
        const uint r_l = idx >> 4;
        const uint b_l = idx & 15;
        if (row_base + r_l < p.rows && b_l < count) {
            output[(ulong)(b0 + b_l) * p.rows + (row_base + r_l)] = tg_Y[r_l][b_l];
        }
    }
}


// ---------------------------------------------------------------------------
// R003.F.2 Round-2 Candidate 9: `f2_t8_r4_b8`
// Exact fused2, 8 threads per 4 rows x 8 tokens (32 accs, 2.67 FMA/load).
// 8x weight reuse + 4x activation reuse in registers, ZERO threadgroup barriers.
// Dispatch: gx = ((M + tx/2 - 1) / (tx/2)) * tx, gy = (B + 7) / 8, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_r4_b8(device const uchar *weights [[buffer(0)]],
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
                short4 wa0, wb0;
                short4 wa1 = short4(0), wb1 = short4(0);
                short4 wa2 = short4(0), wb2 = short4(0);
                short4 wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
#pragma unroll
                for (uint b = 0; b < 8; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0;
                short4 wa1 = short4(0), wb1 = short4(0);
                short4 wa2 = short4(0), wb2 = short4(0);
                short4 wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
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
        short4 wa0, wb0;
        short4 wa1 = short4(0), wb1 = short4(0);
        short4 wa2 = short4(0), wb2 = short4(0);
        short4 wa3 = short4(0), wb3 = short4(0);
        q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
        float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
        if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
        if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
        if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float xs = q8_0_scale_h(xb);
            char4 xa, xb4;
            q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
            a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
            if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
            if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
            if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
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

// ---------------------------------------------------------------------------
// R003.F.2 Round-2 Candidate 10: `f2_t8_r8_b4`
// Exact fused2, 8 threads per 8 rows x 4 tokens (32 accs, 2.67 FMA/load).
// 4x weight reuse + 8x activation reuse in registers, ZERO threadgroup barriers.
// Dispatch: gx = ((M + tx - 1) / tx) * tx, gy = (B + 3) / 4, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_r8_b4(device const uchar *weights [[buffer(0)]],
                                            device const uchar *input [[buffer(1)]],
                                            device float *output [[buffer(2)]],
                                            constant Q8ProjectionParams &p [[buffer(3)]],
                                            uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 8;
    const uint b0 = gid.y * 4;
    const uint count = (b0 < p.batch) ? min(4u, p.batch - b0) : 0u;
    const uint sub8 = gid.x & 7;
    const uint parity = sub8 >> 2;
    const uint sub = sub8 & 3;
    const uint blocks = p.cols / 32;
    const ulong row_bytes = (ulong)blocks * 34;

    bool valid[8];
    device const uchar *wp[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
        valid[r] = (row0 + r < p.rows);
        wp[r] = weights + (ulong)(valid[r] ? (row0 + r) : 0) * row_bytes;
    }
    device const uchar *input_base = input + (ulong)b0 * row_bytes;

    float a[8][4];
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
#pragma unroll
        for (uint b = 0; b < 4; ++b) a[r][b] = 0.0f;
    }

    if (valid[0]) {
        if (count == 4) {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                float ws[8];
                short4 wa[8], wb[8];
#pragma unroll
                for (uint r = 0; r < 8; ++r) {
                    if (valid[r]) {
                        ws[r] = q8_0_scale_h(wp[r] + off);
                        q8_0_unpack_sub_w(wp[r] + off, sub, wa[r], wb[r]);
                    } else {
                        ws[r] = 0.0f;
                        wa[r] = short4(0);
                        wb[r] = short4(0);
                    }
                }
#pragma unroll
                for (uint b = 0; b < 4; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
#pragma unroll
                    for (uint r = 0; r < 8; ++r) {
                        if (valid[r]) {
                            a[r][b] = fma((float)q8_0_dot8_s4_c4(wa[r], wb[r], xa, xb4), ws[r] * xs, a[r][b]);
                        }
                    }
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                float ws[8];
                short4 wa[8], wb[8];
#pragma unroll
                for (uint r = 0; r < 8; ++r) {
                    if (valid[r]) {
                        ws[r] = q8_0_scale_h(wp[r] + off);
                        q8_0_unpack_sub_w(wp[r] + off, sub, wa[r], wb[r]);
                    } else {
                        ws[r] = 0.0f;
                        wa[r] = short4(0);
                        wb[r] = short4(0);
                    }
                }
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
#pragma unroll
                    for (uint r = 0; r < 8; ++r) {
                        if (valid[r]) {
                            a[r][b] = fma((float)q8_0_dot8_s4_c4(wa[r], wb[r], xa, xb4), ws[r] * xs, a[r][b]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
#pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const float ov = simd_shuffle_xor(a[r][b], 4);
            if (parity == 0) a[r][b] += ov;
        }
    }
    if (parity == 0 && valid[0] && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        float ws[8];
        short4 wa[8], wb[8];
#pragma unroll
        for (uint r = 0; r < 8; ++r) {
            if (valid[r]) {
                ws[r] = q8_0_scale_h(wp[r] + off);
                q8_0_unpack_sub_w(wp[r] + off, sub, wa[r], wb[r]);
            } else {
                ws[r] = 0.0f;
                wa[r] = short4(0);
                wb[r] = short4(0);
            }
        }
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float xs = q8_0_scale_h(xb);
            char4 xa, xb4;
            q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
#pragma unroll
            for (uint r = 0; r < 8; ++r) {
                if (valid[r]) {
                    a[r][b] = fma((float)q8_0_dot8_s4_c4(wa[r], wb[r], xa, xb4), ws[r] * xs, a[r][b]);
                }
            }
        }
    }
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
#pragma unroll
        for (uint b = 0; b < 4; ++b) {
            const float p1 = simd_shuffle_xor(a[r][b], 1);
            if (sub == 0 || sub == 2) a[r][b] += p1;
            const float p2 = simd_shuffle_xor(a[r][b], 2);
            if (sub8 == 0 && valid[r] && b < count) {
                output[(ulong)(b0 + b) * p.rows + (row0 + r)] = a[r][b] + p2;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// R003.F.2 Round-2 Candidate 11: `f2_t8_r4_b16`
// Exact fused2, 8 threads per 4 rows x 16 tokens (64 accs, 3.20 FMA/load).
// 16x weight reuse + 4x activation reuse in registers, ZERO threadgroup barriers.
// Dispatch: gx = ((M + tx/2 - 1) / (tx/2)) * tx, gy = (B + 15) / 16, ty = 1.
// ---------------------------------------------------------------------------
kernel void q8_0_projection_fused2_t8_r4_b16(device const uchar *weights [[buffer(0)]],
                                             device const uchar *input [[buffer(1)]],
                                             device float *output [[buffer(2)]],
                                             constant Q8ProjectionParams &p [[buffer(3)]],
                                             uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 4;
    const uint b0 = gid.y * 16;
    const uint count = (b0 < p.batch) ? min(16u, p.batch - b0) : 0u;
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

    float a0[16], a1[16], a2[16], a3[16];
#pragma unroll
    for (uint b = 0; b < 16; ++b) { a0[b] = 0.0f; a1[b] = 0.0f; a2[b] = 0.0f; a3[b] = 0.0f; }

    if (v0) {
        if (count == 16) {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0;
                short4 wa1 = short4(0), wb1 = short4(0);
                short4 wa2 = short4(0), wb2 = short4(0);
                short4 wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
#pragma unroll
                for (uint b = 0; b < 16; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        } else {
            for (uint block = 0; block + 1 < blocks; block += 2) {
                const ulong off = (ulong)(block + parity) * 34;
                const float ws0 = q8_0_scale_h(w0 + off);
                short4 wa0, wb0;
                short4 wa1 = short4(0), wb1 = short4(0);
                short4 wa2 = short4(0), wb2 = short4(0);
                short4 wa3 = short4(0), wb3 = short4(0);
                q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
                float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
                if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
                if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
                for (uint b = 0; b < count; ++b) {
                    device const uchar *xb = input_base + (ulong)b * row_bytes + off;
                    const float xs = q8_0_scale_h(xb);
                    char4 xa, xb4;
                    q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
                    a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
                    if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
                    if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
                    if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
                }
            }
        }
    }
#pragma unroll
    for (uint b = 0; b < 16; ++b) {
        const float o0 = simd_shuffle_xor(a0[b], 4);
        const float o1 = simd_shuffle_xor(a1[b], 4);
        const float o2 = simd_shuffle_xor(a2[b], 4);
        const float o3 = simd_shuffle_xor(a3[b], 4);
        if (parity == 0) { a0[b] += o0; a1[b] += o1; a2[b] += o2; a3[b] += o3; }
    }
    if (parity == 0 && v0 && (blocks & 1)) {
        const ulong off = (ulong)(blocks - 1) * 34;
        const float ws0 = q8_0_scale_h(w0 + off);
        short4 wa0, wb0;
        short4 wa1 = short4(0), wb1 = short4(0);
        short4 wa2 = short4(0), wb2 = short4(0);
        short4 wa3 = short4(0), wb3 = short4(0);
        q8_0_unpack_sub_w(w0 + off, sub, wa0, wb0);
        float ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
        if (v1) { ws1 = q8_0_scale_h(w1 + off); q8_0_unpack_sub_w(w1 + off, sub, wa1, wb1); }
        if (v2) { ws2 = q8_0_scale_h(w2 + off); q8_0_unpack_sub_w(w2 + off, sub, wa2, wb2); }
        if (v3) { ws3 = q8_0_scale_h(w3 + off); q8_0_unpack_sub_w(w3 + off, sub, wa3, wb3); }
        for (uint b = 0; b < count; ++b) {
            device const uchar *xb = input_base + (ulong)b * row_bytes + off;
            const float xs = q8_0_scale_h(xb);
            char4 xa, xb4;
            q8_0_unpack_sub_x_c4(xb, sub, xa, xb4);
            a0[b] = fma((float)q8_0_dot8_s4_c4(wa0, wb0, xa, xb4), ws0 * xs, a0[b]);
            if (v1) a1[b] = fma((float)q8_0_dot8_s4_c4(wa1, wb1, xa, xb4), ws1 * xs, a1[b]);
            if (v2) a2[b] = fma((float)q8_0_dot8_s4_c4(wa2, wb2, xa, xb4), ws2 * xs, a2[b]);
            if (v3) a3[b] = fma((float)q8_0_dot8_s4_c4(wa3, wb3, xa, xb4), ws3 * xs, a3[b]);
        }
    }
#pragma unroll
    for (uint b = 0; b < 16; ++b) {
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
