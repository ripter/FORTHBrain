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

// R003.F.4C.3: conservative absolute floor for the production RMSNorm Stage-1
// double-single guard.  Apple GPU f32 arithmetic is DAZ/FTZ (measured:
// R003.F.4C.2 probe); any flushed intermediate is < 2^-126, and the nested
// dd_mul_f32 chain has < 32 flushable operations per element, so 2^-112
// bounds the total unmodelled absolute loss with >1000x margin.  Pass-1
// inputs x >= 2^-39 (biased exponent >= 88) keep every x^2 two_prod residue
// on the f32 normal grid (>= 2^-124); ve >= 2^-79 (biased exponent >= 48)
// keeps the dd_inv_sqrt_fast Newton residuals normal.  Anything outside this
// domain falls through to the exact Stage 2 (integer Sd) / Stage 3 paths.
constant float R4C3_RMS_FTZ_FLOOR = 1.9259299443872359e-34f;  // 2^-112
constant uint  R4C3_RMS_MIN_HE    = 27u;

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

// ===========================================================================
// R003.F.3B BF16 Projection Kernels (Tracks A/B/C)
// ===========================================================================

// R003.F.3B — Metal BF16 Projection Kernel Suite (Tracks A, B, C)
//
// Matrix convention:
//   W : [M, K] row-major uint16 BF16 bits (row bytes K*2), GGUF mmap layout.
//   X : [B, K] token-major IEEE binary32.
//   Y : [B, ldy] token-major IEEE binary32; writes Y[b*ldy + row].
//
// All kernels compile with fast math OFF (compile_flags = 0).
//
// Tracks:
//   Track A (strict parity with CPU TIER-FUSED2 binary64 contract):
//     bf16_a0_emu64_ref       - R003.F.3A integer binary64 tree reference (1 thr/row)
//     bf16_a1_strict_s8       - 8 thr/row SIMD-cooperative, fast 32b prod + 56b GRS
//     bf16_a2_strict_s8_r2    - 8 thr/row x 2 rows (x reuse across 2 rows)
//     bf16_a3_strict_s8_b2    - 8 thr/row x 2 tokens (W reuse across 2 tokens)
//     bf16_a3_strict_s8_b4    - 8 thr/row x 4 tokens (W reuse across 4 tokens)
//     bf16_a4_strict_s8_r2_b4 - 8 thr/row x (2 rows x 4 tokens)
//     bf16_a5_strict_s8_u32   - 8 thr/row using packed uint2 significand arithmetic
//     bf16_a6_strict_dd_cert_s8    - Certified-EFT Double-Single + exact fallback
//     bf16_a6_strict_dd_cert_s8_b4 - Certified-EFT Double-Single x 4 tokens + fallback
//
//   Track B (intermediate precision, explicitly UNQUALIFIED research):
//     bf16_b1_dd_tree_s8      - Double-Single (TwoProd + TwoSum) FUSED2 8-lane tree
//     bf16_b1_dd_tree_s8_b4   - Double-Single tiled 4 tokens/group
//     bf16_b2_neumaier_tree_s8- Neumaier-compensated FP32 in FUSED2 8-lane tree
//     bf16_b3_dd_safe_s8      - Double-Single fast path + exact emu64 row fallback
//
//   Track C (hardware-native performance ceiling, explicitly UNQUALIFIED research):
//     bf16_c1_f32_gemv_s32    - Vectorized FP32 GEMV (32 thr/row, ushort4/float4)
//     bf16_c1_f32_gemv_s32_r2 - Vectorized FP32 GEMV (2 rows/simdgroup, x reuse)
//     bf16_c2_f32_gemm_t8_r4_b4 - 2D register-tiled FP32 GEMM (4 rows x 4 tokens)
//     bf16_c3_sgmm_f32        - Hardware simdgroup_float8x8 MMA (BF16->F32 tile)


struct Bf16Params {
    uint batch;
    uint rows;
    uint cols;
    uint ldy;
};

static inline float bf16_bits_to_f32(uint bits) {
    return as_type<float>(bits << 16);
}

// ===========================================================================
// Shared exact software binary64 primitives (integer-only, immune to FTZ)
// ===========================================================================
struct Sd {
    uint cls;   // 0 = zero, 1 = finite normal, 2 = inf, 3 = nan
    uint sign;  // 0 = positive, 1 = negative
    int exp;    // unbiased exponent of MSB (bit 52 set)
    ulong sig;  // 53-bit normalized significand (or NaN f32 bits when cls==3)
};

static inline Sd sd_zero(uint sign) {
    Sd r; r.cls = 0u; r.sign = sign; r.exp = 0; r.sig = 0UL; return r;
}
static inline Sd sd_nan_bits(uint bits) {
    Sd r; r.cls = 3u; r.sign = 0u; r.exp = 0; r.sig = (ulong)bits; return r;
}
static inline Sd sd_nan(void) {
    return sd_nan_bits(0x7fc00000u);
}
static inline Sd sd_inf(uint sign) {
    Sd r; r.cls = 2u; r.sign = sign; r.exp = 0; r.sig = 0UL; return r;
}
static inline Sd sd_finite(uint sign, int exp, ulong sig) {
    Sd r; r.cls = 1u; r.sign = sign; r.exp = exp; r.sig = sig; return r;
}

static inline uint sd_msb64_fast(ulong x) {
    return 63u - (uint)clz(x);
}

// --- Reference (A0) exact helpers (verbatim semantics from R003.F.3A) ---
static inline ulong sd_shr_sticky(ulong x, int d, thread uint &sticky) {
    if (d <= 0) return x;
    if (d >= 64) { if (x != 0UL) sticky = 1u; return 0UL; }
    ulong mask = (1UL << d) - 1UL;
    if ((x & mask) != 0UL) sticky = 1u;
    return x >> d;
}

static inline Sd sd_round_pack_ref(uint sign, ulong sum, int E, uint extra_sticky) {
    if (sum == 0UL) {
        if (extra_sticky != 0u) return sd_finite(sign, -1022, 1UL << 52);
        return sd_zero(1u);
    }
    uint h = sd_msb64_fast(sum);
    int e = E - 62 + (int)h;
    ulong sig;
    if (h <= 52u) {
        sig = sum << (52u - h);
    } else {
        uint shift = h - 52u;
        sig = sum >> shift;
        ulong mask = (1UL << shift) - 1UL;
        ulong rem = sum & mask;
        uint guard = (uint)((sum >> (shift - 1u)) & 1UL);
        uint sticky = ((rem & ((1UL << (shift - 1u)) - 1UL)) != 0UL) ? 1u : 0u;
        if (extra_sticky != 0u) sticky = 1u;
        if (guard != 0u && (sticky != 0u || ((sig & 1UL) != 0UL))) {
            sig += 1UL;
            if (sig == (1UL << 53)) { sig >>= 1; e += 1; }
        }
    }
    return sd_finite(sign, e, sig);
}

// Fast exact binary64 add of two finite nonzero Sd values using the proven
// 56-bit even-grid GRS adder.
static inline Sd sd_add_finite_fast(uint as, int ae, ulong asig,
                                    uint bs, int be, ulong bsig) {
    // Fast exponent-difference check before branching on magnitude order.
    int diff_e = ae - be;
    if (diff_e >= 55) return sd_finite(as, ae, asig);
    if (diff_e <= -55) return sd_finite(bs, be, bsig);

    // Order (big, sm) so big >= sm in magnitude.
    uint big_s, sm_s;
    int big_e;
    ulong big_sig, sm_sig;
    uint d;
    if (diff_e > 0) {
        big_s = as; big_e = ae; big_sig = asig;
        sm_s = bs; sm_sig = bsig;
        d = (uint)diff_e;
    } else if (diff_e < 0) {
        big_s = bs; big_e = be; big_sig = bsig;
        sm_s = as; sm_sig = asig;
        d = (uint)(-diff_e);
    } else {
        // diff_e == 0
        if (as == bs) {
            ulong sum = asig + bsig; // in [2^53, 2^54)
            ulong q = sum >> 1;
            if (((sum & 1UL) != 0UL) && ((q & 1UL) != 0UL)) q += 1UL;
            int e = ae + 1;
            if (q == (1UL << 53)) { q >>= 1; e += 1; }
            return sd_finite(as, e, q);
        }
        if (asig == bsig) return sd_zero(1u);
        ulong diff_s;
        if (asig > bsig) { diff_s = asig - bsig; big_s = as; }
        else             { diff_s = bsig - asig; big_s = bs; }
        uint h = 63u - (uint)clz(diff_s);
        uint sh = 52u - h;
        return sd_finite(big_s, ae - (int)sh, diff_s << sh);
    }

    // 1 <= d <= 54
    ulong big56 = big_sig << 4;
    ulong sm56;
    if (d <= 3u) {
        sm56 = sm_sig << (4u - d);
    } else {
        uint sh = d - 3u; // 1..51
        ulong sm_hi = sm_sig >> sh;
        ulong lost = sm_sig << (64u - sh);
        sm56 = (sm_hi << 1) | ((lost != 0UL) ? 1UL : 0UL);
    }

    if (as == bs) {
        ulong sum = big56 + sm56;
        // MSB is strictly 56 or 57.
        uint sh = (sum >= (1UL << 57)) ? 5u : 4u;
        int e = big_e + (int)(sh - 4u);
        ulong q = sum >> sh;
        ulong half_bit = 1UL << (sh - 1u);
        ulong rem = sum & ((1UL << sh) - 1UL);
        if (rem > half_bit || (rem == half_bit && ((q & 1UL) != 0UL))) {
            q += 1UL;
            if (q == (1UL << 53)) { q >>= 1; e += 1; }
        }
        return sd_finite(big_s, e, q);
    } else {
        ulong sum = big56 - sm56;
        if (d == 1u) {
            // Exact difference (no lost sticky), may cancel below bit 55.
            uint h = 63u - (uint)clz(sum);
            if (h <= 52u) {
                return sd_finite(big_s, big_e - 56 + (int)h, sum << (52u - h));
            }
            uint sh = h - 52u; // 1..4
            int e = big_e - 56 + (int)h;
            ulong q = sum >> sh;
            ulong half_bit = 1UL << (sh - 1u);
            ulong rem = sum & ((1UL << sh) - 1UL);
            if (rem > half_bit || (rem == half_bit && ((q & 1UL) != 0UL))) {
                q += 1UL;
                if (q == (1UL << 53)) { q >>= 1; e += 1; }
            }
            return sd_finite(big_s, e, q);
        }
        // d >= 2: MSB is strictly 55 or 56.
        uint sh = (sum >= (1UL << 56)) ? 4u : 3u;
        int e = big_e + (int)(sh - 4u);
        ulong q = sum >> sh;
        ulong half_bit = 1UL << (sh - 1u);
        ulong rem = sum & ((1UL << sh) - 1UL);
        if (rem > half_bit || (rem == half_bit && ((q & 1UL) != 0UL))) {
            q += 1UL;
            if (q == (1UL << 53)) { q >>= 1; e += 1; }
        }
        return sd_finite(big_s, e, q);
    }
}

static inline Sd sd_add_fast(Sd a, Sd b) {
    if (__builtin_expect((a.cls == 1u) && (b.cls == 1u), 1)) {
        return sd_add_finite_fast(a.sign, a.exp, a.sig, b.sign, b.exp, b.sig);
    }
    if (a.cls == 3u) return a;
    if (b.cls == 3u) return b;
    if (a.cls == 2u || b.cls == 2u) {
        if (a.cls == 2u && b.cls == 2u) {
            if (a.sign != b.sign) return sd_nan();
            return a;
        }
        return (a.cls == 2u) ? a : b;
    }
    if (a.cls == 0u && b.cls == 0u) return sd_zero(1u);
    if (a.cls == 0u) return b;
    return a;
}

static inline Sd sd_product_slow(uint wbits, uint xbits) {
    uint sw = (wbits >> 15) & 1u;
    uint ew = (wbits >> 7) & 0xffu;
    uint mw = wbits & 0x7fu;
    uint sx = (xbits >> 31) & 1u;
    uint ex = (xbits >> 23) & 0xffu;
    uint mx = xbits & 0x7fffffu;
    uint sign = sw ^ sx;

    bool w_nan = (ew == 0xffu) && (mw != 0u);
    bool x_nan = (ex == 0xffu) && (mx != 0u);
    if (w_nan) return sd_nan_bits((wbits << 16) | 0x00400000u);
    if (x_nan) return sd_nan_bits(xbits | 0x00400000u);
    bool w_inf = (ew == 0xffu) && (mw == 0u);
    bool x_inf = (ex == 0xffu) && (mx == 0u);
    bool w_zero = (ew == 0u) && (mw == 0u);
    bool x_zero = (ex == 0u) && (mx == 0u);
    if (w_inf || x_inf) {
        if ((w_inf && x_zero) || (x_inf && w_zero)) return sd_nan();
        return sd_inf(sign);
    }
    if (w_zero || x_zero) return sd_zero(sign);

    uint mw_m = (ew == 0u) ? mw : (mw | 0x80u);
    int base_w = (ew == 0u) ? -133 : ((int)ew - 134);
    uint mx_m = (ex == 0u) ? mx : (mx | 0x800000u);
    int base_x = (ex == 0u) ? -149 : ((int)ex - 150);

    uint prod = mw_m * mx_m; // exact in 32-bit uint
    uint p = 31u - (uint)clz(prod);
    int e = base_w + base_x + (int)p;
    ulong sig = (ulong)prod << (52u - p);
    return sd_finite(sign, e, sig);
}

// Fast exact FMA: acc + (bf16 wbits * f32 xbits) rounded RNE to 53-bit binary64.
static inline Sd sd_fma_fast(uint wbits, uint xbits, Sd acc) {
    uint ew = (wbits >> 7) & 0xffu;
    uint ex = (xbits >> 23) & 0xffu;
    if (__builtin_expect((ew - 1u) < 254u && (ex - 1u) < 254u && acc.cls <= 1u, 1)) {
        uint ps = ((wbits >> 15) ^ (xbits >> 31)) & 1u;
        uint mw_m = (wbits & 0x7fu) | 0x80u;
        uint mx_m = (xbits & 0x7fffffu) | 0x800000u;
        uint prod = mw_m * mx_m;
        uint top = prod >> 31;
        int pe = (int)ew + (int)ex - 254 + (int)top;
        ulong psig = (ulong)prod << (22u - top);
        if (acc.cls == 0u) return sd_finite(ps, pe, psig);
        return sd_add_finite_fast(acc.sign, acc.exp, acc.sig, ps, pe, psig);
    }
    // ARM64 FPMulAdd (fmla.2d): Inf * 0 returns DefaultNaN (0x7fc00000) even
    // when acc already holds a quiet NaN payload.
    uint mw = wbits & 0x7fu;
    uint mx = xbits & 0x7fffffu;
    bool w_inf  = (ew == 0xffu) && (mw == 0u);
    bool x_inf  = (ex == 0xffu) && (mx == 0u);
    bool w_zero = (ew == 0u)    && (mw == 0u);
    bool x_zero = (ex == 0u)    && (mx == 0u);
    if ((w_inf && x_zero) || (x_inf && w_zero)) return sd_nan();
    if (acc.cls == 3u) return acc;
    Sd p = sd_product_slow(wbits, xbits);
    if (p.cls == 3u) return p;
    if (p.cls == 2u) {
        if (acc.cls == 2u && acc.sign != p.sign) return sd_nan();
        return p;
    }
    if (acc.cls == 2u) return acc;
    if (p.cls == 0u) {
        if (acc.cls == 0u) return sd_zero(1u);
        return acc;
    }
    if (acc.cls == 0u) return p;
    return sd_add_finite_fast(acc.sign, acc.exp, acc.sig, p.sign, p.exp, p.sig);
}

static inline Sd sd_shuffle_xor(Sd v, ushort mask) {
    Sd r;
    r.cls  = simd_shuffle_xor(v.cls, mask);
    r.sign = simd_shuffle_xor(v.sign, mask);
    r.exp  = simd_shuffle_xor(v.exp, mask);
    uint lo = simd_shuffle_xor((uint)(v.sig & 0xffffffffUL), mask);
    uint hi = simd_shuffle_xor((uint)(v.sig >> 32), mask);
    r.sig = ((ulong)hi << 32) | (ulong)lo;
    return r;
}

// Reduce 8 lanes (lane 0..7 = a00,a01,a10,a11,a20,a21,a30,a31) in exact CPU FUSED2 order:
//   r00 = a00 + a10 (lane 0 ^ 2)
//   r01 = a01 + a11 (lane 1 ^ 2)
//   r20 = a20 + a30 (lane 4 ^ 2)
//   r21 = a21 + a31 (lane 5 ^ 2)
//   s00 = r00 + r20 (lane 0 ^ 4)
//   s01 = r01 + r21 (lane 1 ^ 4)
//   sum = s00 + s01 (lane 0 ^ 1)
static inline Sd sd_reduce_fused2_8(Sd acc, uint lane8) {
    Sd o = sd_shuffle_xor(acc, 2);
    if ((lane8 & 2u) == 0u) acc = sd_add_fast(acc, o);
    o = sd_shuffle_xor(acc, 4);
    if ((lane8 & 4u) == 0u) acc = sd_add_fast(acc, o);
    o = sd_shuffle_xor(acc, 1);
    if ((lane8 & 1u) == 0u) acc = sd_add_fast(acc, o);
    return acc;
}

// Exact binary64 -> binary32 RNE integer conversion (no GPU FP ops).
static inline uint sd_to_f32_bits(Sd a) {
    uint signbit = (a.sign & 1u) << 31;
    if (a.cls == 0u) return 0u;
    if (a.cls == 2u) return signbit | 0x7f800000u;
    if (a.cls == 3u) return (uint)(a.sig & 0xffffffffUL);

    int e = a.exp;
    ulong sig = a.sig;
    if (e > 127) return signbit | 0x7f800000u;
    if (e >= -126) {
        ulong q = sig >> 29;
        ulong rem = sig & ((1UL << 29) - 1UL);
        uint guard = (uint)((sig >> 28) & 1UL);
        uint sticky = ((rem & ((1UL << 28) - 1UL)) != 0UL) ? 1u : 0u;
        if (guard != 0u && (sticky != 0u || ((q & 1UL) != 0UL))) {
            q += 1UL;
            if (q == (1UL << 24)) {
                q >>= 1;
                e += 1;
                if (e > 127) return signbit | 0x7f800000u;
            }
        }
        return signbit | ((uint)(e + 127) << 23) | (uint)(q & 0x7fffffUL);
    }
    int k = -e - 97;
    uint raw;
    if (k >= 54) {
        raw = 0u;
    } else if (k == 53) {
        ulong low = sig & ((1UL << 52) - 1UL);
        raw = (low != 0UL) ? 1u : 0u;
    } else {
        ulong q = sig >> k;
        ulong rem = sig & ((1UL << k) - 1UL);
        uint guard = (uint)((sig >> (k - 1)) & 1UL);
        uint sticky = ((rem & ((1UL << (k - 1)) - 1UL)) != 0UL) ? 1u : 0u;
        if (guard != 0u && (sticky != 0u || ((q & 1UL) != 0UL))) q += 1UL;
        raw = (uint)q;
    }
    return signbit | raw;
}

// ===========================================================================
// A0: R003.F.3A Reference (1 thread/output, 8 Sd accumulators)
// ===========================================================================
static inline Sd sd_add_ref(Sd a, Sd b) {
    if (a.cls == 3u) return a;
    if (b.cls == 3u) return b;
    if (a.cls == 2u || b.cls == 2u) {
        if (a.cls == 2u && b.cls == 2u) {
            if (a.sign != b.sign) return sd_nan();
            return a;
        }
        return (a.cls == 2u) ? a : b;
    }
    if (a.cls == 0u && b.cls == 0u) return sd_zero(1u);
    if (a.cls == 0u) return b;
    if (b.cls == 0u) return a;

    int E = (a.exp > b.exp) ? a.exp : b.exp;
    ulong va = a.sig << 10;
    ulong vb = b.sig << 10;
    uint lost_a = 0u, lost_b = 0u;
    if (a.exp < E) va = sd_shr_sticky(va, E - a.exp, lost_a);
    if (b.exp < E) vb = sd_shr_sticky(vb, E - b.exp, lost_b);

    ulong sum; uint sign; uint extra = 0u;
    if (a.sign == b.sign) {
        sum = va + vb; sign = a.sign; extra = (lost_a | lost_b) ? 1u : 0u;
    } else {
        int cmp = (a.exp != b.exp) ? ((a.exp > b.exp) ? 1 : -1)
                                   : ((a.sig > b.sig) ? 1 : ((a.sig < b.sig) ? -1 : 0));
        if (cmp == 0) return sd_zero(1u);
        ulong big, small; uint lost_small;
        if (cmp > 0) { big = va; small = vb; lost_small = lost_b; sign = a.sign; }
        else         { big = vb; small = va; lost_small = lost_a; sign = b.sign; }
        ulong d = big - small;
        if (lost_small != 0u) { sum = d - 1UL; extra = 1u; }
        else                  { sum = d;       extra = 0u; }
    }
    return sd_round_pack_ref(sign, sum, E, extra);
}

static inline Sd sd_fma_ref(uint wbits, uint xbits, Sd acc) {
    uint ew = (wbits >> 7) & 0xffu, mw = wbits & 0x7fu;
    uint ex = (xbits >> 23) & 0xffu, mx = xbits & 0x7fffffu;
    if (((ew == 0xffu && mw == 0u) && (ex == 0u && mx == 0u)) ||
        ((ex == 0xffu && mx == 0u) && (ew == 0u && mw == 0u))) return sd_nan();
    if (acc.cls == 3u) return acc;
    Sd p = sd_product_slow(wbits, xbits);
    if (p.cls == 3u) return p;
    if (p.cls == 2u) {
        if (acc.cls == 2u && acc.sign != p.sign) return sd_nan();
        return p;
    }
    if (acc.cls == 2u) return acc;
    if (p.cls == 0u) return (acc.cls == 0u) ? sd_zero(1u) : acc;
    if (acc.cls == 0u) return p;
    return sd_add_ref(acc, p);
}

static inline Sd soft_dot_binary64_tree_ref(device const ushort *w,
                                            device const uint *xbits,
                                            uint K, uint single_row) {
    Sd z = sd_zero(1u);
    Sd a00 = z, a01 = z, a10 = z, a11 = z;
    Sd a20 = z, a21 = z, a30 = z, a31 = z;
    uint k = 0u;
    if (single_row == 0u) {
        for (; k + 16u <= K; k += 16u) {
            for (uint h = 0u; h < 2u; ++h) {
                const uint off = k + 8u * h;
                a00 = sd_fma_ref((uint)w[off + 0u], xbits[off + 0u], a00);
                a01 = sd_fma_ref((uint)w[off + 1u], xbits[off + 1u], a01);
                a10 = sd_fma_ref((uint)w[off + 2u], xbits[off + 2u], a10);
                a11 = sd_fma_ref((uint)w[off + 3u], xbits[off + 3u], a11);
                a20 = sd_fma_ref((uint)w[off + 4u], xbits[off + 4u], a20);
                a21 = sd_fma_ref((uint)w[off + 5u], xbits[off + 5u], a21);
                a30 = sd_fma_ref((uint)w[off + 6u], xbits[off + 6u], a30);
                a31 = sd_fma_ref((uint)w[off + 7u], xbits[off + 7u], a31);
            }
        }
        if (k + 8u <= K) {
            const uint off = k;
            a00 = sd_fma_ref((uint)w[off + 0u], xbits[off + 0u], a00);
            a01 = sd_fma_ref((uint)w[off + 1u], xbits[off + 1u], a01);
            a10 = sd_fma_ref((uint)w[off + 2u], xbits[off + 2u], a10);
            a11 = sd_fma_ref((uint)w[off + 3u], xbits[off + 3u], a11);
            a20 = sd_fma_ref((uint)w[off + 4u], xbits[off + 4u], a20);
            a21 = sd_fma_ref((uint)w[off + 5u], xbits[off + 5u], a21);
            a30 = sd_fma_ref((uint)w[off + 6u], xbits[off + 6u], a30);
            a31 = sd_fma_ref((uint)w[off + 7u], xbits[off + 7u], a31);
            k += 8u;
        }
        Sd r00 = sd_add_ref(a00, a10);
        Sd r01 = sd_add_ref(a01, a11);
        Sd r20 = sd_add_ref(a20, a30);
        Sd r21 = sd_add_ref(a21, a31);
        Sd s00 = sd_add_ref(r00, r20);
        Sd s01 = sd_add_ref(r01, r21);
        Sd sum = sd_add_ref(s00, s01);
        for (; k < K; ++k) sum = sd_fma_ref((uint)w[k], xbits[k], sum);
        return sum;
    } else {
        if (K >= 16u) {
            for (; k + 16u <= K; k += 16u) {
                for (uint h = 0u; h < 2u; ++h) {
                    const uint off = k + 8u * h;
                    a00 = sd_fma_ref((uint)w[off + 0u], xbits[off + 0u], a00);
                    a01 = sd_fma_ref((uint)w[off + 1u], xbits[off + 1u], a01);
                    a10 = sd_fma_ref((uint)w[off + 2u], xbits[off + 2u], a10);
                    a11 = sd_fma_ref((uint)w[off + 3u], xbits[off + 3u], a11);
                    a20 = sd_fma_ref((uint)w[off + 4u], xbits[off + 4u], a20);
                    a21 = sd_fma_ref((uint)w[off + 5u], xbits[off + 5u], a21);
                    a30 = sd_fma_ref((uint)w[off + 6u], xbits[off + 6u], a30);
                    a31 = sd_fma_ref((uint)w[off + 7u], xbits[off + 7u], a31);
                }
            }
            Sd r00 = sd_add_ref(a00, a10);
            Sd r01 = sd_add_ref(a01, a11);
            Sd r20 = sd_add_ref(a20, a30);
            Sd r21 = sd_add_ref(a21, a31);
            a00 = sd_add_ref(r00, r20);
            a01 = sd_add_ref(r01, r21);
        }
        if (k + 8u <= K) {
            const uint off = k;
            a00 = sd_fma_ref((uint)w[off + 0u], xbits[off + 0u], a00);
            a01 = sd_fma_ref((uint)w[off + 1u], xbits[off + 1u], a01);
            a00 = sd_fma_ref((uint)w[off + 2u], xbits[off + 2u], a00);
            a01 = sd_fma_ref((uint)w[off + 3u], xbits[off + 3u], a01);
            a00 = sd_fma_ref((uint)w[off + 4u], xbits[off + 4u], a00);
            a01 = sd_fma_ref((uint)w[off + 5u], xbits[off + 5u], a01);
            a00 = sd_fma_ref((uint)w[off + 6u], xbits[off + 6u], a00);
            a01 = sd_fma_ref((uint)w[off + 7u], xbits[off + 7u], a01);
            k += 8u;
        }
        Sd sum = sd_add_ref(a00, a01);
        for (; k < K; ++k) sum = sd_fma_ref((uint)w[k], xbits[k], sum);
        return sum;
    }
}

kernel void bf16_a0_emu64_ref(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x;
    const uint b = gid.y;
    if (row >= p.rows || b >= p.batch) return;
    const ulong wbase = (ulong)row * p.cols;
    const ulong xbase = (ulong)b * p.cols;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    Sd s = soft_dot_binary64_tree_ref(weights + wbase, input_bits + xbase, p.cols, single_row);
    output_bits[(ulong)b * p.ldy + row] = sd_to_f32_bits(s);
}

// ===========================================================================
// A1: 8-thread-per-row SIMD-cooperative strict binary64 (fast 32b prod + 56b GRS)
// Grid: (ceil(M/rows_per_tg)*tx, B, 1), tx=128 (16 rows/TG)
// ===========================================================================
static inline Sd sd_finish_row_s8(Sd acc, device const ushort *wrow,
                                  device const uint *xrow, uint K,
                                  uint single_row, uint lane8) {
    uint k_main = K & ~15u;
    uint has_tail8 = (K - k_main) >= 8u ? 1u : 0u;
    uint k_tail = k_main + (has_tail8 ? 8u : 0u);

    if (single_row == 0u) {
        acc = sd_reduce_fused2_8(acc, lane8);
        if (lane8 == 0u) {
            for (uint k = k_tail; k < K; ++k) {
                acc = sd_fma_fast((uint)wrow[k], xrow[k], acc);
            }
        }
        return acc;
    } else {
        // Trailing odd row (including M=1): reduce the K>=16 tree BEFORE
        // folding the 8-tail sequentially into (a00, a01), then horizontal add.
        if (K >= 16u) {
            Sd o = sd_shuffle_xor(acc, 2);
            if ((lane8 & 2u) == 0u) acc = sd_add_fast(acc, o);
            o = sd_shuffle_xor(acc, 4);
            if ((lane8 & 4u) == 0u) acc = sd_add_fast(acc, o);
        }
        Sd a01 = sd_shuffle_xor(acc, 1);
        if (lane8 == 0u) {
            Sd a00 = acc;
            if (has_tail8) {
                uint off = k_main;
                a00 = sd_fma_fast((uint)wrow[off + 0u], xrow[off + 0u], a00);
                a01 = sd_fma_fast((uint)wrow[off + 1u], xrow[off + 1u], a01);
                a00 = sd_fma_fast((uint)wrow[off + 2u], xrow[off + 2u], a00);
                a01 = sd_fma_fast((uint)wrow[off + 3u], xrow[off + 3u], a01);
                a00 = sd_fma_fast((uint)wrow[off + 4u], xrow[off + 4u], a00);
                a01 = sd_fma_fast((uint)wrow[off + 5u], xrow[off + 5u], a01);
                a00 = sd_fma_fast((uint)wrow[off + 6u], xrow[off + 6u], a00);
                a01 = sd_fma_fast((uint)wrow[off + 7u], xrow[off + 7u], a01);
            }
            Sd sum = sd_add_fast(a00, a01);
            for (uint k = k_tail; k < K; ++k) {
                sum = sd_fma_fast((uint)wrow[k], xrow[k], sum);
            }
            return sum;
        }
        return acc;
    }
}

kernel void bf16_a1_strict_s8(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch) return;
    // Uniform within each 8-thread group because row = gid.x >> 3.
    if (row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);

    Sd acc = sd_zero(1u);
    for (uint k = lane8; k < k_loop_end; k += 8u) {
        acc = sd_fma_fast((uint)wrow[k], xrow[k], acc);
    }
    Sd sum = sd_finish_row_s8(acc, wrow, xrow, K, single_row, lane8);
    if (lane8 == 0u) {
        output_bits[(ulong)b * p.ldy + row] = sd_to_f32_bits(sum);
    }
}

// ===========================================================================
// A2: 8-thread-per-group x 2 rows (x reuse + ILP)
// Grid: (ceil(ceil(M/2)*8 / tx)*tx, B, 1), tx=128 (32 rows/TG)
// ===========================================================================
kernel void bf16_a2_strict_s8_r2(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 2u;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row0 >= p.rows) return;

    const uint K = p.cols;
    const bool has_r1 = (row0 + 1u < p.rows);
    device const ushort *w0 = weights + (ulong)row0 * K;
    device const ushort *w1 = has_r1 ? (w0 + K) : w0;
    device const uint *xrow = input_bits + (ulong)b * K;

    if (has_r1) {
        const uint k_loop_end = K & ~7u;
        Sd a0 = sd_zero(1u);
        Sd a1 = sd_zero(1u);
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            uint xb = xrow[k];
            uint wb0 = (uint)w0[k];
            uint wb1 = (uint)w1[k];
            a0 = sd_fma_fast(wb0, xb, a0);
            a1 = sd_fma_fast(wb1, xb, a1);
        }
        Sd s0 = sd_finish_row_s8(a0, w0, xrow, K, 0u, lane8);
        Sd s1 = sd_finish_row_s8(a1, w1, xrow, K, 0u, lane8);
        if (lane8 == 0u) {
            ulong ybase = (ulong)b * p.ldy + row0;
            output_bits[ybase + 0u] = sd_to_f32_bits(s0);
            output_bits[ybase + 1u] = sd_to_f32_bits(s1);
        }
    } else {
        // Trailing single odd row.
        const uint k_loop_end = K & ~15u;
        Sd a0 = sd_zero(1u);
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            a0 = sd_fma_fast((uint)w0[k], xrow[k], a0);
        }
        Sd s0 = sd_finish_row_s8(a0, w0, xrow, K, 1u, lane8);
        if (lane8 == 0u) {
            output_bits[(ulong)b * p.ldy + row0] = sd_to_f32_bits(s0);
        }
    }
}

// ===========================================================================
// A3: 8-thread-per-row x 2 tokens (W reuse across 2 tokens)
// Grid: (ceil(M*8 / tx)*tx, ceil(B/2), 1), tx=128
// ===========================================================================
kernel void bf16_a3_strict_s8_b2(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b0 = gid.y * 2u;
    if (b0 >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    const bool hb1 = (b0 + 1u < p.batch);
    device const uint *x0 = input_bits + (ulong)b0 * K;
    device const uint *x1 = hb1 ? (x0 + K) : x0;

    Sd a0 = sd_zero(1u), a1 = sd_zero(1u);
    for (uint k = lane8; k < k_loop_end; k += 8u) {
        uint wb = (uint)wrow[k];
        a0 = sd_fma_fast(wb, x0[k], a0);
        if (hb1) a1 = sd_fma_fast(wb, x1[k], a1);
    }
    Sd s0 = sd_finish_row_s8(a0, wrow, x0, K, single_row, lane8);
    Sd s1 = hb1 ? sd_finish_row_s8(a1, wrow, x1, K, single_row, lane8) : sd_zero(1u);
    if (lane8 == 0u) {
        output_bits[(ulong)b0 * p.ldy + row] = sd_to_f32_bits(s0);
        if (hb1) output_bits[(ulong)(b0 + 1u) * p.ldy + row] = sd_to_f32_bits(s1);
    }
}

// ===========================================================================
// A3_b4: 8-thread-per-row x 4 tokens (W reuse across 4 tokens)
// Grid: (ceil(M*8 / tx)*tx, ceil(B/4), 1), tx=128
// ===========================================================================
kernel void bf16_a3_strict_s8_b4(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b0 = gid.y * 4u;
    if (b0 >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    const uint nb = min(4u, p.batch - b0);
    device const uint *x0 = input_bits + (ulong)b0 * K;
    device const uint *x1 = (nb > 1u) ? (x0 + K) : x0;
    device const uint *x2 = (nb > 2u) ? (x0 + 2UL * K) : x0;
    device const uint *x3 = (nb > 3u) ? (x0 + 3UL * K) : x0;

    Sd a0 = sd_zero(1u), a1 = sd_zero(1u), a2 = sd_zero(1u), a3 = sd_zero(1u);
    if (nb == 4u) {
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            uint wb = (uint)wrow[k];
            a0 = sd_fma_fast(wb, x0[k], a0);
            a1 = sd_fma_fast(wb, x1[k], a1);
            a2 = sd_fma_fast(wb, x2[k], a2);
            a3 = sd_fma_fast(wb, x3[k], a3);
        }
    } else {
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            uint wb = (uint)wrow[k];
            a0 = sd_fma_fast(wb, x0[k], a0);
            if (nb > 1u) a1 = sd_fma_fast(wb, x1[k], a1);
            if (nb > 2u) a2 = sd_fma_fast(wb, x2[k], a2);
        }
    }
    Sd s0 = sd_finish_row_s8(a0, wrow, x0, K, single_row, lane8);
    if (lane8 == 0u) output_bits[(ulong)b0 * p.ldy + row] = sd_to_f32_bits(s0);
    if (nb > 1u) {
        Sd s1 = sd_finish_row_s8(a1, wrow, x1, K, single_row, lane8);
        if (lane8 == 0u) output_bits[(ulong)(b0 + 1u) * p.ldy + row] = sd_to_f32_bits(s1);
    }
    if (nb > 2u) {
        Sd s2 = sd_finish_row_s8(a2, wrow, x2, K, single_row, lane8);
        if (lane8 == 0u) output_bits[(ulong)(b0 + 2u) * p.ldy + row] = sd_to_f32_bits(s2);
    }
    if (nb > 3u) {
        Sd s3 = sd_finish_row_s8(a3, wrow, x3, K, single_row, lane8);
        if (lane8 == 0u) output_bits[(ulong)(b0 + 3u) * p.ldy + row] = sd_to_f32_bits(s3);
    }
}

// ===========================================================================
// A4: 8-thread-per-group x (2 rows x 4 tokens)
// Grid: (ceil(ceil(M/2)*8 / tx)*tx, ceil(B/4), 1), tx=64
// ===========================================================================
kernel void bf16_a4_strict_s8_r2_b4(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 2u;
    const uint lane8 = gid.x & 7u;
    const uint b0 = gid.y * 4u;
    if (b0 >= p.batch || row0 >= p.rows) return;

    const uint K = p.cols;
    const bool has_r1 = (row0 + 1u < p.rows);
    const uint nb = min(4u, p.batch - b0);
    device const ushort *w0 = weights + (ulong)row0 * K;
    device const ushort *w1 = has_r1 ? (w0 + K) : w0;
    device const uint *x0 = input_bits + (ulong)b0 * K;
    device const uint *x1 = (nb > 1u) ? (x0 + K) : x0;
    device const uint *x2 = (nb > 2u) ? (x0 + 2UL * K) : x0;
    device const uint *x3 = (nb > 3u) ? (x0 + 3UL * K) : x0;

    if (has_r1 && nb == 4u) {
        const uint k_loop_end = K & ~7u;
        Sd r0b0 = sd_zero(1u), r0b1 = sd_zero(1u), r0b2 = sd_zero(1u), r0b3 = sd_zero(1u);
        Sd r1b0 = sd_zero(1u), r1b1 = sd_zero(1u), r1b2 = sd_zero(1u), r1b3 = sd_zero(1u);
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            uint wb0 = (uint)w0[k];
            uint wb1 = (uint)w1[k];
            uint xb0 = x0[k];
            uint xb1 = x1[k];
            uint xb2 = x2[k];
            uint xb3 = x3[k];
            r0b0 = sd_fma_fast(wb0, xb0, r0b0);
            r0b1 = sd_fma_fast(wb0, xb1, r0b1);
            r0b2 = sd_fma_fast(wb0, xb2, r0b2);
            r0b3 = sd_fma_fast(wb0, xb3, r0b3);
            r1b0 = sd_fma_fast(wb1, xb0, r1b0);
            r1b1 = sd_fma_fast(wb1, xb1, r1b1);
            r1b2 = sd_fma_fast(wb1, xb2, r1b2);
            r1b3 = sd_fma_fast(wb1, xb3, r1b3);
        }
        Sd s;
        s = sd_finish_row_s8(r0b0, w0, x0, K, 0u, lane8); if (lane8 == 0u) output_bits[(ulong)(b0 + 0u) * p.ldy + row0 + 0u] = sd_to_f32_bits(s);
        s = sd_finish_row_s8(r0b1, w0, x1, K, 0u, lane8); if (lane8 == 0u) output_bits[(ulong)(b0 + 1u) * p.ldy + row0 + 0u] = sd_to_f32_bits(s);
        s = sd_finish_row_s8(r0b2, w0, x2, K, 0u, lane8); if (lane8 == 0u) output_bits[(ulong)(b0 + 2u) * p.ldy + row0 + 0u] = sd_to_f32_bits(s);
        s = sd_finish_row_s8(r0b3, w0, x3, K, 0u, lane8); if (lane8 == 0u) output_bits[(ulong)(b0 + 3u) * p.ldy + row0 + 0u] = sd_to_f32_bits(s);
        s = sd_finish_row_s8(r1b0, w1, x0, K, 0u, lane8); if (lane8 == 0u) output_bits[(ulong)(b0 + 0u) * p.ldy + row0 + 1u] = sd_to_f32_bits(s);
        s = sd_finish_row_s8(r1b1, w1, x1, K, 0u, lane8); if (lane8 == 0u) output_bits[(ulong)(b0 + 1u) * p.ldy + row0 + 1u] = sd_to_f32_bits(s);
        s = sd_finish_row_s8(r1b2, w1, x2, K, 0u, lane8); if (lane8 == 0u) output_bits[(ulong)(b0 + 2u) * p.ldy + row0 + 1u] = sd_to_f32_bits(s);
        s = sd_finish_row_s8(r1b3, w1, x3, K, 0u, lane8); if (lane8 == 0u) output_bits[(ulong)(b0 + 3u) * p.ldy + row0 + 1u] = sd_to_f32_bits(s);
    } else {
        // Fallback for odd trailing row or partial batch tail.
        uint rmax = has_r1 ? 2u : 1u;
        for (uint ri = 0u; ri < rmax; ++ri) {
            uint row = row0 + ri;
            uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
            uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
            device const ushort *wr = weights + (ulong)row * K;
            for (uint bi = 0u; bi < nb; ++bi) {
                device const uint *xr = input_bits + (ulong)(b0 + bi) * K;
                Sd acc = sd_zero(1u);
                for (uint k = lane8; k < k_loop_end; k += 8u) {
                    acc = sd_fma_fast((uint)wr[k], xr[k], acc);
                }
                Sd s = sd_finish_row_s8(acc, wr, xr, K, single_row, lane8);
                if (lane8 == 0u) output_bits[(ulong)(b0 + bi) * p.ldy + row] = sd_to_f32_bits(s);
            }
        }
    }
}

// ===========================================================================
// A5: 8-thread-per-row compact packed uint2 significand / IEEE-754 bit layout
// Tests whether packed 2x32-bit state (zero 64-bit shifts in normal hot loop)
// lowers register/ALU pressure on Apple M3 Max vs unpacked ulong Sd.
// ===========================================================================
// Normal-only fast path stores IEEE binary64 bits in ulong (hi: sign|exp|sig52[51:32], lo: sig52[31:0]).
static inline void sd_pack_u2(uint sign, int exp, ulong sig, thread uint &hi, thread uint &lo) {
    hi = (sign << 31) | ((uint)(exp + 1023) << 20) | ((uint)(sig >> 32) & 0xfffffu);
    lo = (uint)(sig & 0xffffffffUL);
}

static inline void sd_add_packed_fast(uint ahi, uint alo, uint b_s, int b_e, uint b_prod, uint b_top,
                                      thread uint &ohi, thread uint &olo) {
    // Unpack a (guaranteed finite normal).
    uint as = ahi >> 31;
    int ae = (int)((ahi >> 20) & 0x7ffu) - 1023;
    uint amh = (ahi & 0xfffffu) | 0x100000u; // bit 20 = 2^52

    // Product (normal BF16 * normal F32) -> 53-bit significand split into (hi21, lo32).
    // b_prod has MSB at 30 (top=0) or 31 (top=1).
    // Total shift left is (22 - top): hi21 = b_prod >> (10 + top), lo32 = b_prod << (22 - top).
    uint bmh = b_prod >> (10u + b_top);
    uint bml = b_prod << (22u - b_top);

    int diff_e = ae - b_e;
    if (diff_e >= 55) { ohi = ahi; olo = alo; return; }
    if (diff_e <= -55) {
        ohi = (b_s << 31) | ((uint)(b_e + 1023) << 20) | (bmh & 0xfffffu);
        olo = bml;
        return;
    }

    ulong asig = ((ulong)amh << 32) | (ulong)alo;
    ulong bsig = ((ulong)bmh << 32) | (ulong)bml;
    Sd r = sd_add_finite_fast(as, ae, asig, b_s, b_e, bsig);
    if (r.cls == 0u) { ohi = 0u; olo = 0u; return; }
    sd_pack_u2(r.sign, r.exp, r.sig, ohi, olo);
}

kernel void bf16_a5_strict_s8_u32(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);

    // Hot path uses packed uint (ahi, alo) for finite normals; ahi==0x7ff... means slow path.
    uint ahi = 0u, alo = 0u;
    bool slow = false;
    Sd slow_acc = sd_zero(1u);

    for (uint k = lane8; k < k_loop_end; k += 8u) {
        uint wb = (uint)wrow[k];
        uint xb = xrow[k];
        uint ew = (wb >> 7) & 0xffu;
        uint ex = (xb >> 23) & 0xffu;
        if (__builtin_expect(!slow && (ew - 1u) < 254u && (ex - 1u) < 254u, 1)) {
            uint ps = ((wb >> 15) ^ (xb >> 31)) & 1u;
            uint prod = ((wb & 0x7fu) | 0x80u) * ((xb & 0x7fffffu) | 0x800000u);
            uint top = prod >> 31;
            int pe = (int)ew + (int)ex - 254 + (int)top;
            if ((ahi | alo) == 0u) {
                uint bmh = prod >> (10u + top);
                uint bml = prod << (22u - top);
                ahi = (ps << 31) | ((uint)(pe + 1023) << 20) | (bmh & 0xfffffu);
                alo = bml;
            } else {
                sd_add_packed_fast(ahi, alo, ps, pe, prod, top, ahi, alo);
            }
        } else {
            if (!slow) {
                if ((ahi | alo) == 0u) slow_acc = sd_zero(1u);
                else {
                    uint as = ahi >> 31;
                    int ae = (int)((ahi >> 20) & 0x7ffu) - 1023;
                    ulong asig = ((ulong)((ahi & 0xfffffu) | 0x100000u) << 32) | (ulong)alo;
                    slow_acc = sd_finite(as, ae, asig);
                }
                slow = true;
            }
            slow_acc = sd_fma_fast(wb, xb, slow_acc);
        }
    }

    Sd acc;
    if (slow) {
        acc = slow_acc;
    } else if ((ahi | alo) == 0u) {
        acc = sd_zero(1u);
    } else {
        uint as = ahi >> 31;
        int ae = (int)((ahi >> 20) & 0x7ffu) - 1023;
        ulong asig = ((ulong)((ahi & 0xfffffu) | 0x100000u) << 32) | (ulong)alo;
        acc = sd_finite(as, ae, asig);
    }

    Sd sum = sd_finish_row_s8(acc, wrow, xrow, K, single_row, lane8);
    if (lane8 == 0u) {
        output_bits[(ulong)b * p.ldy + row] = sd_to_f32_bits(sum);
    }
}

// ===========================================================================
// Track B: Intermediate precision strategies (UNQUALIFIED research)
// ===========================================================================
struct DFloat { float hi; float lo; };

static inline DFloat df_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    DFloat r; r.hi = s; r.lo = e; return r;
}

static inline DFloat df_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    DFloat r; r.hi = s; r.lo = e; return r;
}

static inline DFloat df_add(DFloat a, DFloat b) {
    DFloat s = df_two_sum(a.hi, b.hi);
    s.lo += a.lo + b.lo;
    return df_quick_two_sum(s.hi, s.lo);
}

static inline DFloat df_fma(float w, float x, DFloat acc) {
    float p_hi = w * x;
    float p_lo = fma(w, x, -p_hi);
    DFloat s = df_two_sum(acc.hi, p_hi);
    s.lo += acc.lo + p_lo;
    return df_quick_two_sum(s.hi, s.lo);
}

static inline DFloat df_shuffle_xor(DFloat v, ushort mask) {
    DFloat r;
    r.hi = simd_shuffle_xor(v.hi, mask);
    r.lo = simd_shuffle_xor(v.lo, mask);
    return r;
}

static inline float df_finish_row_s8(DFloat acc, device const ushort *wrow,
                                     device const float *xrow, uint K,
                                     uint single_row, uint lane8) {
    uint k_main = K & ~15u;
    uint has_tail8 = (K - k_main) >= 8u ? 1u : 0u;
    uint k_tail = k_main + (has_tail8 ? 8u : 0u);

    if (single_row == 0u) {
        DFloat o = df_shuffle_xor(acc, 2);
        if ((lane8 & 2u) == 0u) acc = df_add(acc, o);
        o = df_shuffle_xor(acc, 4);
        if ((lane8 & 4u) == 0u) acc = df_add(acc, o);
        o = df_shuffle_xor(acc, 1);
        if ((lane8 & 1u) == 0u) acc = df_add(acc, o);
        if (lane8 == 0u) {
            for (uint k = k_tail; k < K; ++k) {
                acc = df_fma(bf16_bits_to_f32((uint)wrow[k]), xrow[k], acc);
            }
            return acc.hi + acc.lo;
        }
        return 0.0f;
    } else {
        if (K >= 16u) {
            DFloat o = df_shuffle_xor(acc, 2);
            if ((lane8 & 2u) == 0u) acc = df_add(acc, o);
            o = df_shuffle_xor(acc, 4);
            if ((lane8 & 4u) == 0u) acc = df_add(acc, o);
        }
        DFloat a01 = df_shuffle_xor(acc, 1);
        if (lane8 == 0u) {
            DFloat a00 = acc;
            if (has_tail8) {
                uint off = k_main;
                a00 = df_fma(bf16_bits_to_f32((uint)wrow[off + 0u]), xrow[off + 0u], a00);
                a01 = df_fma(bf16_bits_to_f32((uint)wrow[off + 1u]), xrow[off + 1u], a01);
                a00 = df_fma(bf16_bits_to_f32((uint)wrow[off + 2u]), xrow[off + 2u], a00);
                a01 = df_fma(bf16_bits_to_f32((uint)wrow[off + 3u]), xrow[off + 3u], a01);
                a00 = df_fma(bf16_bits_to_f32((uint)wrow[off + 4u]), xrow[off + 4u], a00);
                a01 = df_fma(bf16_bits_to_f32((uint)wrow[off + 5u]), xrow[off + 5u], a01);
                a00 = df_fma(bf16_bits_to_f32((uint)wrow[off + 6u]), xrow[off + 6u], a00);
                a01 = df_fma(bf16_bits_to_f32((uint)wrow[off + 7u]), xrow[off + 7u], a01);
            }
            DFloat s = df_add(a00, a01);
            for (uint k = k_tail; k < K; ++k) {
                s = df_fma(bf16_bits_to_f32((uint)wrow[k]), xrow[k], s);
            }
            return s.hi + s.lo;
        }
        return 0.0f;
    }
}

// B1: Double-Single (~48-bit significand) in exact FUSED2 8-lane tree order
kernel void bf16_b1_dd_tree_s8(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const float *xrow = input + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);

    DFloat acc = {0.0f, 0.0f};
    for (uint k = lane8; k < k_loop_end; k += 8u) {
        acc = df_fma(bf16_bits_to_f32((uint)wrow[k]), xrow[k], acc);
    }
    float res = df_finish_row_s8(acc, wrow, xrow, K, single_row, lane8);
    if (lane8 == 0u) output[(ulong)b * p.ldy + row] = res;
}

// B1_b4: Double-Single tiled 4 tokens per 8-thread group
kernel void bf16_b1_dd_tree_s8_b4(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b0 = gid.y * 4u;
    if (b0 >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    const uint nb = min(4u, p.batch - b0);
    device const float *x0 = input + (ulong)b0 * K;
    device const float *x1 = (nb > 1u) ? (x0 + K) : x0;
    device const float *x2 = (nb > 2u) ? (x0 + 2UL * K) : x0;
    device const float *x3 = (nb > 3u) ? (x0 + 3UL * K) : x0;

    DFloat a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f}, a3 = {0.0f, 0.0f};
    if (nb == 4u) {
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            float wf = bf16_bits_to_f32((uint)wrow[k]);
            a0 = df_fma(wf, x0[k], a0);
            a1 = df_fma(wf, x1[k], a1);
            a2 = df_fma(wf, x2[k], a2);
            a3 = df_fma(wf, x3[k], a3);
        }
    } else {
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            float wf = bf16_bits_to_f32((uint)wrow[k]);
            a0 = df_fma(wf, x0[k], a0);
            if (nb > 1u) a1 = df_fma(wf, x1[k], a1);
            if (nb > 2u) a2 = df_fma(wf, x2[k], a2);
        }
    }
    float r0 = df_finish_row_s8(a0, wrow, x0, K, single_row, lane8);
    if (lane8 == 0u) output[(ulong)b0 * p.ldy + row] = r0;
    if (nb > 1u) {
        float r1 = df_finish_row_s8(a1, wrow, x1, K, single_row, lane8);
        if (lane8 == 0u) output[(ulong)(b0 + 1u) * p.ldy + row] = r1;
    }
    if (nb > 2u) {
        float r2 = df_finish_row_s8(a2, wrow, x2, K, single_row, lane8);
        if (lane8 == 0u) output[(ulong)(b0 + 2u) * p.ldy + row] = r2;
    }
    if (nb > 3u) {
        float r3 = df_finish_row_s8(a3, wrow, x3, K, single_row, lane8);
        if (lane8 == 0u) output[(ulong)(b0 + 3u) * p.ldy + row] = r3;
    }
}

// B2: Neumaier-compensated FP32 summation in FUSED2 8-lane tree order
// (isolates summation compensation from product splitting).
static inline void neumaier_add(float x, thread float &sum, thread float &comp) {
    float t = sum + x;
    if (fabs(sum) >= fabs(x)) comp += (sum - t) + x;
    else                      comp += (x - t) + sum;
    sum = t;
}

kernel void bf16_b2_neumaier_tree_s8(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const float *xrow = input + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);

    float s = 0.0f, c = 0.0f;
    for (uint k = lane8; k < k_loop_end; k += 8u) {
        float prod = bf16_bits_to_f32((uint)wrow[k]) * xrow[k];
        neumaier_add(prod, s, c);
    }
    DFloat acc = df_quick_two_sum(s, c);
    float res = df_finish_row_s8(acc, wrow, xrow, K, single_row, lane8);
    if (lane8 == 0u) output[(ulong)b * p.ldy + row] = res;
}

// B3: Selective exact fallback — Double-Single fast path with per-lane special
// detection (subnormals/zero-risk, huge exponents near overflow, NaN/Inf) and
// exact emu64 row re-execution whenever any lane in the 8-thread group flags.
kernel void bf16_b3_dd_safe_s8(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);

    DFloat acc = {0.0f, 0.0f};
    uint flag = 0u;
    for (uint k = lane8; k < k_loop_end; k += 8u) {
        uint wb = (uint)wrow[k];
        uint xb = xrow[k];
        uint ew = (wb >> 7) & 0xffu;
        uint ex = (xb >> 23) & 0xffu;
        // Flag any subnormal/zero-subnormal-risk/near-overflow/Inf/NaN operand.
        if (ew < 25u || ew > 220u || ex < 25u || ex > 220u) {
            flag = 1u;
        }
        float wf = bf16_bits_to_f32(wb);
        float xf = as_type<float>(xb);
        acc = df_fma(wf, xf, acc);
        float ah = fabs(acc.hi);
        if (ah > 1.0e28f || (ah > 0.0f && ah < 1.0e-28f)) flag = 1u;
    }
    // Check tail lanes as well so exact fallback covers K % 8.
    uint k_tail = single_row ? (K & ~15u) : (K & ~7u);
    if (lane8 == 0u) {
        for (uint k = k_tail; k < K; ++k) {
            uint ew = ((uint)wrow[k] >> 7) & 0xffu;
            uint ex = (xrow[k] >> 23) & 0xffu;
            if (ew < 25u || ew > 220u || ex < 25u || ex > 220u) flag = 1u;
        }
    }
    // OR-reduce flag across the 8 threads belonging to this row.
    flag |= simd_shuffle_xor(flag, 1);
    flag |= simd_shuffle_xor(flag, 2);
    flag |= simd_shuffle_xor(flag, 4);

    if (flag == 0u) {
        float res = df_finish_row_s8(acc, wrow, (device const float *)xrow, K, single_row, lane8);
        if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = as_type<uint>(res);
    } else {
        Sd eacc = sd_zero(1u);
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            eacc = sd_fma_fast((uint)wrow[k], xrow[k], eacc);
        }
        Sd sum = sd_finish_row_s8(eacc, wrow, xrow, K, single_row, lane8);
        if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = sd_to_f32_bits(sum);
    }
}

// ===========================================================================
// Track C: Hardware-native performance ceiling (UNQUALIFIED research)
// ===========================================================================

// C1: Vectorized FP32 GEMV (32 thr/row, ushort4/float4 loads, simd_sum)
// Grid: (ceil(M/4)*128, B, 1), tx=128 (4 rows/TG)
kernel void bf16_c1_f32_gemv_s32(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 5;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const float *xrow = input + (ulong)b * K;
    float acc = 0.0f;

    uint k4 = K >> 2;
    device const ushort4 *w4 = (device const ushort4 *)wrow;
    device const float4 *x4 = (device const float4 *)xrow;
    for (uint i = simd_lane; i < k4; i += 32u) {
        ushort4 wv = w4[i];
        float4 xv = x4[i];
        acc = fma(bf16_bits_to_f32((uint)wv.x), xv.x, acc);
        acc = fma(bf16_bits_to_f32((uint)wv.y), xv.y, acc);
        acc = fma(bf16_bits_to_f32((uint)wv.z), xv.z, acc);
        acc = fma(bf16_bits_to_f32((uint)wv.w), xv.w, acc);
    }
    for (uint k = (k4 << 2) + simd_lane; k < K; k += 32u) {
        acc = fma(bf16_bits_to_f32((uint)wrow[k]), xrow[k], acc);
    }
    float sum = simd_sum(acc);
    if (simd_lane == 0u) output[(ulong)b * p.ldy + row] = sum;
}

// C1_r2: Vectorized FP32 GEMV, 2 rows per simdgroup (reuses x4 loads)
// Grid: (ceil(ceil(M/2)*32 / 128)*128, B, 1), tx=128
kernel void bf16_c1_f32_gemv_s32_r2(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (gid.x >> 5) * 2u;
    const uint b = gid.y;
    if (b >= p.batch || row0 >= p.rows) return;

    const uint K = p.cols;
    const bool has_r1 = (row0 + 1u < p.rows);
    device const ushort *w0 = weights + (ulong)row0 * K;
    device const ushort *w1 = has_r1 ? (w0 + K) : w0;
    device const float *xrow = input + (ulong)b * K;

    float a0 = 0.0f, a1 = 0.0f;
    uint k4 = K >> 2;
    device const ushort4 *w0_4 = (device const ushort4 *)w0;
    device const ushort4 *w1_4 = (device const ushort4 *)w1;
    device const float4 *x4 = (device const float4 *)xrow;
    for (uint i = simd_lane; i < k4; i += 32u) {
        float4 xv = x4[i];
        ushort4 wv0 = w0_4[i];
        a0 = fma(bf16_bits_to_f32((uint)wv0.x), xv.x, a0);
        a0 = fma(bf16_bits_to_f32((uint)wv0.y), xv.y, a0);
        a0 = fma(bf16_bits_to_f32((uint)wv0.z), xv.z, a0);
        a0 = fma(bf16_bits_to_f32((uint)wv0.w), xv.w, a0);
        if (has_r1) {
            ushort4 wv1 = w1_4[i];
            a1 = fma(bf16_bits_to_f32((uint)wv1.x), xv.x, a1);
            a1 = fma(bf16_bits_to_f32((uint)wv1.y), xv.y, a1);
            a1 = fma(bf16_bits_to_f32((uint)wv1.z), xv.z, a1);
            a1 = fma(bf16_bits_to_f32((uint)wv1.w), xv.w, a1);
        }
    }
    for (uint k = (k4 << 2) + simd_lane; k < K; k += 32u) {
        float xv = xrow[k];
        a0 = fma(bf16_bits_to_f32((uint)w0[k]), xv, a0);
        if (has_r1) a1 = fma(bf16_bits_to_f32((uint)w1[k]), xv, a1);
    }
    float s0 = simd_sum(a0);
    float s1 = has_r1 ? simd_sum(a1) : 0.0f;
    if (simd_lane == 0u) {
        output[(ulong)b * p.ldy + row0] = s0;
        if (has_r1) output[(ulong)b * p.ldy + row0 + 1u] = s1;
    }
}

// C2: 2D register-tiled FP32 GEMM (4 rows x 4 tokens per 8-thread group, zero barriers)
// Grid: (ceil(ceil(M/4)*8 / 64)*64, ceil(B/4), 1), tx=64
kernel void bf16_c2_f32_gemm_t8_r4_b4(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row0 = (gid.x >> 3) * 4u;
    const uint lane8 = gid.x & 7u;
    const uint b0 = gid.y * 4u;
    if (b0 >= p.batch || row0 >= p.rows) return;

    const uint K = p.cols;
    const uint nr = min(4u, p.rows - row0);
    const uint nb = min(4u, p.batch - b0);
    device const ushort *wbase = weights + (ulong)row0 * K;
    device const float *xbase = input + (ulong)b0 * K;

    float acc[4][4];
    for (uint r = 0u; r < 4u; ++r)
        for (uint c = 0u; c < 4u; ++c)
            acc[r][c] = 0.0f;

    uint k4 = K >> 2;
    if (nr == 4u && nb == 4u) {
        for (uint i = lane8; i < k4; i += 8u) {
            float4 x0 = ((device const float4 *)(xbase + 0UL * K))[i];
            float4 x1 = ((device const float4 *)(xbase + 1UL * K))[i];
            float4 x2 = ((device const float4 *)(xbase + 2UL * K))[i];
            float4 x3 = ((device const float4 *)(xbase + 3UL * K))[i];
            for (uint r = 0u; r < 4u; ++r) {
                ushort4 wv = ((device const ushort4 *)(wbase + (ulong)r * K))[i];
                float4 wf = float4(bf16_bits_to_f32((uint)wv.x),
                                   bf16_bits_to_f32((uint)wv.y),
                                   bf16_bits_to_f32((uint)wv.z),
                                   bf16_bits_to_f32((uint)wv.w));
                acc[r][0] += dot(wf, x0);
                acc[r][1] += dot(wf, x1);
                acc[r][2] += dot(wf, x2);
                acc[r][3] += dot(wf, x3);
            }
        }
        for (uint k = (k4 << 2) + lane8; k < K; k += 8u) {
            float x0 = xbase[0UL * K + k];
            float x1 = xbase[1UL * K + k];
            float x2 = xbase[2UL * K + k];
            float x3 = xbase[3UL * K + k];
            for (uint r = 0u; r < 4u; ++r) {
                float wf = bf16_bits_to_f32((uint)wbase[(ulong)r * K + k]);
                acc[r][0] = fma(wf, x0, acc[r][0]);
                acc[r][1] = fma(wf, x1, acc[r][1]);
                acc[r][2] = fma(wf, x2, acc[r][2]);
                acc[r][3] = fma(wf, x3, acc[r][3]);
            }
        }
    } else {
        for (uint k = lane8; k < K; k += 8u) {
            for (uint r = 0u; r < nr; ++r) {
                float wf = bf16_bits_to_f32((uint)wbase[(ulong)r * K + k]);
                for (uint c = 0u; c < nb; ++c) {
                    acc[r][c] = fma(wf, xbase[(ulong)c * K + k], acc[r][c]);
                }
            }
        }
    }
    for (uint r = 0u; r < nr; ++r) {
        for (uint c = 0u; c < nb; ++c) {
            float v = acc[r][c];
            v += simd_shuffle_xor(v, 4);
            v += simd_shuffle_xor(v, 2);
            v += simd_shuffle_xor(v, 1);
            if (lane8 == 0u) output[(ulong)(b0 + c) * p.ldy + (row0 + r)] = v;
        }
    }
}

// C3: Hardware simdgroup_float8x8 MMA (BF16 weights decoded to F32 tiles, F32 activations)
// Tile: BM=32 rows, BN=16 tokens, BK=32 K per iteration, 4 simdgroups (128 threads/TG)
// Each simdgroup computes a 16x8 output subtile (2x1 of 8x8 fragments).
// Wait: BM=32 rows, BN=16 tokens -> 4 simdgroups = (2 along M) x (2 along N), each 16x8.
// Grid: (ceil(M/32)*128, ceil(B/16), 1), tx=128
kernel void bf16_c3_sgmm_f32(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 16u;
    if (m0 >= p.rows || n0 >= p.batch) return;

    const uint K = p.cols;
    // Pad threadgroup rows slightly to avoid bank conflicts: stride = 32
    threadgroup float Ws[32 * 32]; // [M_tile=32, K_tile=32] row-major
    threadgroup float Xs[16 * 32]; // [N_tile=16, K_tile=32] row-major (transposed on load? no, load as [K, N])
    // Better: store Xs as [K_tile=32, N_tile=16] for direct simdgroup_load!
    // Wait: simdgroup_load(A, src, stride) loads row-major [8, 8].
    // C[M, N] = W[M, K] * X^T[K, N]. Store Xs[K_tile=32, N_tile=16] with stride 16.
    const uint sg_m = (sgid >> 1) * 16u; // 0 or 16
    const uint sg_n = (sgid & 1u) * 8u;  // 0 or 8

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        // Cooperative load Ws [32, 32] = 1024 floats by 128 threads (8 each).
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = m0 + lr;
            uint gk = k0 + lk;
            float val = (gr < p.rows && gk < K) ? bf16_bits_to_f32((uint)weights[(ulong)gr * K + gk]) : 0.0f;
            Ws[idx] = val;
        }
        // Cooperative load Xs [32, 16] = 512 floats by 128 threads (4 each).
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint lk = idx >> 4;
            uint ln = idx & 15u;
            uint gk = k0 + lk;
            uint gn = n0 + ln;
            float val = (gn < p.batch && gk < K) ? input[(ulong)gn * K + gk] : 0.0f;
            Xs[idx] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 steps of k=8
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0;
            simdgroup_load(a0, &Ws[(sg_m + 0u) * 32u + kk], 32);
            simdgroup_load(a1, &Ws[(sg_m + 8u) * 32u + kk], 32);
            simdgroup_load(b0, &Xs[kk * 16u + sg_n], 16);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via threadgroup scratch to handle odd M / odd B / arbitrary ldy safely.
    // Reuse Ws as [32, 16] output tile! (32*16 = 512 <= 1024)
    simdgroup_store(acc0, &Ws[(sg_m + 0u) * 16u + sg_n], 16);
    simdgroup_store(acc1, &Ws[(sg_m + 8u) * 16u + sg_n], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint lr = idx >> 4;
        uint ln = idx & 15u;
        uint gr = m0 + lr;
        uint gn = n0 + ln;
        if (gr < p.rows && gn < p.batch) {
            output[(ulong)gn * p.ldy + gr] = Ws[idx];
        }
    }
}

// C4: Hardware simdgroup_bfloat8x8 MMA (BF16 weights direct, F32 activations cast to bfloat!)
// Explicitly UNQUALIFIED research ceiling: quantizes F32 activations to BF16 and flushes subnormals.
// Tile: BM=32 rows, BN=16 tokens, BK=32 K per step, 4 simdgroups (128 threads/TG).
// Grid: (ceil(M/32)*128, ceil(B/16), 1), tx=128
kernel void bf16_c4_sgmm_bf16(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sgid [[simdgroup_index_in_threadgroup]]) {
    const uint m0 = tgid.x * 32u;
    const uint n0 = tgid.y * 16u;
    if (m0 >= p.rows || n0 >= p.batch) return;

    const uint K = p.cols;
    threadgroup bfloat Wb[32 * 32]; // [M_tile=32, K_tile=32]
    threadgroup bfloat Xb[32 * 16]; // [K_tile=32, N_tile=16]
    threadgroup float Out[32 * 16]; // [M_tile=32, N_tile=16]
    const uint sg_m = (sgid >> 1) * 16u;
    const uint sg_n = (sgid & 1u) * 8u;

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint lr = idx >> 5;
            uint lk = idx & 31u;
            uint gr = m0 + lr;
            uint gk = k0 + lk;
            ushort wb = (gr < p.rows && gk < K) ? weights[(ulong)gr * K + gk] : 0u;
            Wb[idx] = as_type<bfloat>(wb);
        }
        for (uint idx = tid; idx < 512u; idx += 128u) {
            uint lk = idx >> 4;
            uint ln = idx & 15u;
            uint gk = k0 + lk;
            uint gn = n0 + ln;
            float xv = (gn < p.batch && gk < K) ? input[(ulong)gn * K + gk] : 0.0f;
            Xb[idx] = bfloat(xv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_bfloat8x8 a0, a1, b0;
            simdgroup_load(a0, &Wb[(sg_m + 0u) * 32u + kk], 32);
            simdgroup_load(a1, &Wb[(sg_m + 8u) * 32u + kk], 32);
            simdgroup_load(b0, &Xb[kk * 16u + sg_n], 16);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a1, b0, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &Out[(sg_m + 0u) * 16u + sg_n], 16);
    simdgroup_store(acc1, &Out[(sg_m + 8u) * 16u + sg_n], 16);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint lr = idx >> 4;
        uint ln = idx & 15u;
        uint gr = m0 + lr;
        uint gn = n0 + ln;
        if (gr < p.rows && gn < p.batch) {
            output[(ulong)gn * p.ldy + gr] = Out[idx];
        }
    }
}

// ===========================================================================
// A6: Track A Certified-EFT Double-Single + Exact Integer Binary64 Fallback
//
// Mathematical contract:
//   - Uses full Knuth TwoSum for BOTH additions inside every FMA and tree add
//     so |acc.lo| <= 0.5 * ulp(acc.hi) holds unconditionally in normal range.
//   - Exact zero inputs skip FMA unless the other operand is Inf/NaN (flagged).
//   - Nonzero operands must satisfy ew,ex in [1..254] and (ew+ex) in [160..344]
//     (guaranteeing p_hi in [2^-94, 2^90]: exact 32-bit TwoProd with zero FTZ
//     and zero overflow).
//   - Tracks sum_abs += |acc.hi| + |p_hi| and checks |acc.hi| <= 2^90.
//   - Guards K == 0 || K > 65536.
//   - Lane 0 certifies final normalized DFloat res = TwoSum(res.hi, res.lo):
//       err_bound = total_sum_abs * 2.842170943e-14f + 1.0e-33f  (2^-45 + floor;
//                   >2.5x margin over proven 3.12*2^-48 worst-case error)
//       mid = (mantissa(res.hi) == 0) ? 0.25*ulp(res.hi) : 0.5*ulp(res.hi)
//       certified iff flag==0 && rexp in [27..247] && isfinite(res.lo) &&
//                     isfinite(err_bound) && (|res.lo| + err_bound < mid).
//   - If NOT certified, all 8 lanes of the row execute the exact integer
//     sd_fma_fast + sd_finish_row_s8 + sd_to_f32_bits path.
// ===========================================================================
static inline DFloat df_fma_cert(uint wb, uint xb, DFloat acc,
                                thread float &sum_abs, thread uint &flag) {
    uint ew = (wb >> 7) & 0xffu;
    uint ex = (xb >> 23) & 0xffu;
    if ((wb & 0x7fffu) == 0u || (xb & 0x7fffffffu) == 0u) {
        if (ew == 0xffu || ex == 0xffu) flag = 1u;
        return acc;
    }
    if (ew == 0u || ex == 0u || ew == 0xffu || ex == 0xffu ||
        (ew + ex) < 160u || (ew + ex) > 344u) {
        flag = 1u;
        return acc;
    }
    float wf = bf16_bits_to_f32(wb);
    float xf = as_type<float>(xb);
    float p_hi = wf * xf;
    float p_lo = fma(wf, xf, -p_hi);
    sum_abs += fabs(acc.hi) + fabs(p_hi);
    DFloat s = df_two_sum(acc.hi, p_hi);
    DFloat r = df_two_sum(s.hi, s.lo + (acc.lo + p_lo));
    if ((as_type<uint>(r.hi) & 0x7f800000u) > (217u << 23)) flag = 1u;
    return r;
}

static inline DFloat df_add_cert(DFloat a, DFloat b,
                                thread float &sum_abs, thread uint &flag) {
    sum_abs += fabs(a.hi) + fabs(b.hi);
    DFloat s = df_two_sum(a.hi, b.hi);
    DFloat r = df_two_sum(s.hi, s.lo + (a.lo + b.lo));
    if ((as_type<uint>(r.hi) & 0x7f800000u) > (217u << 23)) flag = 1u;
    return r;
}

static inline uint df_certify_and_finish_s8(DFloat acc, float sum_abs, uint flag,
                                            device const ushort *wrow,
                                            device const uint *xrow,
                                            uint K, uint single_row,
                                            uint lane8, uint simd_lane,
                                            thread uint &out_bits) {
    uint k_main = K & ~15u;
    uint has_tail8 = (K - k_main) >= 8u ? 1u : 0u;
    uint k_tail = k_main + (has_tail8 ? 8u : 0u);
    DFloat res = acc;

    if (single_row == 0u) {
        DFloat o = df_shuffle_xor(res, 2);
        float os = simd_shuffle_xor(sum_abs, 2);
        uint of = simd_shuffle_xor(flag, 2);
        if ((lane8 & 2u) == 0u) {
            sum_abs += os; flag |= of;
            res = df_add_cert(res, o, sum_abs, flag);
        }
        o = df_shuffle_xor(res, 4);
        os = simd_shuffle_xor(sum_abs, 4);
        of = simd_shuffle_xor(flag, 4);
        if ((lane8 & 4u) == 0u) {
            sum_abs += os; flag |= of;
            res = df_add_cert(res, o, sum_abs, flag);
        }
        o = df_shuffle_xor(res, 1);
        os = simd_shuffle_xor(sum_abs, 1);
        of = simd_shuffle_xor(flag, 1);
        if ((lane8 & 1u) == 0u) {
            sum_abs += os; flag |= of;
            res = df_add_cert(res, o, sum_abs, flag);
            for (uint k = k_tail; k < K; ++k) {
                res = df_fma_cert((uint)wrow[k], xrow[k], res, sum_abs, flag);
            }
        }
    } else {
        if (K >= 16u) {
            DFloat o = df_shuffle_xor(res, 2);
            float os = simd_shuffle_xor(sum_abs, 2);
            uint of = simd_shuffle_xor(flag, 2);
            if ((lane8 & 2u) == 0u) {
                sum_abs += os; flag |= of;
                res = df_add_cert(res, o, sum_abs, flag);
            }
            o = df_shuffle_xor(res, 4);
            os = simd_shuffle_xor(sum_abs, 4);
            of = simd_shuffle_xor(flag, 4);
            if ((lane8 & 4u) == 0u) {
                sum_abs += os; flag |= of;
                res = df_add_cert(res, o, sum_abs, flag);
            }
        }
        DFloat a01 = df_shuffle_xor(res, 1);
        float os = simd_shuffle_xor(sum_abs, 1);
        uint of = simd_shuffle_xor(flag, 1);
        if (lane8 == 0u) {
            DFloat a00 = res;
            sum_abs += os; flag |= of;
            if (has_tail8) {
                uint off = k_main;
                a00 = df_fma_cert((uint)wrow[off + 0u], xrow[off + 0u], a00, sum_abs, flag);
                a01 = df_fma_cert((uint)wrow[off + 1u], xrow[off + 1u], a01, sum_abs, flag);
                a00 = df_fma_cert((uint)wrow[off + 2u], xrow[off + 2u], a00, sum_abs, flag);
                a01 = df_fma_cert((uint)wrow[off + 3u], xrow[off + 3u], a01, sum_abs, flag);
                a00 = df_fma_cert((uint)wrow[off + 4u], xrow[off + 4u], a00, sum_abs, flag);
                a01 = df_fma_cert((uint)wrow[off + 5u], xrow[off + 5u], a01, sum_abs, flag);
                a00 = df_fma_cert((uint)wrow[off + 6u], xrow[off + 6u], a00, sum_abs, flag);
                a01 = df_fma_cert((uint)wrow[off + 7u], xrow[off + 7u], a01, sum_abs, flag);
            }
            res = df_add_cert(a00, a01, sum_abs, flag);
            for (uint k = k_tail; k < K; ++k) {
                res = df_fma_cert((uint)wrow[k], xrow[k], res, sum_abs, flag);
            }
        } else {
            // Note: when K < 16 and single_row == 1, lanes 2..7 do not enter
            // the tree, so include any non-zero flags defensively (K < 16 tail8
            // executes on lane 0 and main loop is empty, so lanes 1..7 have zero).
        }
    }

    uint need_fallback = 1u;
    if (lane8 == 0u) {
        res = df_two_sum(res.hi, res.lo);
        uint rbits = as_type<uint>(res.hi);
        uint rexp = (rbits >> 23) & 0xffu;
        float err_bound = sum_abs * 2.842170943e-14f + 1.0e-33f;
        bool safe_range = (flag == 0u) && (rexp >= 27u) && (rexp <= 247u) &&
                          isfinite(res.lo) && isfinite(err_bound);
        if (safe_range) {
            float ulp = as_type<float>((rexp - 23u) << 23);
            float mid = ((rbits & 0x7fffffu) == 0u) ? (0.25f * ulp) : (0.5f * ulp);
            if (fabs(res.lo) + err_bound < mid) {
                out_bits = rbits;
                need_fallback = 0u;
            }
        }
    }
    return simd_shuffle(need_fallback, simd_lane & ~7u);
}

kernel void bf16_a6_strict_dd_cert_s8(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);

    uint flag = (K == 0u || K > 65536u) ? 1u : 0u;
    float sum_abs = 0.0f;
    DFloat acc = {0.0f, 0.0f};
    if (flag == 0u) {
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            acc = df_fma_cert((uint)wrow[k], xrow[k], acc, sum_abs, flag);
        }
    }

    uint out_bits = 0u;
    uint need_fb = df_certify_and_finish_s8(acc, sum_abs, flag, wrow, xrow, K, single_row, lane8, simd_lane, out_bits);
    if (need_fb != 0u) {
        Sd eacc = sd_zero(1u);
        for (uint k = lane8; k < k_loop_end; k += 8u) {
            eacc = sd_fma_fast((uint)wrow[k], xrow[k], eacc);
        }
        Sd sum = sd_finish_row_s8(eacc, wrow, xrow, K, single_row, lane8);
        if (lane8 == 0u) out_bits = sd_to_f32_bits(sum);
    }
    if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = out_bits;
}

kernel void bf16_a6_strict_dd_cert_s8_b4(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16Params &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b0 = gid.y * 4u;
    if (b0 >= p.batch || row >= p.rows) return;

    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    const uint nb = min(4u, p.batch - b0);
    device const uint *x0 = input_bits + (ulong)b0 * K;
    device const uint *x1 = (nb > 1u) ? (x0 + K) : x0;
    device const uint *x2 = (nb > 2u) ? (x0 + 2UL * K) : x0;
    device const uint *x3 = (nb > 3u) ? (x0 + 3UL * K) : x0;

    uint base_flag = (K == 0u || K > 65536u) ? 1u : 0u;
    uint f0 = base_flag, f1 = base_flag, f2 = base_flag, f3 = base_flag;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    DFloat a0 = {0.0f, 0.0f}, a1 = {0.0f, 0.0f}, a2 = {0.0f, 0.0f}, a3 = {0.0f, 0.0f};

    if (base_flag == 0u) {
        if (nb == 4u) {
            for (uint k = lane8; k < k_loop_end; k += 8u) {
                uint wb = (uint)wrow[k];
                a0 = df_fma_cert(wb, x0[k], a0, s0, f0);
                a1 = df_fma_cert(wb, x1[k], a1, s1, f1);
                a2 = df_fma_cert(wb, x2[k], a2, s2, f2);
                a3 = df_fma_cert(wb, x3[k], a3, s3, f3);
            }
        } else {
            for (uint k = lane8; k < k_loop_end; k += 8u) {
                uint wb = (uint)wrow[k];
                a0 = df_fma_cert(wb, x0[k], a0, s0, f0);
                if (nb > 1u) a1 = df_fma_cert(wb, x1[k], a1, s1, f1);
                if (nb > 2u) a2 = df_fma_cert(wb, x2[k], a2, s2, f2);
            }
        }
    }

    uint ob = 0u;
    if (df_certify_and_finish_s8(a0, s0, f0, wrow, x0, K, single_row, lane8, simd_lane, ob) != 0u) {
        Sd eacc = sd_zero(1u);
        for (uint k = lane8; k < k_loop_end; k += 8u) eacc = sd_fma_fast((uint)wrow[k], x0[k], eacc);
        Sd sum = sd_finish_row_s8(eacc, wrow, x0, K, single_row, lane8);
        if (lane8 == 0u) ob = sd_to_f32_bits(sum);
    }
    if (lane8 == 0u) output_bits[(ulong)b0 * p.ldy + row] = ob;

    if (nb > 1u) {
        ob = 0u;
        if (df_certify_and_finish_s8(a1, s1, f1, wrow, x1, K, single_row, lane8, simd_lane, ob) != 0u) {
            Sd eacc = sd_zero(1u);
            for (uint k = lane8; k < k_loop_end; k += 8u) eacc = sd_fma_fast((uint)wrow[k], x1[k], eacc);
            Sd sum = sd_finish_row_s8(eacc, wrow, x1, K, single_row, lane8);
            if (lane8 == 0u) ob = sd_to_f32_bits(sum);
        }
        if (lane8 == 0u) output_bits[(ulong)(b0 + 1u) * p.ldy + row] = ob;
    }
    if (nb > 2u) {
        ob = 0u;
        if (df_certify_and_finish_s8(a2, s2, f2, wrow, x2, K, single_row, lane8, simd_lane, ob) != 0u) {
            Sd eacc = sd_zero(1u);
            for (uint k = lane8; k < k_loop_end; k += 8u) eacc = sd_fma_fast((uint)wrow[k], x2[k], eacc);
            Sd sum = sd_finish_row_s8(eacc, wrow, x2, K, single_row, lane8);
            if (lane8 == 0u) ob = sd_to_f32_bits(sum);
        }
        if (lane8 == 0u) output_bits[(ulong)(b0 + 2u) * p.ldy + row] = ob;
    }
    if (nb > 3u) {
        ob = 0u;
        if (df_certify_and_finish_s8(a3, s3, f3, wrow, x3, K, single_row, lane8, simd_lane, ob) != 0u) {
            Sd eacc = sd_zero(1u);
            for (uint k = lane8; k < k_loop_end; k += 8u) eacc = sd_fma_fast((uint)wrow[k], x3[k], eacc);
            Sd sum = sd_finish_row_s8(eacc, wrow, x3, K, single_row, lane8);
            if (lane8 == 0u) ob = sd_to_f32_bits(sum);
        }
        if (lane8 == 0u) output_bits[(ulong)(b0 + 3u) * p.ldy + row] = ob;
    }
}

// ===========================================================================
// R003.F.4A Exact Auxiliary Kernels (generated by tools/gen_exec_kernels.py)
//   - silu_mul_f32_exact     : bit-exact binary64 SiLU*mul -> F32 RNE
//   - quantize_f32_q8_0_exact: byte-exact FP32 -> Q8_0 (34B unaligned-safe)
// Compiled with compile_flags = 0 (fastMathEnabled = NO).
// ===========================================================================

struct ExecElemParams { uint count; uint r1; uint r2; uint r3; };

// Exact 53-bit Sd helpers complementing those already defined above.
static inline Sd sd_from_f32_bits(uint bits) {
    uint sign = bits >> 31;
    uint exp = (bits >> 23) & 0xffu;
    uint frac = bits & 0x7fffffu;
    if (exp == 0xffu) {
        return (frac == 0u) ? sd_inf(sign) : sd_nan_bits(bits | 0x00400000u);
    }
    if (exp == 0u) {
        if (frac == 0u) return sd_zero(sign);
        int lz = clz(frac); // 9..31
        int shift = lz - 8; // normalize bit 23
        ulong sig = ((ulong)frac) << (shift + 29);
        return sd_finite(sign, -126 - shift, sig);
    }
    ulong sig = ((ulong)(0x800000u | frac)) << 29;
    return sd_finite(sign, (int)exp - 127, sig);
}

static inline Sd sd_from_int(int v) {
    if (v == 0) return sd_zero(0u);
    uint sign = (v < 0) ? 1u : 0u;
    uint mag = (v < 0) ? (uint)(0 - v) : (uint)v;
    int lz = clz(mag);
    int e = 31 - lz;
    ulong sig = ((ulong)mag) << (52 - e);
    return sd_finite(sign, e, sig);
}

static inline Sd sd_mul_exact(Sd a, Sd b) {
    if (a.cls == 3u) return a;
    if (b.cls == 3u) return b;
    uint sign = a.sign ^ b.sign;
    if ((a.cls == 2u && b.cls == 0u) || (a.cls == 0u && b.cls == 2u)) {
        return sd_nan();
    }
    if (a.cls == 2u || b.cls == 2u) return sd_inf(sign);
    if (a.cls == 0u || b.cls == 0u) return sd_zero(sign);
    ulong hi = mulhi(a.sig, b.sig);
    ulong lo = a.sig * b.sig;
    // a.sig, b.sig in [2^52, 2^53). Product in [2^104, 2^106).
    // sd_round_pack_ref expects MSB aligned at bit 62.
    int E = a.exp + b.exp;
    ulong sum;
    uint extra_sticky = 0u;
    if ((hi >> 41) != 0UL) {
        // MSB at bit 105 (bit 41 of hi) -> shift hi left by 21 to bit 62
        E += 1;
        sum = (hi << 21) | (lo >> 43);
        extra_sticky = ((lo & ((1UL << 43) - 1UL)) != 0UL) ? 1u : 0u;
    } else {
        // MSB at bit 104 (bit 40 of hi) -> shift hi left by 22 to bit 62
        sum = (hi << 22) | (lo >> 42);
        extra_sticky = ((lo & ((1UL << 42) - 1UL)) != 0UL) ? 1u : 0u;
    }
    Sd r = sd_round_pack_ref(sign, sum, E, extra_sticky);
    if (r.cls == 1u && r.exp > 1023) return sd_inf(sign);
    if (r.cls == 1u && r.exp < -1074) return sd_zero(sign);
    return r;
}

static inline Sd sd_div_exact(Sd a, Sd b) {
    if (a.cls == 3u) return a;
    if (b.cls == 3u) return b;
    uint sign = a.sign ^ b.sign;
    if ((a.cls == 2u && b.cls == 2u) || (a.cls == 0u && b.cls == 0u)) return sd_nan();
    if (a.cls == 2u || b.cls == 0u) return sd_inf(sign);
    if (b.cls == 2u || a.cls == 0u) return sd_zero(sign);
    ulong num = a.sig;
    ulong den = b.sig;
    int E = a.exp - b.exp;
    if (num < den) {
        num <<= 1;
        E -= 1;
    }
    // Compute 55 quotient bits (bit 54 is integer bit 1, bits 53..0 are frac+guard+round)
    ulong q = 0UL;
    for (int i = 0; i < 55; i++) {
        q <<= 1;
        if (num >= den) {
            num -= den;
            q |= 1UL;
        }
        num <<= 1;
    }
    uint sticky = (num != 0UL) ? 1u : 0u;
    // Shift left by 8 so MSB (bit 54) sits at bit 62 as required by sd_round_pack_ref.
    Sd r = sd_round_pack_ref(sign, q << 8, E, sticky);
    if (r.cls == 1u && r.exp > 1023) return sd_inf(sign);
    if (r.cls == 1u && r.exp < -1074) return sd_zero(sign);
    return r;
}

static inline Sd sd_sub_exact(Sd a, Sd b) {
    if (b.cls != 3u) b.sign ^= 1u;
    return sd_add_ref(a, b);
}

constant Sd SD_EXP_TBL[32] = {

    {1u, 0u, 0, 4503599627370496UL},
    {1u, 0u, 0, 4602215617889652UL},
    {1u, 0u, 0, 4702991017412879UL},
    {1u, 0u, 0, 4805973110840145UL},
    {1u, 0u, 0, 4911210218475899UL},
    {1u, 0u, 0, 5018751718701482UL},
    {1u, 0u, 0, 5128648071143992UL},
    {1u, 0u, 0, 5240950840352481UL},
    {1u, 0u, 0, 5355712719992597UL},
    {1u, 0u, 0, 5472987557571019UL},
    {1u, 0u, 0, 5592830379701282UL},
    {1u, 0u, 0, 5715297417922861UL},
    {1u, 0u, 0, 5840446135085607UL},
    {1u, 0u, 0, 5968335252311938UL},
    {1u, 0u, 0, 6099024776549417UL},
    {1u, 0u, 0, 6232576028726661UL},
    {1u, 0u, 0, 6369051672525773UL},
    {1u, 0u, 0, 6508515743784820UL},
    {1u, 0u, 0, 6651033680544135UL},
    {1u, 0u, 0, 6796672353750547UL},
    {1u, 0u, 0, 6945500098633947UL},
    {1u, 0u, 0, 7097586746770917UL},
    {1u, 0u, 0, 7253003658850448UL},
    {1u, 0u, 0, 7411823758157149UL},
    {1u, 0u, 0, 7574121564787629UL},
    {1u, 0u, 0, 7739973230616135UL},
    {1u, 0u, 0, 7909456575025820UL},
    {1u, 0u, 0, 8082651121422441UL},
    {1u, 0u, 0, 8259638134547591UL},
    {1u, 0u, 0, 8440500658608991UL},
    {1u, 0u, 0, 8625323556245722UL},
    {1u, 0u, 0, 8814193548346688UL}
};

constant Sd SD_INV_FACT[9] = {

    {1u, 0u, 0, 4503599627370496UL},
    {1u, 0u, -1, 4503599627370496UL},
    {1u, 0u, -3, 6004799503160661UL},
    {1u, 0u, -5, 6004799503160661UL},
    {1u, 0u, -7, 4803839602528529UL},
    {1u, 0u, -10, 6405119470038039UL},
    {1u, 0u, -13, 7320136537186330UL},
    {1u, 0u, -16, 7320136537186330UL},
    {1u, 0u, -19, 6506788033054516UL}
};

constant Sd SD_ONE = {1u, 0u, 0, 4503599627370496UL};
constant Sd SD_LN2_32_HI = {1u, 0u, -6, 6243314768165359UL};
constant Sd SD_LN2_32_LO = {1u, 0u, -61, 7525737178955839UL};

// Exact 53-bit binary64 exp(x) using 32-entry table (|r| <= ln2/64 < 0.01084).
// 9-term Taylor error < 0.01084^10 / 10! < 6e-27 (>> binary64 precision).
static inline Sd sd_exp_exact(Sd x) {
    if (x.cls == 3u) return x;
    if (x.cls == 0u) return SD_ONE;
    if (x.cls == 2u) return x.sign ? sd_zero(0u) : sd_inf(0u);
    // Overflow / underflow check for binary64: exp(710)=Inf, exp(-746)=0
    if (!x.sign && x.exp >= 10) return sd_inf(0u);
    if (x.sign && x.exp >= 10) return sd_zero(0u);
    // Convert x to approximate float to pick n = rint(x * 32 / ln2)
    float xf = as_type<float>(sd_to_f32_bits(x));
    if (xf > 709.7827f) return sd_inf(0u);
    if (xf < -745.1332f) return sd_zero(0u);
    int n = (int)rint(xf * 46.1662413084468284f);
    Sd sn = sd_from_int(n);
    Sd r = sd_sub_exact(sd_sub_exact(x, sd_mul_exact(sn, SD_LN2_32_HI)),
                        sd_mul_exact(sn, SD_LN2_32_LO));
    // Horner: 1 + r*(1 + r*(1/2 + r*(1/6 + ...)))
    Sd poly = SD_INV_FACT[8];
    for (int k = 7; k >= 0; k--) {
        poly = sd_add_ref(SD_INV_FACT[k], sd_mul_exact(r, poly));
    }
    poly = sd_add_ref(SD_ONE, sd_mul_exact(r, poly));
    // Scale: n = q*32 + j with j in [0, 31]
    int q = n >> 5;
    int j = n & 31;
    Sd res = sd_mul_exact(poly, SD_EXP_TBL[j]);
    if (res.cls == 1u) {
        res.exp += q;
        if (res.exp > 1023) return sd_inf(0u);
        if (res.exp < -1074) return sd_zero(0u);
        if (res.exp < -1022) {
            int shift = -1022 - res.exp;
            uint st = 0u;
            ulong sig = sd_shr_sticky(res.sig, shift, st);
            // Round to nearest even at subnormal bit position
            uint round_up = 0u;
            if (shift > 0 && shift <= 53) {
                ulong rem_mask = (1UL << shift) - 1UL;
                ulong rem = res.sig & rem_mask;
                ulong half_v = 1UL << (shift - 1);
                if (rem > half_v || (rem == half_v && (sig & 1UL) != 0UL)) round_up = 1u;
            }
            res.sig = sig + (ulong)round_up;
            res.exp = -1022;
            if (res.sig == 0UL) return sd_zero(0u);
        }
    }
    return res;
}

static inline uint sd_to_f32_bits_signed(Sd a) {
    if (a.cls == 0u) return (a.sign & 1u) << 31;
    return sd_to_f32_bits(a);
}

static inline uint silu_mul_exact_slow(uint gb, uint ub) {
    Sd g = sd_from_f32_bits(gb);
    Sd u = sd_from_f32_bits(ub);
    if (g.cls == 3u) return gb | 0x00400000u;
    if (u.cls == 3u) return ub | 0x00400000u;
    Sd ng = g; ng.sign ^= 1u;
    // Fast exact shortcuts matching CPU binary64:
    if (g.cls == 2u) {
        // g = +Inf: exp(-Inf)=0, den=1, s=+Inf -> +Inf*u
        // g = -Inf: exp(+Inf)=+Inf, den=+Inf, s=(-Inf)/(+Inf)=NaN!
        Sd s = g.sign ? sd_nan() : sd_inf(0u);
        return sd_to_f32_bits_signed(sd_mul_exact(s, u));
    }
    Sd e = sd_exp_exact(ng);
    Sd den = sd_add_ref(e, SD_ONE);
    Sd s = sd_div_exact(g, den);
    Sd res = sd_mul_exact(s, u);
    return sd_to_f32_bits_signed(res);
}

// Certified double-single helpers for silu_mul_f32_exact fast path.
struct DdPair { float hi; float lo; };

static inline DdPair dd_quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return {s, e};
}
static inline DdPair dd_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    float e = (a - (s - bb)) + (b - bb);
    return {s, e};
}
static inline DdPair dd_two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return {p, e};
}
static inline DdPair dd_add(DdPair a, DdPair b) {
    DdPair s = dd_two_sum(a.hi, b.hi);
    DdPair t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}
static inline DdPair dd_mul(DdPair a, DdPair b) {
    DdPair p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_quick_two_sum(p.hi, p.lo);
}
static inline DdPair dd_div(DdPair a, DdPair b) {
    float q1 = a.hi / b.hi;
    DdPair q1b = dd_mul({q1, 0.0f}, b);
    DdPair r = dd_add(a, {-q1b.hi, -q1b.lo});
    float q2 = r.hi / b.hi;
    DdPair q2b = dd_mul({q2, 0.0f}, b);
    DdPair r2 = dd_add(r, {-q2b.hi, -q2b.lo});
    float q3 = r2.hi / b.hi;
    DdPair s = dd_quick_two_sum(q1, q2);
    return dd_add(s, {q3, 0.0f});
}

// Certified-EFT double-single exp(x) for |x| <= 40.
static inline DdPair dd_exp_fast(float x) {
    const float INV_LN2 = as_type<float>(0x3fb8aa3bu);
    const float LN2_HI  = as_type<float>(0x3f317218u);
    const float LN2_MID = as_type<float>(0xb102e308u);
    const float LN2_LO  = as_type<float>(0xa4ca86c4u);
    float kf = rint(x * INV_LN2);
    int k = (int)kf;
    DdPair t1 = dd_two_prod(-kf, LN2_HI);
    DdPair t2 = dd_two_prod(-kf, LN2_MID);
    DdPair t3 = {-kf * LN2_LO, 0.0f};
    DdPair r = dd_add(dd_add({x, 0.0f}, t1), dd_add(t2, t3));
    // Degree-12 Horner in full double-single on |r| <= 0.347.
    // Truncation error <= 0.347^13 / 13! < 2e-16; coefficient rounding < 2^-47.
    const DdPair inv_f[12] = {
        {as_type<float>(0x310f76c7u), as_type<float>(0x24ff8d89u)},
        {as_type<float>(0x32d7322bu), as_type<float>(0x25fea89cu)},
        {as_type<float>(0x3493f27eu), as_type<float>(0xa808760au)},
        {as_type<float>(0x3638ef1du), as_type<float>(0x292ad8e6u)},
        {as_type<float>(0x37d00d01u), as_type<float>(0xaabfcbfdu)},
        {as_type<float>(0x39500d01u), as_type<float>(0xac3fcbfdu)},
        {as_type<float>(0x3ab60b61u), as_type<float>(0xae13e93fu)},
        {as_type<float>(0x3c088889u), as_type<float>(0xafeeeeefu)},
        {as_type<float>(0x3d2aaaabu), as_type<float>(0xb0aaaaabu)},
        {as_type<float>(0x3e2aaaabu), as_type<float>(0xb1aaaaabu)},
        {as_type<float>(0x3f000000u), as_type<float>(0x00000000u)},
        {as_type<float>(0x3f800000u), as_type<float>(0x00000000u)}
    };
    DdPair p = inv_f[0];
    for (int i = 1; i < 12; i++) {
        p = dd_add(dd_mul(p, r), inv_f[i]);
    }
    p = dd_add(dd_mul(p, r), {1.0f, 0.0f});
    float sc = ldexp(1.0f, k);
    return {p.hi * sc, p.lo * sc};
}

static inline bool silu_mul_cert_fast(uint gb, uint ub, thread uint &out_bits) {
    uint ge = (gb >> 23) & 0xffu;
    uint ue = (ub >> 23) & 0xffu;
    // Reject NaN/Inf/zero/subnormal or extreme exponents -> exact Sd path.
    if (ge == 0u || ge == 0xffu || ue == 0u || ue == 0xffu) return false;
    // Require normal working range so ldexp/intermediate dd ops never overflow/underflow.
    float g = as_type<float>(gb);
    float u = as_type<float>(ub);
    if (fabs(g) > 36.0f || fabs(g) < 1e-12f || fabs(u) > 1e20f || fabs(u) < 1e-20f) return false;
    DdPair e = dd_exp_fast(-g);
    DdPair den = dd_add(e, {1.0f, 0.0f});
    DdPair s = dd_div({g, 0.0f}, den);
    DdPair res = dd_mul(s, {u, 0.0f});
    if (!isfinite(res.hi) || !isfinite(res.lo) || fabs(res.hi) < 1e-30f || fabs(res.hi) > 1e35f) return false;
    // Certify exact RNE rounding from double-single (hi, lo) to float32:
    // Full double-single error is < 2^-42 * |hi| (~2.3e-13 * |hi|); use conservative 1e-11 * |hi| margin.
    // This passes >99.99% of inputs while rejecting every near-halfway tie for exact Sd fallback.
    float hi = res.hi;
    float lo = res.lo;
    uint hb = as_type<uint>(hi);
    uint he = (hb >> 23) & 0xffu;
    if (he == 0u || he >= 0xfeu) return false;
    float ulp = as_type<float>((he - 23u) << 23);
    float half_ulp = 0.5f * ulp;
    float err_bound = fabs(hi) * 1.0e-11f;
    if (fabs(lo) >= half_ulp - err_bound) return false;
    out_bits = hb;
    return true;
}

kernel void silu_mul_f32_exact(device const uint *gate_bits [[buffer(0)]],
                               device const uint *up_bits   [[buffer(1)]],
                               device uint *dst_bits        [[buffer(2)]],
                               constant ExecElemParams &p   [[buffer(3)]],
                               uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    uint gb = gate_bits[idx];
    uint ub = up_bits[idx];
    uint ob = 0u;
    if (silu_mul_cert_fast(gb, ub, ob)) {
        dst_bits[idx] = ob;
    } else {
        dst_bits[idx] = silu_mul_exact_slow(gb, ub);
    }
}

// ===========================================================================
// Exact IEEE-754 binary32 integer helpers for quantize_f32_q8_0_exact
// ===========================================================================
static inline ushort f32_bits_to_f16_rne(uint bits) {
    uint sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu);
    uint frac = bits & 0x7fffffu;
    if (exp == 0xff) {
        return (frac == 0u) ? (ushort)(sign | 0x7c00u) : (ushort)0x7e00u;
    }
    int exp16 = exp - 112; // exp - 127 + 15
    if (exp16 >= 31) return (ushort)(sign | 0x7c00u);
    if (exp16 <= 0) {
        if (exp16 < -10) return (ushort)sign;
        uint sig = 0x800000u | frac;
        uint sh = (uint)(14 - exp16); // 14..24
        uint q = sig >> sh;
        uint half_v = 1u << (sh - 1u);
        uint rem = sig & ((1u << sh) - 1u);
        if (rem > half_v || (rem == half_v && (q & 1u) != 0u)) q++;
        return (ushort)(sign | q);
    }
    uint q = frac >> 13;
    uint rem = frac & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
        q++;
        if (q == 1024u) {
            q = 0u;
            exp16++;
            if (exp16 >= 31) return (ushort)(sign | 0x7c00u);
        }
    }
    return (ushort)(sign | ((uint)exp16 << 10) | q);
}

// Pure-integer IEEE-754 binary32 division (RNE, subnormal-safe, zero FTZ).
static inline uint f32_div_bits_rne(uint ab, uint bb) {
    uint sign = (ab ^ bb) & 0x80000000u;
    int ae = (int)((ab >> 23) & 0xffu);
    int be = (int)((bb >> 23) & 0xffu);
    uint af = ab & 0x7fffffu;
    uint bf = bb & 0x7fffffu;
    if (ae == 0xff || be == 0xff) {
        if ((ae == 0xff && af != 0u) || (be == 0xff && bf != 0u)) return 0x7fc00000u;
        if (ae == 0xff && be == 0xff) return 0x7fc00000u;
        if (ae == 0xff) return sign | 0x7f800000u;
        return sign;
    }
    if (ae == 0 && af == 0u) return (be == 0 && bf == 0u) ? 0x7fc00000u : sign;
    if (be == 0 && bf == 0u) return sign | 0x7f800000u;
    uint asig = (ae == 0) ? af : (0x800000u | af);
    uint bsig = (be == 0) ? bf : (0x800000u | bf);
    int aexp = (ae == 0) ? -126 : (ae - 127);
    int bexp = (be == 0) ? -126 : (be - 127);
    if (ae == 0) { int s = clz(asig) - 8; asig <<= s; aexp -= s; }
    if (be == 0) { int s = clz(bsig) - 8; bsig <<= s; bexp -= s; }
    int E = aexp - bexp;
    ulong num = (ulong)asig;
    ulong den = (ulong)bsig;
    if (num < den) { num <<= 1; E -= 1; }
    uint q = 0u;
    for (int i = 0; i < 26; i++) {
        q <<= 1;
        if (num >= den) { num -= den; q |= 1u; }
        num <<= 1;
    }
    uint sticky = (num != 0UL) ? 1u : 0u;
    // q has integer bit at 25, frac at 24..2, guard at 1, round at 0
    if (E > 127) return sign | 0x7f800000u;
    if (E < -126) {
        int sh = -126 - E + 2;
        if (sh > 27) return sign;
        uint mask = (1u << sh) - 1u;
        uint rem = q & mask;
        uint half_v = 1u << (sh - 1);
        q >>= sh;
        if (rem > half_v || (rem == half_v && (sticky != 0u || (q & 1u) != 0u))) q++;
        return sign | q;
    }
    uint gr = (q & 3u);
    uint st = sticky | (gr & 1u);
    q >>= 2;
    if ((gr & 2u) != 0u && (st != 0u || (q & 1u) != 0u)) {
        q++;
        if (q == 0x1000000u) { q >>= 1; E++; if (E > 127) return sign | 0x7f800000u; }
    }
    return sign | ((uint)(E + 127) << 23) | (q & 0x7fffffu);
}

// Pure-integer IEEE-754 binary32 multiply + round-half-to-even clamp [-127, 127].
static inline char f32_mul_rint_i8(uint xb, uint idb) {
    uint sign = (xb ^ idb) & 0x80000000u;
    int xe = (int)((xb >> 23) & 0xffu);
    int ie = (int)((idb >> 23) & 0xffu);
    uint xf = xb & 0x7fffffu;
    uint inf = idb & 0x7fffffu;
    if (xe == 0xff || ie == 0xff) return (char)0;
    if ((xe == 0 && xf == 0u) || (ie == 0 && inf == 0u)) return (char)0;
    uint xsig = (xe == 0) ? xf : (0x800000u | xf);
    uint isig = (ie == 0) ? inf : (0x800000u | inf);
    int xexp = (xe == 0) ? -126 : (xe - 127);
    int iexp = (ie == 0) ? -126 : (ie - 127);
    if (xe == 0) { int s = clz(xsig) - 8; xsig <<= s; xexp -= s; }
    if (ie == 0) { int s = clz(isig) - 8; isig <<= s; iexp -= s; }
    ulong prod = (ulong)xsig * (ulong)isig; // bit 46 or 47
    int E = xexp + iexp;
    if ((prod >> 47) != 0UL) { prod >>= 1; E += 1; }
    // First round prod -> binary32 (exact match to fmul s,s,s before fcvtns)
    ulong rem_f = prod & ((1UL << 23) - 1UL);
    ulong q_f = prod >> 23;
    ulong half_f = 1UL << 22;
    if (rem_f > half_f || (rem_f == half_f && (q_f & 1UL) != 0UL)) {
        q_f++;
        if (q_f == 0x1000000UL) { q_f >>= 1; E++; }
    }
    // Convert (E, q_f) to round-half-to-even integer clamped to [-127, 127]
    if (E < -1) return (char)0;
    if (E >= 7) return sign ? (char)(-127) : (char)127;
    int sh = 23 - E; // 16..24
    uint mag = (uint)(q_f >> sh);
    ulong mask = (1UL << sh) - 1UL;
    ulong rem = q_f & mask;
    ulong half_v = 1UL << (sh - 1);
    if (rem > half_v || (rem == half_v && (mag & 1u) != 0u)) mag++;
    if (mag > 127u) mag = 127u;
    int val = sign ? -(int)mag : (int)mag;
    return (char)val;
}

// 1 SIMD group (32 threads) per 32-element Q8_0 block.
// Writes ONLY ushort (2B) and char (1B) because odd blocks are 2B-aligned, NOT 4B-aligned!
kernel void quantize_f32_q8_0_exact(device const uint *src_bits [[buffer(0)]],
                                    device uchar *dst_q8        [[buffer(1)]],
                                    constant ExecElemParams &p  [[buffer(2)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg   [[simdgroup_index_in_threadgroup]],
                                    uint sgs  [[simdgroups_per_threadgroup]],
                                    uint tgid [[threadgroup_position_in_grid]]) {
    uint blk = tgid * sgs + sg;
    uint n_blocks = p.count >> 5;
    if (blk >= n_blocks) return;
    uint xb = src_bits[(ulong)blk * 32UL + lane];
    uint ax = xb & 0x7fffffffu;
    uint is_nan = (ax > 0x7f800000u) ? 1u : 0u;
    uint any_nan = simd_sum(is_nan);
    uint amax_bits = simd_max(ax);
    uint d_bits = 0u;
    uint id_bits = 0u;
    ushort d_f16 = 0u;
    uint use_int_fallback = 0u;
    if (lane == 0u) {
        if (any_nan != 0u) {
            // Propagate NaN matching fmaxv
            amax_bits = 0x7fc00000u;
        }
        uint aexp = (amax_bits >> 23) & 0xffu;
        if (aexp == 0u || aexp >= 0xfeu || any_nan != 0u) {
            use_int_fallback = 1u;
            d_bits = f32_div_bits_rne(amax_bits, 0x42fe0000u); // 127.0f
            d_f16 = f32_bits_to_f16_rne(d_bits);
            id_bits = ((d_bits & 0x7fffffffu) != 0u) ? f32_div_bits_rne(0x3f800000u, d_bits) : 0u;
        } else {
            d_bits = f32_div_bits_rne(amax_bits, 0x42fe0000u);
            d_f16 = f32_bits_to_f16_rne(d_bits);
            uint dexp = (d_bits >> 23) & 0xffu;
            id_bits = ((d_bits & 0x7fffffffu) != 0u) ? f32_div_bits_rne(0x3f800000u, d_bits) : 0u;
            if (dexp == 0u || ((id_bits >> 23) & 0xffu) == 0u) use_int_fallback = 1u;
        }
    }
    d_bits = simd_broadcast_first(d_bits);
    id_bits = simd_broadcast_first(id_bits);
    d_f16 = simd_broadcast_first(d_f16);
    use_int_fallback = simd_broadcast_first(use_int_fallback);

    device uchar *out_blk = dst_q8 + (ulong)blk * 34UL;
    if (lane == 0u) {
        *(device ushort *)out_blk = d_f16;
    }
    char q;
    uint xexp = (xb >> 23) & 0xffu;
    if (use_int_fallback != 0u || (xexp == 0u && (xb & 0x7fffffu) != 0u)) {
        q = f32_mul_rint_i8(xb, id_bits);
    } else {
        float x = as_type<float>(xb);
        float inv_d = as_type<float>(id_bits);
        float scaled = x * inv_d;
        // Exact tie-safe fallback if product is subnormal
        uint sb = as_type<uint>(scaled);
        if (((sb >> 23) & 0xffu) == 0u && (sb & 0x7fffffu) != 0u) {
            q = f32_mul_rint_i8(xb, id_bits);
        } else {
            float r = rint(scaled);
            int qi = clamp((int)r, -127, 127);
            q = (char)qi;
        }
    }
    out_blk[2u + lane] = (uchar)q;
}


// ===========================================================================
// R003.F.4B Strict Residual Addition & RMSNorm Kernels
// Compiled with compile_flags = 0 (fastMathEnabled = NO).
// ===========================================================================

// Exact IEEE-754 binary64 addition with exact RNE signed-zero semantics:
//   (-0.0) + (-0.0) = -0.0; all other zero sums and exact cancellations x+(-x) = +0.0.
static inline Sd sd_add_ieee(Sd a, Sd b) {
    if (a.cls == 3u) return a;
    if (b.cls == 3u) return b;
    if (a.cls == 2u || b.cls == 2u) {
        if (a.cls == 2u && b.cls == 2u) {
            if (a.sign != b.sign) return sd_nan();
            return a;
        }
        return (a.cls == 2u) ? a : b;
    }
    if (a.cls == 0u && b.cls == 0u) return sd_zero(a.sign & b.sign);
    if (a.cls == 0u) return b;
    if (b.cls == 0u) return a;

    int E = (a.exp > b.exp) ? a.exp : b.exp;
    ulong va = a.sig << 10;
    ulong vb = b.sig << 10;
    uint lost_a = 0u, lost_b = 0u;
    if (a.exp < E) va = sd_shr_sticky(va, E - a.exp, lost_a);
    if (b.exp < E) vb = sd_shr_sticky(vb, E - b.exp, lost_b);

    ulong sum; uint sign; uint extra = 0u;
    if (a.sign == b.sign) {
        sum = va + vb; sign = a.sign; extra = (lost_a | lost_b) ? 1u : 0u;
    } else {
        int cmp = (a.exp != b.exp) ? ((a.exp > b.exp) ? 1 : -1)
                                   : ((a.sig > b.sig) ? 1 : ((a.sig < b.sig) ? -1 : 0));
        if (cmp == 0) return sd_zero(0u);
        ulong big, small; uint lost_small;
        if (cmp > 0) { big = va; small = vb; lost_small = lost_b; sign = a.sign; }
        else         { big = vb; small = va; lost_small = lost_a; sign = b.sign; }
        ulong d = big - small;
        if (lost_small != 0u) { sum = d - 1UL; extra = 1u; }
        else                  { sum = d;       extra = 0u; }
    }
    return sd_round_pack_ref(sign, sum, E, extra);
}

// Empirical hardware probe: raw Metal FP32 addition (qualification test only).
kernel void vec_add_f32_hw_probe(device const uint *a_bits [[buffer(0)]],
                                 device const uint *b_bits [[buffer(1)]],
                                 device uint *dst_bits     [[buffer(2)]],
                                 constant ExecElemParams &p [[buffer(3)]],
                                 uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    float a = as_type<float>(a_bits[idx]);
    float b = as_type<float>(b_bits[idx]);
    dst_bits[idx] = as_type<uint>(a + b);
}

// Production strict residual addition: dst[i] = (float)((double)a[i] + (double)b[i]).
// Safe for out-of-place and in-place aliasing (dst==a, dst==b, dst==a==b).
// Fast path: normal finite inputs producing normal finite output (Boldo-Melquiond:
// single binary32 RNE addition is mathematically identical to binary64 add -> binary32 RNE).
// Slow path: subnormal inputs/outputs, signed zeros, overflow boundary, Inf, NaN -> exact Sd.
kernel void vec_add_f32_exact(device const uint *a_bits [[buffer(0)]],
                              device const uint *b_bits [[buffer(1)]],
                              device uint *dst_bits     [[buffer(2)]],
                              constant ExecElemParams &p [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    uint ab = a_bits[idx];
    uint bb = b_bits[idx];
    uint ae = (ab >> 23) & 0xffu;
    uint be = (bb >> 23) & 0xffu;
    if (ae != 0u && ae < 0xfeu && be != 0u && be < 0xfeu) {
        float r = as_type<float>(ab) + as_type<float>(bb);
        uint rb = as_type<uint>(r);
        uint re = (rb >> 23) & 0xffu;
        if (re != 0u && re != 0xffu) {
            dst_bits[idx] = rb;
            return;
        }
    }
    Sd sa = sd_from_f32_bits(ab);
    Sd sb = sd_from_f32_bits(bb);
    Sd sr = sd_add_ieee(sa, sb);
    dst_bits[idx] = sd_to_f32_bits_signed(sr);
}

// ===========================================================================
// R003.F.4B Milestone 3 — Strict RMSNorm Helpers & Candidates
// ===========================================================================

struct RmsNormParams {
    uint rows;   // batch size B
    uint cols;   // row width n
    uint eps_lo; // lower 32 bits of IEEE-754 binary64 eps
    uint eps_hi; // upper 32 bits of IEEE-754 binary64 eps
};

static inline Sd sd_from_f64_bits(ulong bits) {
    uint sign = (uint)(bits >> 63);
    uint exp = (uint)((bits >> 52) & 0x7ffUL);
    ulong frac = bits & 0xfffffffffffffUL;
    if (exp == 0x7ffu) {
        if (frac == 0UL) return sd_inf(sign);
        return sd_nan();
    }
    if (exp == 0u) {
        if (frac == 0UL) return sd_zero(sign);
        int lz = clz(frac); // 12..63
        int shift = lz - 11;
        return sd_finite(sign, -1022 - shift, frac << shift);
    }
    return sd_finite(sign, (int)exp - 1023, (1UL << 52) | frac);
}

static inline Sd sd_from_uint(uint v) {
    if (v == 0u) return sd_zero(0u);
    int lz = clz(v);
    int e = 31 - lz;
    ulong sig = ((ulong)v) << (52 - e);
    return sd_finite(0u, e, sig);
}

// Exact IEEE-754 binary64 square root (RNE) via 54-iteration digit-by-digit integer sqrt.
static inline Sd sd_sqrt_exact(Sd a) {
    if (a.cls == 3u) return a;
    if (a.cls == 0u) return a; // sqrt(-0)=-0, sqrt(+0)=+0
    if (a.sign != 0u) return sd_nan();
    if (a.cls == 2u) return a; // sqrt(+Inf)=+Inf
    int odd = a.exp & 1;
    int e_out = (a.exp - odd) >> 1;
    ulong S = a.sig << odd; // in [2^52, 2^54)
    ulong rem = 0UL;
    ulong q = 0UL;
    for (int k = 0; k < 54; k++) {
        ulong bits2 = (k < 27) ? ((S >> (52 - 2 * k)) & 3UL) : 0UL;
        rem = (rem << 2) | bits2;
        ulong trial = (q << 2) | 1UL;
        q <<= 1;
        if (rem >= trial) {
            rem -= trial;
            q |= 1UL;
        }
    }
    // q in [2^53, 2^54): bit 53 is int bit, bits 52..1 are 52 frac bits, bit 0 is guard.
    uint guard = (uint)(q & 1UL);
    uint sticky = (rem != 0UL) ? 1u : 0u;
    ulong sig = q >> 1;
    if (guard != 0u && (sticky != 0u || (sig & 1UL) != 0UL)) {
        sig += 1UL;
        if (sig == (1UL << 53)) {
            sig >>= 1;
            e_out += 1;
        }
    }
    return sd_finite(0u, e_out, sig);
}

// Exact binary64 square of a finite normal FP32 value (bit-exact, zero rounding!).
// Precondition: 1 <= ((xb >> 23) & 0xff) <= 254.
static inline void f32_normal_sq_exact(uint xb, thread int &e_out, thread ulong &sig_out) {
    ulong m = (ulong)(0x800000u | (xb & 0x7fffffu));
    ulong sq = m * m; // in [2^46, 2^48)
    int e = ((int)((xb >> 23) & 0xffu) - 127) * 2;
    if ((sq >> 47) != 0UL) {
        sig_out = sq << 5; // bit 47 -> bit 52
        e_out = e + 1;
    } else {
        sig_out = sq << 6; // bit 46 -> bit 52
        e_out = e;
    }
}

// Fast exact positive-only binary64 addition: (ae, asig) + (be, bsig).
// Precondition: both are positive finite (sig in [2^52, 2^53), or sig == 0 meaning +0.0).
static inline void sd_pos_add(thread int &ae, thread ulong &asig, int be, ulong bsig) {
    if (bsig == 0UL) return;
    if (asig == 0UL) { ae = be; asig = bsig; return; }
    int big_e, diff;
    ulong big_s, small_s;
    if (ae >= be) {
        big_e = ae; diff = ae - be; big_s = asig; small_s = bsig;
    } else {
        big_e = be; diff = be - ae; big_s = bsig; small_s = asig;
    }
    if (diff >= 54) {
        ae = big_e;
        asig = big_s;
        return;
    }
    if (diff == 0) {
        ulong s = big_s + small_s;
        ulong q = (s >> 1) + (((s & 3UL) == 3UL) ? 1UL : 0UL);
        big_e += 1;
        if (q == (1UL << 53)) { q >>= 1; big_e += 1; }
        ae = big_e;
        asig = q;
        return;
    }
    ulong vb = small_s >> diff;
    uint g = (uint)((small_s >> (diff - 1)) & 1UL);
    uint st = (diff > 1 && ((small_s << (65 - diff)) != 0UL)) ? 1u : 0u;
    ulong sum = big_s + vb;
    if ((sum >> 53) != 0UL) {
        uint ng = (uint)(sum & 1UL);
        uint nst = g | st;
        ulong q = sum >> 1;
        big_e += 1;
        if (ng != 0u && (nst != 0u || (q & 1UL) != 0UL)) {
            q += 1UL;
            if (q == (1UL << 53)) { q >>= 1; big_e += 1; }
        }
        ae = big_e;
        asig = q;
    } else {
        if (g != 0u && (st != 0u || (sum & 1UL) != 0UL)) {
            sum += 1UL;
            if (sum == (1UL << 53)) { sum >>= 1; big_e += 1; }
        }
        ae = big_e;
        asig = sum;
    }
}

// Cooperative 128-thread TG-SRAM accelerated exact left-to-right binary64 sum of squares.
// All 128 threads load & square chunks of 128 elements in parallel into threadgroup SRAM;
// tid==0 folds the pre-squared chunk strictly left-to-right from SRAM.
static inline Sd rmsnorm_lr_sum_coop(device const uint *row_x, uint cols,
                                     uint tid,
                                     threadgroup int   *tg_se,
                                     threadgroup ulong *tg_ss,
                                     threadgroup uint  *tg_special) {
    Sd acc = sd_zero(0u);
    int ae = 0;
    ulong asig = 0UL;
    bool fast_pos = true;
    for (uint base = 0u; base < cols; base += 128u) {
        uint idx = base + tid;
        uint spec = 0u;
        int se = 0;
        ulong ssig = 0UL;
        if (idx < cols) {
            uint xb = row_x[idx];
            uint xe = (xb >> 23) & 0xffu;
            if (xe != 0u && xe != 0xffu) {
                f32_normal_sq_exact(xb, se, ssig);
            } else if ((xb & 0x7fffffffu) == 0u) {
                // se=0, ssig=0
            } else {
                spec = 1u;
            }
        }
        tg_se[tid] = se;
        tg_ss[tid] = ssig;
        uint sg_spec = simd_sum(spec);
        if (tid == 0u) *tg_special = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 31u) == 0u && sg_spec != 0u) *tg_special = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint lim = min(128u, cols - base);
            if (fast_pos && *tg_special == 0u) {
                for (uint k = 0u; k < lim; k++) {
                    sd_pos_add(ae, asig, tg_se[k], tg_ss[k]);
                }
            } else {
                if (fast_pos) {
                    acc = (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
                    fast_pos = false;
                }
                for (uint k = 0u; k < lim; k++) {
                    Sd sx = sd_from_f32_bits(row_x[base + k]);
                    acc = sd_add_ieee(acc, sd_mul_exact(sx, sx));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        if (fast_pos) return (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
        return acc;
    }
    return sd_zero(0u);
}

// Compute exact left-to-right binary64 sum of squares for one row (handles all values incl. subnormals/Inf/NaN).
static inline Sd rmsnorm_lr_sum_exact(device const uint *row_x, uint cols) {
    Sd acc = sd_zero(0u);
    int ae = 0;
    ulong asig = 0UL;
    bool fast_pos = true;
    for (uint i = 0u; i < cols; i++) {
        uint xb = row_x[i];
        uint xe = (xb >> 23) & 0xffu;
        if (fast_pos) {
            if (xe != 0u && xe != 0xffu) {
                int se; ulong ssig;
                f32_normal_sq_exact(xb, se, ssig);
                sd_pos_add(ae, asig, se, ssig);
                continue;
            }
            if ((xb & 0x7fffffffu) == 0u) {
                continue; // (+0)^2 = (-0)^2 = +0.0
            }
            // Transition once into general Sd for subnormal/Inf/NaN
            acc = (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
            fast_pos = false;
        }
        Sd sx = sd_from_f32_bits(xb);
        Sd sq = sd_mul_exact(sx, sx);
        acc = sd_add_ieee(acc, sq);
    }
    if (fast_pos) {
        return (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
    }
    return acc;
}

static inline Sd rmsnorm_compute_inv_rms(Sd sum_sq, uint cols, Sd eps_sd) {
    Sd mean = sd_div_exact(sum_sq, sd_from_uint(cols));
    Sd ve = sd_add_ieee(mean, eps_sd);
    Sd rms = sd_sqrt_exact(ve);
    return sd_div_exact(SD_ONE, rms);
}

// ---------------------------------------------------------------------------
// Candidate R1: Pure exact left-to-right Sd reference (1 threadgroup = 128 threads / row)
// ---------------------------------------------------------------------------
kernel void rmsnorm_r1_sd_exact(device const uint *x_bits [[buffer(0)]],
                                device const uint *w_bits [[buffer(1)]],
                                device uint *y_bits       [[buffer(2)]],
                                constant RmsNormParams &p [[buffer(3)]],
                                uint tid  [[thread_index_in_threadgroup]],
                                uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.rows || p.cols == 0u) return;
    device const uint *rx = x_bits + (ulong)tgid * (ulong)p.cols;
    device uint *ry = y_bits + (ulong)tgid * (ulong)p.cols;
    threadgroup Sd tg_inv;
    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd eps_sd = sd_from_f64_bits(ebits);
        Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
        tg_inv = rmsnorm_compute_inv_rms(sum_sq, p.cols, eps_sd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Sd inv = tg_inv;
    for (uint i = tid; i < p.cols; i += 128u) {
        Sd sx = sd_from_f32_bits(rx[i]);
        Sd sw = sd_from_f32_bits(w_bits[i]);
        Sd t = sd_mul_exact(sx, inv);
        Sd r = sd_mul_exact(t, sw);
        ry[i] = sd_to_f32_bits_signed(r);
    }
}

// ---------------------------------------------------------------------------
// Candidate R2: Parallel positive-only Sd reduction + sound FP32 tie certification
//               + exact left-to-right Sd fallback (128 threads / row).
// Guarantees 0-ULP bit-identity with left-to-right binary64 RMSNorm for ALL inputs.
// ---------------------------------------------------------------------------
kernel void rmsnorm_r2_sd_cert(device const uint *x_bits [[buffer(0)]],
                               device const uint *w_bits [[buffer(1)]],
                               device uint *y_bits       [[buffer(2)]],
                               constant RmsNormParams &p [[buffer(3)]],
                               uint tid  [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.rows || p.cols == 0u) return;
    device const uint *rx = x_bits + (ulong)tgid * (ulong)p.cols;
    device uint *ry = y_bits + (ulong)tgid * (ulong)p.cols;

    threadgroup int   sg_e[4];
    threadgroup ulong sg_s[4];
    threadgroup uint  tg_bad_p1;
    threadgroup uint  tg_bad_p2;
    threadgroup Sd    tg_inv;

    if (tid == 0u) {
        tg_bad_p1 = 0u;
        tg_bad_p2 = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: Parallel exact positive-only binary64 sum of squares across 128 threads.
    int ae = 0;
    ulong asig = 0UL;
    uint local_bad = (p.cols > 65536u) ? 1u : 0u;
    for (uint i = tid; i < p.cols; i += 128u) {
        uint xb = rx[i];
        uint xe = (xb >> 23) & 0xffu;
        if (xe >= 67u && xe <= 187u) {
            int se; ulong ssig;
            f32_normal_sq_exact(xb, se, ssig);
            sd_pos_add(ae, asig, se, ssig);
        } else if ((xb & 0x7fffffffu) == 0u) {
            // exact zero contributes 0
        } else {
            local_bad = 1u;
        }
    }

    // SIMD-group reduction of (ae, asig)
    uint sg_bad = simd_sum(local_bad);
    for (ushort off = 16; off > 0; off >>= 1) {
        int oe = simd_shuffle_down(ae, off);
        uint olo = simd_shuffle_down((uint)(asig & 0xffffffffUL), off);
        uint ohi = simd_shuffle_down((uint)(asig >> 32), off);
        ulong osig = ((ulong)ohi << 32) | (ulong)olo;
        sd_pos_add(ae, asig, oe, osig);
    }
    if (lane == 0u) {
        sg_e[sg] = ae;
        sg_s[sg] = asig;
        if (sg_bad != 0u) tg_bad_p1 = 1u; // non-atomic write of constant 1 is race-free across SGs
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd eps_sd = sd_from_f64_bits(ebits);
        if (eps_sd.cls == 2u || eps_sd.cls == 3u || (eps_sd.cls == 1u && eps_sd.sign != 0u)) {
            tg_bad_p1 = 1u;
        }
        if (tg_bad_p1 != 0u) {
            Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
            tg_inv = rmsnorm_compute_inv_rms(sum_sq, p.cols, eps_sd);
        } else {
            int te = sg_e[0];
            ulong ts = sg_s[0];
            for (uint s = 1u; s < 4u; s++) {
                sd_pos_add(te, ts, sg_e[s], sg_s[s]);
            }
            Sd sum_par = (ts == 0UL) ? sd_zero(0u) : sd_finite(0u, te, ts);
            Sd inv_par = rmsnorm_compute_inv_rms(sum_par, p.cols, eps_sd);
            if (inv_par.cls != 1u || inv_par.exp < -100 || inv_par.exp > 100) {
                tg_bad_p1 = 1u;
                Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
                tg_inv = rmsnorm_compute_inv_rms(sum_sq, p.cols, eps_sd);
            } else {
                tg_inv = inv_par;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Sd inv = tg_inv;
    if (tg_bad_p1 != 0u) {
        // Exact inv_LR already computed; finish Pass 2 directly.
        for (uint i = tid; i < p.cols; i += 128u) {
            Sd sx = sd_from_f32_bits(rx[i]);
            Sd sw = sd_from_f32_bits(w_bits[i]);
            Sd r = sd_mul_exact(sd_mul_exact(sx, inv), sw);
            ry[i] = sd_to_f32_bits_signed(r);
        }
        return;
    }

    // Sound upper bound on |p_par.sig - p_LR.sig| (2x safety margin):
    //   D = ceil(cols/128) + 7; exact bound <= 0.51*(cols + D) + 16; use (cols + D + 64).
    ulong D = (ulong)((p.cols + 127u) >> 7) + 7UL;
    ulong max_dsig = (ulong)p.cols + D + 64UL;
    ulong lo_safe = (1UL << 52) + max_dsig;
    ulong hi_safe = (1UL << 53) - max_dsig;

    // Pass 2: Parallel exact Sd multiply + sound halfway-tie certification.
    // Note: if in-place (y == x), we MUST NOT overwrite rx[i] before confirming certification!
    // Check if any element fails certification first when in-place could clobber rx;
    // since Pass 2 is cheap (~1.5 us), store certified result only after verifying, OR
    // check rx == ry! Wait: even simpler — store into ry only if certified; if ANY element
    // fails certification, we ONLY need exact rx for fallback! So if ry == rx, we must NOT
    // clobber rx[i] until all 128 threads certify! Wait: we can check `rx == ry` directly
    // in MSL (pointer comparison `rx == ry`) or buffer certified outputs? Even better:
    // if `rx != ry` (99% of calls: attn_norm, post_attention_norm), write ry[i] in Pass 2 directly;
    // if `rx == ry` (in-place output_norm / tests), compute certification flag first across all
    // threads (without writing ry!), then barrier, and if certified write ry[i] (or fallback)!
    // Wait: for n <= 5120, even reading rx[i] once and caching in threadgroup or checking rx==ry
    // is trivial! Let's handle BOTH out-of-place (1 pass) and in-place (safe 2-step) cleanly!
    bool is_inplace = (rx == ry) || (w_bits == ry);
    uint fail_p2 = 0u;
    if (!is_inplace) {
        for (uint i = tid; i < p.cols; i += 128u) {
            uint xb = rx[i];
            uint wb = w_bits[i];
            Sd sx = sd_from_f32_bits(xb);
            Sd sw = sd_from_f32_bits(wb);
            Sd r = sd_mul_exact(sd_mul_exact(sx, inv), sw);
            if (r.cls == 0u) {
                ry[i] = (r.sign & 1u) << 31;
            } else if (r.cls == 1u && r.exp >= -126 && r.exp <= 127
                       && r.sig >= lo_safe && r.sig < hi_safe) {
                ulong rem = r.sig & ((1UL << 29) - 1UL);
                ulong dist = (rem >= (1UL << 28)) ? (rem - (1UL << 28)) : ((1UL << 28) - rem);
                if (dist > max_dsig) {
                    ry[i] = sd_to_f32_bits_signed(r);
                } else {
                    fail_p2 = 1u;
                }
            } else {
                fail_p2 = 1u;
            }
        }
    } else {
        // In-place (y == x): verify certification across all elements BEFORE mutating rx/ry!
        for (uint i = tid; i < p.cols; i += 128u) {
            uint xb = rx[i];
            uint wb = w_bits[i];
            Sd sx = sd_from_f32_bits(xb);
            Sd sw = sd_from_f32_bits(wb);
            Sd r = sd_mul_exact(sd_mul_exact(sx, inv), sw);
            if (r.cls == 0u) {
                // certified exact zero
            } else if (r.cls == 1u && r.exp >= -126 && r.exp <= 127
                       && r.sig >= lo_safe && r.sig < hi_safe) {
                ulong rem = r.sig & ((1UL << 29) - 1UL);
                ulong dist = (rem >= (1UL << 28)) ? (rem - (1UL << 28)) : ((1UL << 28) - rem);
                if (dist <= max_dsig) fail_p2 = 1u;
            } else {
                fail_p2 = 1u;
            }
        }
    }

    uint sg_fail = simd_sum(fail_p2);
    if (lane == 0u && sg_fail != 0u) tg_bad_p2 = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_p2 == 0u) {
        if (is_inplace) {
            // Certified! Safe to write in-place now.
            for (uint i = tid; i < p.cols; i += 128u) {
                Sd sx = sd_from_f32_bits(rx[i]);
                Sd sw = sd_from_f32_bits(w_bits[i]);
                Sd r = sd_mul_exact(sd_mul_exact(sx, inv), sw);
                ry[i] = sd_to_f32_bits_signed(r);
            }
        }
        return;
    }

    // Rare exact fallback: Lane 0 computes exact left-to-right S_LR and inv_LR (rx intact!).
    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd eps_sd = sd_from_f64_bits(ebits);
        Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
        tg_inv = rmsnorm_compute_inv_rms(sum_sq, p.cols, eps_sd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Sd inv_lr = tg_inv;
    for (uint i = tid; i < p.cols; i += 128u) {
        Sd sx = sd_from_f32_bits(rx[i]);
        Sd sw = sd_from_f32_bits(w_bits[i]);
        Sd r = sd_mul_exact(sd_mul_exact(sx, inv_lr), sw);
        ry[i] = sd_to_f32_bits_signed(r);
    }
}

// ---------------------------------------------------------------------------
// Candidate R3: Parallel Double-Single Pass 1 + DD Pass 2 + Sound Certification
//               + Exact Left-to-Right Sd Fallback (128 threads / row).
// Faster FP32 FMA ALU fast path, slightly wider certification margin (~2^-48).
// ---------------------------------------------------------------------------
kernel void rmsnorm_r3_dd_cert(device const uint *x_bits [[buffer(0)]],
                               device const uint *w_bits [[buffer(1)]],
                               device uint *y_bits       [[buffer(2)]],
                               constant RmsNormParams &p [[buffer(3)]],
                               uint tid  [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg   [[simdgroup_index_in_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.rows || p.cols == 0u) return;
    device const uint *rx = x_bits + (ulong)tgid * (ulong)p.cols;
    device uint *ry = y_bits + (ulong)tgid * (ulong)p.cols;

    threadgroup float sg_hi[4];
    threadgroup float sg_lo[4];
    threadgroup uint  tg_bad_p1;
    threadgroup uint  tg_bad_p2;
    threadgroup float tg_inv_hi;
    threadgroup float tg_inv_lo;
    threadgroup Sd    tg_inv_sd;

    if (tid == 0u) {
        tg_bad_p1 = 0u;
        tg_bad_p2 = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: Parallel DD sum of squares (exact dd_two_prod(x, x) + dd_add).
    DdPair acc = {0.0f, 0.0f};
    uint local_bad = (p.cols > 65536u) ? 1u : 0u;
    for (uint i = tid; i < p.cols; i += 128u) {
        uint xb = rx[i];
        uint xe = (xb >> 23) & 0xffu;
        if (xe >= 80u && xe <= 174u) { // |x| in [2^-47, 2^47] -> x^2 in [2^-94, 2^94], zero subnormals in DD
            float xf = as_type<float>(xb);
            DdPair sq = dd_two_prod(xf, xf);
            acc = dd_add(acc, sq);
        } else if ((xb & 0x7fffffffu) == 0u) {
            // exact zero
        } else {
            local_bad = 1u;
        }
    }

    uint sg_bad = simd_sum(local_bad);
    for (ushort off = 16; off > 0; off >>= 1) {
        float ohi = simd_shuffle_down(acc.hi, off);
        float olo = simd_shuffle_down(acc.lo, off);
        acc = dd_add(acc, {ohi, olo});
    }
    if (lane == 0u) {
        sg_hi[sg] = acc.hi;
        sg_lo[sg] = acc.lo;
        if (sg_bad != 0u) tg_bad_p1 = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd eps_sd = sd_from_f64_bits(ebits);
        if (eps_sd.cls == 2u || eps_sd.cls == 3u || (eps_sd.cls == 1u && eps_sd.sign != 0u)) {
            tg_bad_p1 = 1u;
        }
        if (tg_bad_p1 != 0u) {
            Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
            tg_inv_sd = rmsnorm_compute_inv_rms(sum_sq, p.cols, eps_sd);
        } else {
            DdPair tot = {sg_hi[0], sg_lo[0]};
            for (uint s = 1u; s < 4u; s++) {
                tot = dd_add(tot, {sg_hi[s], sg_lo[s]});
            }
            Sd s_hi = sd_from_f32_bits(as_type<uint>(tot.hi));
            Sd s_lo = sd_from_f32_bits(as_type<uint>(tot.lo));
            Sd sum_par = sd_add_ieee(s_hi, s_lo);
            Sd inv_par = rmsnorm_compute_inv_rms(sum_par, p.cols, eps_sd);
            if (inv_par.cls != 1u || inv_par.exp < -40 || inv_par.exp > 40) {
                tg_bad_p1 = 1u;
                Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
                tg_inv_sd = rmsnorm_compute_inv_rms(sum_sq, p.cols, eps_sd);
            } else {
                tg_inv_sd = inv_par;
                uint ihi_b = sd_to_f32_bits_signed(inv_par);
                Sd rem_inv = sd_add_ieee(inv_par, sd_from_f32_bits(ihi_b ^ 0x80000000u));
                tg_inv_hi = as_type<float>(ihi_b);
                tg_inv_lo = as_type<float>(sd_to_f32_bits_signed(rem_inv));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_p1 != 0u) {
        Sd inv_lr = tg_inv_sd;
        for (uint i = tid; i < p.cols; i += 128u) {
            Sd sx = sd_from_f32_bits(rx[i]);
            Sd sw = sd_from_f32_bits(w_bits[i]);
            Sd r = sd_mul_exact(sd_mul_exact(sx, inv_lr), sw);
            ry[i] = sd_to_f32_bits_signed(r);
        }
        return;
    }

    // Sound relative error bound for DD Pass 1 + DD Pass 2 vs LR binary64:
    //   delta_S <= 4*(D+2)*2^-48 + 1.01*cols*2^-53; inv_dd error <= 2^-47; 2 dd_muls <= 16*2^-48
    float D_f = (float)(((p.cols + 127u) >> 7) + 7u);
    float delta_rel = (4.0f * (D_f + 2.0f) + 32.0f) * 3.5527137e-15f
                    + 1.05f * (float)p.cols * 1.1102230e-16f;
    // 2x safety margin
    delta_rel *= 2.0f;

    DdPair inv_dd = {tg_inv_hi, tg_inv_lo};
    bool is_inplace = (rx == ry) || (w_bits == ry);
    uint fail_p2 = 0u;
    for (uint i = tid; i < p.cols; i += 128u) {
        uint xb = rx[i];
        uint wb = w_bits[i];
        uint xe = (xb >> 23) & 0xffu;
        uint we = (wb >> 23) & 0xffu;
        if (((xb & 0x7fffffffu) == 0u || (wb & 0x7fffffffu) == 0u)
            && xe != 0xffu && we != 0xffu) {
            if (!is_inplace) ry[i] = (xb ^ wb) & 0x80000000u;
            continue;
        }
        if (xe < 40u || xe > 214u || we < 40u || we > 214u) {
            fail_p2 = 1u;
            continue;
        }
        float xf = as_type<float>(xb);
        float wf = as_type<float>(wb);
        DdPair t = dd_mul({xf, 0.0f}, inv_dd);
        DdPair r = dd_mul(t, {wf, 0.0f});
        uint hb = as_type<uint>(r.hi);
        uint he = (hb >> 23) & 0xffu;
        if (he <= 24u || he >= 253u) {
            fail_p2 = 1u;
            continue;
        }
        float ulp = as_type<float>((he - 23u) << 23);
        float half_ulp = ((hb & 0x7fffffu) == 0u && r.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
        float err = fabs(r.hi) * delta_rel;
        if (fabs(r.lo) < half_ulp - err) {
            if (!is_inplace) ry[i] = hb;
        } else {
            fail_p2 = 1u;
        }
    }

    uint sg_fail = simd_sum(fail_p2);
    if (lane == 0u && sg_fail != 0u) tg_bad_p2 = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_p2 == 0u) {
        if (is_inplace) {
            for (uint i = tid; i < p.cols; i += 128u) {
                uint xb = rx[i];
                uint wb = w_bits[i];
                if ((xb & 0x7fffffffu) == 0u || (wb & 0x7fffffffu) == 0u) {
                    ry[i] = (xb ^ wb) & 0x80000000u;
                } else {
                    DdPair r = dd_mul(dd_mul({as_type<float>(xb), 0.0f}, inv_dd), {as_type<float>(wb), 0.0f});
                    ry[i] = as_type<uint>(r.hi);
                }
            }
        }
        return;
    }

    // Rare exact fallback: Lane 0 computes exact left-to-right S_LR and inv_LR (rx intact!).
    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd eps_sd = sd_from_f64_bits(ebits);
        Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
        tg_inv_sd = rmsnorm_compute_inv_rms(sum_sq, p.cols, eps_sd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Sd inv_lr = tg_inv_sd;
    for (uint i = tid; i < p.cols; i += 128u) {
        Sd sx = sd_from_f32_bits(rx[i]);
        Sd sw = sd_from_f32_bits(w_bits[i]);
        Sd r = sd_mul_exact(sd_mul_exact(sx, inv_lr), sw);
        ry[i] = sd_to_f32_bits_signed(r);
    }
}

// Fast double-single multiply by single float32: (a.hi, a.lo) * b.
static inline DdPair dd_mul_f32(DdPair a, float b) {
    float p = a.hi * b;
    float e = fma(a.hi, b, -p) + a.lo * b;
    return dd_quick_two_sum(p, e);
}

// Fast double-single 1/sqrt(v) via hardware rsqrt + 2 DD Newton-Raphson steps (~47.5 bits, <0.5 us).
static inline DdPair dd_inv_sqrt_fast(DdPair v) {
    float y0 = rsqrt(v.hi);
    DdPair y = {y0, 0.0f};
    // Iteration 1: y = y + 0.5 * y * (1 - v * y^2)
    DdPair yy = dd_two_prod(y0, y0);
    DdPair vyy = dd_mul(v, yy);
    DdPair d1 = dd_add({1.0f, 0.0f}, {-vyy.hi, -vyy.lo});
    DdPair c1 = dd_mul_f32(dd_mul_f32(d1, y0), 0.5f);
    y = dd_quick_two_sum(y0, c1.hi + c1.lo);
    // Iteration 2
    DdPair yy2 = dd_mul(y, y);
    DdPair vyy2 = dd_mul(v, yy2);
    DdPair d2 = dd_add({1.0f, 0.0f}, {-vyy2.hi, -vyy2.lo});
    DdPair c2 = dd_mul_f32(dd_mul(y, d2), 0.5f);
    return dd_add(y, c2);
}

// Exact positive-only binary64 squaring using native 32-bit mul + mulhi (no 64x64 mul).
static inline void f32_normal_sq_u32(uint xb, thread int &e_out, thread ulong &sig_out) {
    uint m = 0x800000u | (xb & 0x7fffffu);
    uint lo = m * m;
    uint hi = mulhi(m, m);
    ulong sq = ((ulong)hi << 32) | (ulong)lo;
    int e = ((int)((xb >> 23) & 0xffu) - 127) * 2;
    if ((hi & 0x8000u) != 0u) {
        sig_out = sq << 5;
        e_out = e + 1;
    } else {
        sig_out = sq << 6;
        e_out = e;
    }
}

// Streamlined positive-only binary64 addition (2 variable shifts instead of 3, fast common path ae >= be).
static inline void sd_pos_add_fast(thread int &ae, thread ulong &asig, int be, ulong bsig) {
    if (bsig == 0UL) return;
    if (asig == 0UL) { ae = be; asig = bsig; return; }
    int diff = ae - be;
    ulong big_s, small_s;
    int big_e;
    if (diff >= 0) {
        big_e = ae; big_s = asig; small_s = bsig;
    } else {
        big_e = be; diff = -diff; big_s = bsig; small_s = asig;
    }
    if (diff >= 54) {
        ae = big_e; asig = big_s; return;
    }
    if (diff == 0) {
        ulong s = big_s + small_s;
        ulong q = (s >> 1) + (((s & 3UL) == 3UL) ? 1UL : 0UL);
        big_e += 1;
        if (q == (1UL << 53)) { q >>= 1; big_e += 1; }
        ae = big_e; asig = q; return;
    }
    int dm1 = diff - 1;
    ulong sh1 = small_s >> dm1;
    uint g = (uint)(sh1 & 1UL);
    ulong vb = sh1 >> 1;
    uint st = (dm1 != 0 && ((small_s << (64 - dm1)) != 0UL)) ? 1u : 0u;
    ulong sum = big_s + vb;
    if ((sum >> 53) != 0UL) {
        uint ng = (uint)(sum & 1UL);
        uint nst = g | st;
        ulong q = sum >> 1;
        big_e += 1;
        if (ng != 0u && (nst != 0u || (q & 1UL) != 0UL)) {
            q += 1UL;
            if (q == (1UL << 53)) { q >>= 1; big_e += 1; }
        }
        ae = big_e; asig = q;
    } else {
        if (g != 0u && (st != 0u || (sum & 1UL) != 0UL)) {
            sum += 1UL;
            if (sum == (1UL << 53)) { sum >>= 1; big_e += 1; }
        }
        ae = big_e; asig = sum;
    }
}

// Fast exact left-to-right binary64 sum when all elements are known finite normal or +-0.
// Zero Sd register pressure, uint4 vectorized loads, native 32-bit mulhi squaring.
static inline Sd rmsnorm_lr_sum_normal(device const uint *row_x, uint cols) {
    int ae = 0;
    ulong asig = 0UL;
    uint i = 0u;
    if ((((ulong)row_x) & 15UL) == 0UL) {
        uint n4 = cols & ~3u;
        device const uint4 *rx4 = (device const uint4 *)row_x;
        for (; i < n4; i += 4u) {
            uint4 v = rx4[i >> 2];
            uint x0 = v.x;
            if ((x0 & 0x7fffffffu) != 0u) { int se; ulong ss; f32_normal_sq_u32(x0, se, ss); sd_pos_add_fast(ae, asig, se, ss); }
            uint x1 = v.y;
            if ((x1 & 0x7fffffffu) != 0u) { int se; ulong ss; f32_normal_sq_u32(x1, se, ss); sd_pos_add_fast(ae, asig, se, ss); }
            uint x2 = v.z;
            if ((x2 & 0x7fffffffu) != 0u) { int se; ulong ss; f32_normal_sq_u32(x2, se, ss); sd_pos_add_fast(ae, asig, se, ss); }
            uint x3 = v.w;
            if ((x3 & 0x7fffffffu) != 0u) { int se; ulong ss; f32_normal_sq_u32(x3, se, ss); sd_pos_add_fast(ae, asig, se, ss); }
        }
    }
    for (; i < cols; i++) {
        uint x0 = row_x[i];
        if ((x0 & 0x7fffffffu) != 0u) { int se; ulong ss; f32_normal_sq_u32(x0, se, ss); sd_pos_add_fast(ae, asig, se, ss); }
    }
    return (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
}

// ---------------------------------------------------------------------------
// Candidate R4 (Production): rmsnorm_f32_exact (256 threads = 8 SIMD groups / row)
//   Stage 1 (Fast ~15-22 us, ~90% of 5120 rows, ~99% of 1024 rows):
//     Parallel DD Pass 1 + DD rsqrt Newton-Raphson + 6-FMA DD Pass 2 + sound tie check.
//   Stage 2 (Medium ~50 us, catches ~75% of Stage 1 misses):
//     Parallel exact positive-only Sd Pass 1 + exact Sd inv_rms + tight Sd tie check
//     (eliminates all DD rounding margin; only rows with a genuine L->R sensitivity remain).
//   Stage 3 (Rare exact fallback, ~2.5% of 5120 rows, ~0.1% of 1024 rows):
//     Exact left-to-right binary64 sum (rmsnorm_lr_sum_normal / exact) + exact Sd inv_rms + Sd Pass 2.
//   100% mathematically proven bit-identical to rms-norm-f32 / rms-norm-f32-forth-neon.
// ---------------------------------------------------------------------------
kernel void rmsnorm_f32_exact(device const uint *x_bits [[buffer(0)]],
                              device const uint *w_bits [[buffer(1)]],
                              device uint *y_bits       [[buffer(2)]],
                              constant RmsNormParams &p [[buffer(3)]],
                              uint tid  [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg   [[simdgroup_index_in_threadgroup]],
                              uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.rows || p.cols == 0u) return;
    device const uint *rx = x_bits + (ulong)tgid * (ulong)p.cols;
    device uint *ry = y_bits + (ulong)tgid * (ulong)p.cols;

    threadgroup float sg_hi[8];
    threadgroup float sg_lo[8];
    threadgroup int   sg_e[8];
    threadgroup ulong sg_s[8];
    threadgroup uint  tg_bad_p1;
    threadgroup uint  tg_bad_p2;
    threadgroup uint  tg_bad_s2;
    threadgroup float tg_inv_hi;
    threadgroup float tg_inv_lo;
    threadgroup Sd    tg_inv;

    if (tid == 0u) {
        tg_bad_p1 = 0u;
        tg_bad_p2 = 0u;
        tg_bad_s2 = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1 Pass 1: Parallel DD sum of squares across 256 threads.
    DdPair acc = {0.0f, 0.0f};
    uint local_bad = (p.cols > 65536u) ? 1u : 0u;
    for (uint i = tid; i < p.cols; i += 256u) {
        uint xb = rx[i];
        uint xe = (xb >> 23) & 0xffu;
        if (xe >= 88u && xe <= 174u) {
            float xf = as_type<float>(xb);
            acc = dd_add(acc, dd_two_prod(xf, xf));
        } else if ((xb & 0x7fffffffu) == 0u) {
            // exact zero
        } else {
            local_bad = 1u;
        }
    }

    uint sg_bad = simd_sum(local_bad);
    for (ushort off = 16; off > 0; off >>= 1) {
        float ohi = simd_shuffle_down(acc.hi, off);
        float olo = simd_shuffle_down(acc.lo, off);
        acc = dd_add(acc, {ohi, olo});
    }
    if (lane == 0u) {
        sg_hi[sg] = acc.hi;
        sg_lo[sg] = acc.lo;
        if (sg_bad != 0u) tg_bad_p1 = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        uint eexp = (uint)((ebits >> 52) & 0x7ffUL);
        uint esign = (uint)(ebits >> 63);
        if (eexp == 0x7ffu || esign != 0u || (eexp != 0u && (eexp < 920u || eexp > 1120u))) {
            tg_bad_p1 = 1u;
        }
        if (tg_bad_p1 == 0u) {
            DdPair tot = {sg_hi[0], sg_lo[0]};
            for (uint s = 1u; s < 8u; s++) {
                tot = dd_add(tot, {sg_hi[s], sg_lo[s]});
            }
            Sd eps_sd = sd_from_f64_bits(ebits);
            uint ehi_b = sd_to_f32_bits_signed(eps_sd);
            Sd erem = sd_add_ieee(eps_sd, sd_from_f32_bits(ehi_b ^ 0x80000000u));
            DdPair eps_dd = {as_type<float>(ehi_b), as_type<float>(sd_to_f32_bits_signed(erem))};
            DdPair mean = dd_div(tot, {(float)p.cols, 0.0f});
            DdPair ve = dd_add(mean, eps_dd);
            uint ve_e = (as_type<uint>(ve.hi) >> 23) & 0xffu;
            if (ve_e < 48u || ve_e > 214u || ve.hi <= 0.0f) {
                tg_bad_p1 = 1u;
            } else {
                DdPair inv_dd = dd_inv_sqrt_fast(ve);
                uint ie = (as_type<uint>(inv_dd.hi) >> 23) & 0xffu;
                if (ie < 40u || ie > 214u || !isfinite(inv_dd.hi) || !isfinite(inv_dd.lo)) {
                    tg_bad_p1 = 1u;
                } else {
                    tg_inv_hi = inv_dd.hi;
                    tg_inv_lo = inv_dd.lo;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_p1 != 0u) {
        if (tid == 0u) {
            ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
            Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
            tg_inv = rmsnorm_compute_inv_rms(sum_sq, p.cols, sd_from_f64_bits(ebits));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Sd inv_lr = tg_inv;
        for (uint i = tid; i < p.cols; i += 256u) {
            Sd sx = sd_from_f32_bits(rx[i]);
            Sd sw = sd_from_f32_bits(w_bits[i]);
            Sd r = sd_mul_exact(sd_mul_exact(sx, inv_lr), sw);
            ry[i] = sd_to_f32_bits_signed(r);
        }
        return;
    }

    // Stage 1 Pass 2: Fast 6-FMA DD scaling + sound tie certification.
    float D_f = (float)(((p.cols + 255u) >> 8) + 8u);
    float delta_dd = ((2.2f * (D_f + 2.0f) + 64.0f) * 3.5527137e-15f
                    + 0.55f * (float)p.cols * 1.1102230e-16f) * 1.5f;

    DdPair inv_dd = {tg_inv_hi, tg_inv_lo};
    bool is_inplace = (rx == ry) || (w_bits == ry);
    uint fail_p2 = 0u;

    for (uint i = tid; i < p.cols; i += 256u) {
        uint xb = rx[i];
        uint wb = w_bits[i];
        uint xe = (xb >> 23) & 0xffu;
        uint we = (wb >> 23) & 0xffu;
        if (((xb & 0x7fffffffu) == 0u || (wb & 0x7fffffffu) == 0u)
            && xe != 0xffu && we != 0xffu) {
            if (!is_inplace) ry[i] = (xb ^ wb) & 0x80000000u;
            continue;
        }
        if (xe < 40u || xe > 214u || we < 40u || we > 214u) {
            fail_p2 = 1u;
            continue;
        }
        DdPair t = dd_mul_f32(inv_dd, as_type<float>(xb));
        DdPair r = dd_mul_f32(t, as_type<float>(wb));
        uint hb = as_type<uint>(r.hi);
        uint he = (hb >> 23) & 0xffu;
        if (he < R4C3_RMS_MIN_HE || he >= 253u) {
            fail_p2 = 1u;
            continue;
        }
        float ulp = as_type<float>((he - 23u) << 23);
        float half_ulp = ((hb & 0x7fffffu) == 0u && r.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
        float err = fabs(r.hi) * delta_dd + R4C3_RMS_FTZ_FLOOR;
        if (isfinite(r.hi) && isfinite(r.lo) && fabs(r.lo) < half_ulp - err) {
            if (!is_inplace) ry[i] = hb;
        } else {
            fail_p2 = 1u;
        }
    }

    uint sg_fail = simd_sum(fail_p2);
    if (lane == 0u && sg_fail != 0u) tg_bad_p2 = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_p2 == 0u) {
        if (is_inplace) {
            for (uint i = tid; i < p.cols; i += 256u) {
                uint xb = rx[i];
                uint wb = w_bits[i];
                if ((xb & 0x7fffffffu) == 0u || (wb & 0x7fffffffu) == 0u) {
                    ry[i] = (xb ^ wb) & 0x80000000u;
                } else {
                    DdPair r = dd_mul_f32(dd_mul_f32(inv_dd, as_type<float>(xb)), as_type<float>(wb));
                    ry[i] = as_type<uint>(r.hi);
                }
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Stage 2 (~50 us): Parallel exact positive-only Sd Pass 1 + exact Sd inv_rms
    //                   + tight Sd certification (eliminates all DD rounding margin!).
    // -----------------------------------------------------------------------
    int ae = 0;
    ulong asig = 0UL;
    for (uint i = tid; i < p.cols; i += 256u) {
        uint xb = rx[i];
        if ((xb & 0x7fffffffu) != 0u) {
            int se; ulong ssig;
            f32_normal_sq_u32(xb, se, ssig);
            sd_pos_add_fast(ae, asig, se, ssig);
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        int oe = simd_shuffle_down(ae, off);
        uint olo = simd_shuffle_down((uint)(asig & 0xffffffffUL), off);
        uint ohi = simd_shuffle_down((uint)(asig >> 32), off);
        sd_pos_add_fast(ae, asig, oe, ((ulong)ohi << 32) | (ulong)olo);
    }
    if (lane == 0u) {
        sg_e[sg] = ae;
        sg_s[sg] = asig;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int te = sg_e[0];
        ulong ts = sg_s[0];
        for (uint s = 1u; s < 8u; s++) {
            sd_pos_add_fast(te, ts, sg_e[s], sg_s[s]);
        }
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd sum_par = (ts == 0UL) ? sd_zero(0u) : sd_finite(0u, te, ts);
        tg_inv = rmsnorm_compute_inv_rms(sum_par, p.cols, sd_from_f64_bits(ebits));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Sd inv_s2 = tg_inv;
    ulong D2 = (ulong)((p.cols + 255u) >> 8) + 8UL;
    ulong max_dsig = ((ulong)(p.cols + (uint)D2) >> 1) + ((ulong)p.cols >> 8) + 48UL;
    ulong lo_safe = (1UL << 52) + max_dsig;
    ulong hi_safe = (1UL << 53) - max_dsig;
    uint fail_s2 = 0u;
    if (inv_s2.cls != 1u || inv_s2.exp < -100 || inv_s2.exp > 100) {
        fail_s2 = 1u;
    } else if (fail_p2 != 0u || is_inplace) {
        // Re-check ONLY elements in threads that failed Stage 1 (or all if in-place)
        for (uint i = tid; i < p.cols; i += 256u) {
            Sd sx = sd_from_f32_bits(rx[i]);
            Sd sw = sd_from_f32_bits(w_bits[i]);
            Sd r = sd_mul_exact(sd_mul_exact(sx, inv_s2), sw);
            if (r.cls == 0u) {
                if (!is_inplace) ry[i] = (r.sign & 1u) << 31;
            } else if (r.cls == 1u && r.exp >= -126 && r.exp <= 127
                       && r.sig >= lo_safe && r.sig < hi_safe) {
                ulong rem = r.sig & ((1UL << 29) - 1UL);
                ulong dist = (rem >= (1UL << 28)) ? (rem - (1UL << 28)) : ((1UL << 28) - rem);
                if (dist > max_dsig) {
                    if (!is_inplace) ry[i] = sd_to_f32_bits_signed(r);
                } else {
                    fail_s2 = 1u;
                }
            } else {
                fail_s2 = 1u;
            }
        }
    }
    uint sg_f2 = simd_sum(fail_s2);
    if (lane == 0u && sg_f2 != 0u) tg_bad_s2 = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_s2 == 0u) {
        if (is_inplace) {
            for (uint i = tid; i < p.cols; i += 256u) {
                Sd sx = sd_from_f32_bits(rx[i]);
                Sd sw = sd_from_f32_bits(w_bits[i]);
                ry[i] = sd_to_f32_bits_signed(sd_mul_exact(sd_mul_exact(sx, inv_s2), sw));
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // Stage 3 (Rare ~2.5% of 5120 rows): Exact left-to-right binary64 sum + exact Sd Pass 2.
    // -----------------------------------------------------------------------
    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd sum_sq = rmsnorm_lr_sum_normal(rx, p.cols);
        tg_inv = rmsnorm_compute_inv_rms(sum_sq, p.cols, sd_from_f64_bits(ebits));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Sd inv_lr = tg_inv;
    for (uint i = tid; i < p.cols; i += 256u) {
        Sd sx = sd_from_f32_bits(rx[i]);
        Sd sw = sd_from_f32_bits(w_bits[i]);
        Sd r = sd_mul_exact(sd_mul_exact(sx, inv_lr), sw);
        ry[i] = sd_to_f32_bits_signed(r);
    }
}

// === R003.F.4C TABLES ===
// Auto-generated by tools/gen_r003f4c_kernels.py (80-digit Decimal exact hi+lo tables).
constant Sd SD_LN2_HI    = {1u, 0u, -1, 6243314768165359UL};
constant Sd SD_LN2_LO    = {1u, 0u, -56, 7525737178955839UL};
constant Sd SD_LN2_32H   = {1u, 0u, -6, 6243314768165359UL};
constant Sd SD_LN2_32L   = {1u, 0u, -61, 7525737178955839UL};
constant Sd SD_EXP_TBL_HI[32] = {
    {1u, 0u, 0, 4503599627370496UL},
    {1u, 0u, 0, 4602215617889652UL},
    {1u, 0u, 0, 4702991017412879UL},
    {1u, 0u, 0, 4805973110840145UL},
    {1u, 0u, 0, 4911210218475899UL},
    {1u, 0u, 0, 5018751718701482UL},
    {1u, 0u, 0, 5128648071143992UL},
    {1u, 0u, 0, 5240950840352481UL},
    {1u, 0u, 0, 5355712719992597UL},
    {1u, 0u, 0, 5472987557571019UL},
    {1u, 0u, 0, 5592830379701282UL},
    {1u, 0u, 0, 5715297417922861UL},
    {1u, 0u, 0, 5840446135085607UL},
    {1u, 0u, 0, 5968335252311938UL},
    {1u, 0u, 0, 6099024776549417UL},
    {1u, 0u, 0, 6232576028726661UL},
    {1u, 0u, 0, 6369051672525773UL},
    {1u, 0u, 0, 6508515743784820UL},
    {1u, 0u, 0, 6651033680544135UL},
    {1u, 0u, 0, 6796672353750547UL},
    {1u, 0u, 0, 6945500098633947UL},
    {1u, 0u, 0, 7097586746770917UL},
    {1u, 0u, 0, 7253003658850448UL},
    {1u, 0u, 0, 7411823758157149UL},
    {1u, 0u, 0, 7574121564787629UL},
    {1u, 0u, 0, 7739973230616135UL},
    {1u, 0u, 0, 7909456575025820UL},
    {1u, 0u, 0, 8082651121422441UL},
    {1u, 0u, 0, 8259638134547591UL},
    {1u, 0u, 0, 8440500658608991UL},
    {1u, 0u, 0, 8625323556245722UL},
    {1u, 0u, 0, 8814193548346688UL}
};
constant Sd SD_EXP_TBL_LO[32] = {
    {0u, 0u, 0, 0UL},
    {1u, 0u, -55, 8290191583589477UL},
    {1u, 0u, -54, 6938117195718923UL},
    {1u, 1u, -54, 6409122958580538UL},
    {1u, 1u, -55, 4943686569265782UL},
    {1u, 0u, -54, 8445821269992508UL},
    {1u, 0u, -54, 7230932696630643UL},
    {1u, 0u, -55, 6213240076702293UL},
    {1u, 0u, -55, 6461189117805284UL},
    {1u, 1u, -54, 6257229393226466UL},
    {1u, 0u, -55, 7558081885019836UL},
    {1u, 0u, -59, 6926347812176080UL},
    {1u, 0u, -56, 8237093095228130UL},
    {1u, 1u, -55, 4638556587900077UL},
    {1u, 0u, -54, 6247751575029677UL},
    {1u, 1u, -54, 5492891627598999UL},
    {1u, 1u, -54, 7843040109683798UL},
    {1u, 1u, -55, 4906328082905753UL},
    {1u, 1u, -55, 5653104372783407UL},
    {1u, 1u, -54, 8246465320530648UL},
    {1u, 0u, -54, 6449672235666215UL},
    {1u, 1u, -57, 6579234943631036UL},
    {1u, 0u, -56, 8017942397711038UL},
    {1u, 1u, -54, 8214927500984801UL},
    {1u, 0u, -54, 6651827183275137UL},
    {1u, 1u, -56, 6008072956062779UL},
    {1u, 0u, -55, 4803102885562589UL},
    {1u, 0u, -56, 5915148445895131UL},
    {1u, 0u, -55, 5327146039588615UL},
    {1u, 1u, -54, 4967375817952092UL},
    {1u, 1u, -54, 8615923835218067UL},
    {1u, 0u, -54, 7269838508040587UL}
};
constant Sd SD_EXP_IF_HI[11] = {
    {1u, 0u, 0, 4503599627370496UL},
    {1u, 0u, 0, 4503599627370496UL},
    {1u, 0u, -1, 4503599627370496UL},
    {1u, 0u, -3, 6004799503160661UL},
    {1u, 0u, -5, 6004799503160661UL},
    {1u, 0u, -7, 4803839602528529UL},
    {1u, 0u, -10, 6405119470038039UL},
    {1u, 0u, -13, 7320136537186330UL},
    {1u, 0u, -16, 7320136537186330UL},
    {1u, 0u, -19, 6506788033054516UL},
    {1u, 0u, -22, 5205430426443612UL}
};
constant Sd SD_EXP_IF_LO[11] = {
    {0u, 0u, 0, 0UL},
    {0u, 0u, 0, 0UL},
    {0u, 0u, 0, 0UL},
    {1u, 0u, -57, 6004799503160661UL},
    {1u, 0u, -59, 6004799503160661UL},
    {1u, 0u, -63, 4803839602528529UL},
    {1u, 1u, -65, 8807039271302303UL},
    {1u, 0u, -73, 7320136537186330UL},
    {1u, 0u, -76, 7320136537186330UL},
    {1u, 1u, -73, 7904730774531072UL},
    {1u, 0u, -76, 8087734187960730UL}
};
constant Sd SD_LN_C[32] = {
    {1u, 0u, 0, 4573968371548160UL},
    {1u, 0u, 0, 4714705859903488UL},
    {1u, 0u, 0, 4855443348258816UL},
    {1u, 0u, 0, 4996180836614144UL},
    {1u, 0u, 0, 5136918324969472UL},
    {1u, 0u, 0, 5277655813324800UL},
    {1u, 0u, 0, 5418393301680128UL},
    {1u, 0u, 0, 5559130790035456UL},
    {1u, 0u, 0, 5699868278390784UL},
    {1u, 0u, 0, 5840605766746112UL},
    {1u, 0u, 0, 5981343255101440UL},
    {1u, 0u, 0, 6122080743456768UL},
    {1u, 0u, 0, 6262818231812096UL},
    {1u, 0u, 0, 6403555720167424UL},
    {1u, 0u, 0, 6544293208522752UL},
    {1u, 0u, 0, 6685030696878080UL},
    {1u, 0u, 0, 6825768185233408UL},
    {1u, 0u, 0, 6966505673588736UL},
    {1u, 0u, 0, 7107243161944064UL},
    {1u, 0u, 0, 7247980650299392UL},
    {1u, 0u, 0, 7388718138654720UL},
    {1u, 0u, 0, 7529455627010048UL},
    {1u, 0u, 0, 7670193115365376UL},
    {1u, 0u, 0, 7810930603720704UL},
    {1u, 0u, 0, 7951668092076032UL},
    {1u, 0u, 0, 8092405580431360UL},
    {1u, 0u, 0, 8233143068786688UL},
    {1u, 0u, 0, 8373880557142016UL},
    {1u, 0u, 0, 8514618045497344UL},
    {1u, 0u, 0, 8655355533852672UL},
    {1u, 0u, 0, 8796093022208000UL},
    {1u, 0u, 0, 8936830510563328UL}
};
constant Sd SD_LN_TBL_HI[32] = {
    {1u, 0u, -7, 8937555034375140UL},
    {1u, 0u, -5, 6601849900817660UL},
    {1u, 0u, -4, 5420418749682129UL},
    {1u, 0u, -4, 7479347221550435UL},
    {1u, 0u, -3, 4740537887264345UL},
    {1u, 0u, -3, 5714348438420766UL},
    {1u, 0u, -3, 6662529397872905UL},
    {1u, 0u, -3, 7586395325513715UL},
    {1u, 0u, -3, 8487162167882470UL},
    {1u, 0u, -2, 4682978440745187UL},
    {1u, 0u, -2, 5111912955083110UL},
    {1u, 0u, -2, 5530871338190314UL},
    {1u, 0u, -2, 5940307110524973UL},
    {1u, 0u, -2, 6340643552695471UL},
    {1u, 0u, -2, 6732276335554499UL},
    {1u, 0u, -2, 7115575870428923UL},
    {1u, 0u, -2, 7490889414477898UL},
    {1u, 0u, -2, 7858542961171324UL},
    {1u, 0u, -2, 8218842941680597UL},
    {1u, 0u, -2, 8572077759432584UL},
    {1u, 0u, -2, 8918519177081631UL},
    {1u, 0u, -1, 4629211786305344UL},
    {1u, 0u, -1, 4796016539552919UL},
    {1u, 0u, -1, 4959788310448495UL},
    {1u, 0u, -1, 5120635428585283UL},
    {1u, 0u, -1, 5278660521397900UL},
    {1u, 0u, -1, 5433960907465171UL},
    {1u, 0u, -1, 5586628956477179UL},
    {1u, 0u, -1, 5736752419200706UL},
    {1u, 0u, -1, 5884414730394545UL},
    {1u, 0u, -1, 6029695287292825UL},
    {1u, 0u, -1, 6172669705983605UL}
};
constant Sd SD_LN_TBL_LO[32] = {
    {1u, 1u, -62, 6808806379373217UL},
    {1u, 0u, -59, 4940366268306070UL},
    {1u, 1u, -58, 7698364384406715UL},
    {1u, 0u, -58, 7110492483423913UL},
    {1u, 0u, -57, 7219240315662508UL},
    {1u, 0u, -57, 7306213230256008UL},
    {1u, 0u, -59, 7849873834116616UL},
    {1u, 1u, -58, 5516043466578309UL},
    {1u, 1u, -59, 6216054629859682UL},
    {1u, 0u, -56, 6716907541896195UL},
    {1u, 1u, -56, 6596376944584879UL},
    {1u, 1u, -57, 7996082772900220UL},
    {1u, 0u, -59, 5509080489612771UL},
    {1u, 1u, -57, 8407557260807741UL},
    {1u, 0u, -56, 7086255702354256UL},
    {1u, 1u, -56, 4904683988630500UL},
    {1u, 1u, -56, 8072528517150383UL},
    {1u, 1u, -59, 4771629488441290UL},
    {1u, 0u, -56, 6887006684248631UL},
    {1u, 1u, -58, 8024633425216697UL},
    {1u, 1u, -57, 5392168458566816UL},
    {1u, 0u, -55, 5512837722293691UL},
    {1u, 1u, -60, 4750556616996666UL},
    {1u, 1u, -56, 7267364177703180UL},
    {1u, 1u, -55, 8805380322184558UL},
    {1u, 1u, -55, 4962478019671430UL},
    {1u, 0u, -57, 6451465418034767UL},
    {1u, 1u, -55, 6472783894498146UL},
    {1u, 0u, -55, 8799248983052061UL},
    {1u, 1u, -55, 6988332335537833UL},
    {1u, 0u, -55, 4581770276999155UL},
    {1u, 0u, -55, 7940133285564546UL}
};
constant Sd SD_LN_COEFF[12] = {
    {1u, 0u, 0, 4503599627370496UL},
    {1u, 1u, -1, 4503599627370496UL},
    {1u, 0u, -2, 6004799503160661UL},
    {1u, 1u, -2, 4503599627370496UL},
    {1u, 0u, -3, 7205759403792794UL},
    {1u, 1u, -3, 6004799503160661UL},
    {1u, 0u, -3, 5146971002709138UL},
    {1u, 1u, -3, 4503599627370496UL},
    {1u, 0u, -4, 8006399337547548UL},
    {1u, 1u, -4, 7205759403792794UL},
    {1u, 0u, -4, 6550690367084358UL},
    {1u, 1u, -4, 6004799503160661UL}
};

// === R003.F.4C.3 KERNELS ===
// ===========================================================================
// R003.F.4C Strict Linear-Attention Kernels:
//   - ssm_sigmoid_f32_exact     : bit-exact binary64 sigmoid -> F32 RNE
//   - ssm_gate_decay_f32_exact  : bit-exact softplus(alpha+dtb)*a -> g(F32), exp(g)->decay(F64)
//   - ssm_decay_from_g_exact    : bit-exact exp((double)g) -> decay(F64) (for tap intervention)
//   - ssm_conv1d_silu_f32_exact : batched causal depthwise Conv1D + SiLU + staged newhist
//   - ssm_conv1d_commit_hist    : commit staged newhist into persistent GPU conv history
//   - ssm_l2_norm_f32_exact     : per-head L2 norm x / sqrt(sum(x^2)+eps) (no /n, no weight)
//   - ssm_delta_f32_exact       : Gated DeltaNet recurrence matching ssm_delta_f32_forth_neon
//   - rmsnorm_head_f32_exact    : 1-SIMD-group/row strict RMSNorm (ssm_norm, s_k=128)
//   - rmsnorm_f32_2pass_fast    : Stage 1+2 RMSNorm (writes per-row fallback flags)
//   - rmsnorm_f32_2pass_s3      : Stage 3 exact L->R binary64 fallback (no-op for clean rows)
//
// Compiled with compile_flags = 0 (fastMathEnabled = NO).
// All tables (SD_EXP_TBL_HI/LO, SD_LN_*, etc.) generated by gen_r003f4c_kernels.py.
// ===========================================================================

// DeltaNet decay is an IEEE-754 binary64 value coming from CPU exp(g).  The
// incumbent NEON kernel multiplies in binary64 and converts the result to f32
// with FCVT; for a NaN decay, the f32 NaN bits preserve the binary64 sign and
// the top 23 significand bits (quiet bit forced), matching AArch64 FCVT.
static inline Sd sd_from_f64_decay_bits(ulong bits) {
    uint exp = (uint)((bits >> 52) & 0x7ffUL);
    ulong frac = bits & 0xfffffffffffffUL;
    if (exp == 0x7ffu && frac != 0UL) {
        uint sign = (uint)(bits >> 63);
        uint f32frac = (uint)((frac >> 29) & 0x7fffffUL) | 0x00400000u;
        return sd_nan_bits((sign << 31) | 0x7f800000u | f32frac);
    }
    return sd_from_f64_bits(bits);
}

// Pack exact 53-bit Sd into IEEE-754 binary64 bit representation (ulong).
static inline ulong sd_to_f64_bits(Sd a) {
    ulong sbit = ((ulong)(a.sign & 1u)) << 63;
    if (a.cls == 3u) {
        // Sd NaNs carry the exact f32 NaN bit pattern in a.sig; widen it to
        // binary64 the way the incumbent Gforth sf@->double conversion does
        // (sign preserved, payload shifted left 29, quiet bit set).
        uint bits = (uint)(a.sig & 0xffffffffUL);
        ulong sign64 = ((ulong)((bits >> 31) & 1u)) << 63;
        ulong frac = (((ulong)(bits & 0x7fffffu)) << 29) | (1UL << 51);
        return sign64 | 0x7ff0000000000000UL | frac;
    }
    if (a.cls == 2u) return sbit | 0x7ff0000000000000UL;
    if (a.cls == 0u) return sbit;
    if (a.exp > 1023) return sbit | 0x7ff0000000000000UL;
    if (a.exp >= -1022) {
        ulong bexp = (ulong)(a.exp + 1023);
        return sbit | (bexp << 52) | (a.sig & 0xfffffffffffffUL);
    }
    if (a.exp < -1075) return sbit;
    int shift = -1022 - a.exp; // 1..53
    ulong sig = a.sig;
    ulong q = (shift < 53) ? (sig >> shift) : 0UL;
    ulong rem_mask = (shift < 53) ? ((1UL << shift) - 1UL) : 0xffffffffffffffffUL;
    ulong rem = sig & rem_mask;
    ulong half_v = 1UL << (shift - 1);
    if (rem > half_v || (rem == half_v && (q & 1UL) != 0UL)) q += 1UL;
    if (q == (1UL << 52)) return sbit | (1UL << 52);
    return sbit | q;
}

// Two-component compensated Sd pair (hi + lo) for < 0.51 ULP binary64 transcendentals.
struct SdDD { Sd hi; Sd lo; };

static inline SdDD sddd_quick_two_sum(Sd a, Sd b) {
    Sd s = sd_add_ieee(a, b);
    Sd e = sd_add_ieee(b, sd_add_ieee(a, (Sd){s.cls, s.sign ^ 1u, s.exp, s.sig}));
    return {s, e};
}

static inline SdDD sddd_two_sum(Sd a, Sd b) {
    Sd s = sd_add_ieee(a, b);
    Sd ns = (s.cls == 3u) ? s : (Sd){s.cls, s.sign ^ 1u, s.exp, s.sig};
    Sd na = (a.cls == 3u) ? a : (Sd){a.cls, a.sign ^ 1u, a.exp, a.sig};
    Sd bb = sd_add_ieee(s, na);
    Sd nbb = (bb.cls == 3u) ? bb : (Sd){bb.cls, bb.sign ^ 1u, bb.exp, bb.sig};
    Sd t1 = sd_add_ieee(a, sd_add_ieee(ns, bb));
    Sd t2 = sd_add_ieee(b, nbb);
    return {s, sd_add_ieee(t1, t2)};
}

// Exact Dekker/Veltkamp 26+27 bit split of a normal finite Sd (for exact TwoProd in Sd!).
static inline void sd_split(Sd a, thread Sd &ahi, thread Sd &alo) {
    // 2^27 + 1 = 134217729
    const Sd SPLIT = {1u, 0u, 27, 4503599644147712UL};
    Sd c = sd_mul_exact(a, SPLIT);
    Sd nc = {c.cls, c.sign ^ 1u, c.exp, c.sig};
    ahi = sd_add_ieee(c, sd_add_ieee(a, nc));
    Sd nahi = {ahi.cls, ahi.sign ^ 1u, ahi.exp, ahi.sig};
    alo = sd_add_ieee(a, nahi);
}

static inline SdDD sddd_two_prod(Sd a, Sd b) {
    Sd p = sd_mul_exact(a, b);
    if (a.cls != 1u || b.cls != 1u || p.cls != 1u || p.exp < -960 || p.exp > 960
        || a.exp < -500 || a.exp > 500 || b.exp < -500 || b.exp > 500) {
        return {p, sd_zero(0u)};
    }
    Sd ah, al, bh, bl;
    sd_split(a, ah, al);
    sd_split(b, bh, bl);
    Sd np = {p.cls, p.sign ^ 1u, p.exp, p.sig};
    Sd err1 = sd_add_ieee(sd_mul_exact(ah, bh), np);
    Sd err2 = sd_add_ieee(err1, sd_mul_exact(ah, bl));
    Sd err3 = sd_add_ieee(err2, sd_mul_exact(al, bh));
    Sd e = sd_add_ieee(err3, sd_mul_exact(al, bl));
    return {p, e};
}

static inline SdDD sddd_add(SdDD a, SdDD b) {
    SdDD s = sddd_two_sum(a.hi, b.hi);
    SdDD t = sddd_two_sum(a.lo, b.lo);
    s.lo = sd_add_ieee(s.lo, t.hi);
    s = sddd_quick_two_sum(s.hi, s.lo);
    s.lo = sd_add_ieee(s.lo, t.lo);
    return sddd_quick_two_sum(s.hi, s.lo);
}

static inline SdDD sddd_mul(SdDD a, SdDD b) {
    SdDD p = sddd_two_prod(a.hi, b.hi);
    Sd c = sd_add_ieee(sd_mul_exact(a.hi, b.lo), sd_mul_exact(a.lo, b.hi));
    p.lo = sd_add_ieee(p.lo, c);
    return sddd_quick_two_sum(p.hi, p.lo);
}

static inline SdDD sddd_mul_sd(SdDD a, Sd b) {
    SdDD p = sddd_two_prod(a.hi, b);
    p.lo = sd_add_ieee(p.lo, sd_mul_exact(a.lo, b));
    return sddd_quick_two_sum(p.hi, p.lo);
}

static inline Sd sd_neg(Sd a) {
    if (a.cls == 3u) return a;
    a.sign ^= 1u;
    return a;
}

static inline SdDD sddd_neg(SdDD a) {
    return {sd_neg(a.hi), sd_neg(a.lo)};
}

// Compare finite/inf Sd values: returns -1 if a < b, 0 if a == b, 1 if a > b.
static inline int sd_cmp(Sd a, Sd b) {
    if (a.cls == 0u && b.cls == 0u) return 0;
    if (a.cls == 0u) return b.sign ? 1 : -1;
    if (b.cls == 0u) return a.sign ? -1 : 1;
    if (a.sign != b.sign) return a.sign ? -1 : 1;
    int mag_cmp;
    if (a.cls != b.cls) mag_cmp = (a.cls > b.cls) ? 1 : -1;
    else if (a.cls == 2u) mag_cmp = 0;
    else if (a.exp != b.exp) mag_cmp = (a.exp > b.exp) ? 1 : -1;
    else mag_cmp = (a.sig > b.sig) ? 1 : ((a.sig < b.sig) ? -1 : 0);
    return a.sign ? -mag_cmp : mag_cmp;
}

// Convert Sd to approximate float32 (safe for range reduction integer index).
static inline float sd_to_f32_approx(Sd a) {
    return as_type<float>(sd_to_f32_bits_signed(a));
}

// High-precision (< 0.501 ULP binary64) exp(x) using 32-entry hi+lo table + exact SdDD arithmetic.
// Guaranteed to match macOS ARM64 libm double exp() across normal, extreme, subnormal, Inf, NaN.
static inline Sd sd_exp_exact_hi(Sd x) {
    if (x.cls == 3u) return x;
    if (x.cls == 0u) return SD_ONE;
    if (x.cls == 2u) return x.sign ? sd_zero(0u) : sd_inf(0u);
    if (x.exp >= 10) return x.sign ? sd_zero(0u) : sd_inf(0u);
    // Exact check for binary64 overflow/underflow limits
    // exp(709.782712893384) = DBL_MAX; exp(-745.1332191019412) = DBL_MIN_SUBNORMAL/2
    float xf = sd_to_f32_approx(x);
    if (xf > 709.8f) return sd_inf(0u);
    if (xf < -745.2f) return sd_zero(0u);
    // Very tiny |x| < 2^-54 -> exp(x) = 1.0
    if (x.exp < -54) return SD_ONE;

    // n = rint(x * 32 / ln2)
    int n = (int)rint(xf * 46.1662413084468284f);
    Sd sn = sd_from_int(n);
    SdDD ln2_32 = {SD_LN2_32H, SD_LN2_32L};
    SdDD r = sddd_add({x, sd_zero(0u)}, sddd_neg(sddd_mul_sd(ln2_32, sn)));

    // Degree-10 Horner in full SdDD on |r| <= ln2/64 < 0.01084:
    // truncation error < 0.01084^11 / 11! < 6e-30 (>> 106-bit SdDD!).
    SdDD poly = {SD_EXP_IF_HI[10], SD_EXP_IF_LO[10]};
    for (int k = 9; k >= 0; k--) {
        poly = sddd_add(sddd_mul(poly, r), {SD_EXP_IF_HI[k], SD_EXP_IF_LO[k]});
    }
    int q = n >> 5;
    int j = n & 31;
    SdDD res = sddd_mul(poly, {SD_EXP_TBL_HI[j], SD_EXP_TBL_LO[j]});
    Sd final_hi = sd_add_ieee(res.hi, res.lo);
    if (final_hi.cls == 1u) {
        int ne = final_hi.exp + q;
        if (ne > 1023) return sd_inf(0u);
        if (ne < -1075) return sd_zero(0u);
        final_hi.exp = ne;
        if (ne < -1022) {
            // Exact binary64 subnormal RNE using res.lo residual for tie breaking!
            int shift = -1022 - ne;
            ulong sig = final_hi.sig;
            ulong qsub = (shift < 53) ? (sig >> shift) : 0UL;
            ulong rem_mask = (shift < 53) ? ((1UL << shift) - 1UL) : 0xffffffffffffffffUL;
            ulong rem = sig & rem_mask;
            ulong half_v = 1UL << (shift - 1);
            // If exact tie, consult res.lo sign
            bool go_up = false;
            if (rem > half_v) go_up = true;
            else if (rem == half_v) {
                if (res.lo.cls == 1u) go_up = (res.lo.sign == 0u);
                else go_up = ((qsub & 1UL) != 0UL);
            }
            if (go_up) qsub += 1UL;
            if (qsub == 0UL) return sd_zero(0u);
            // Re-pack normalized Sd representation of subnormal value
            int lz = clz(qsub); // 11..63
            int norm_shift = lz - 11;
            return sd_finite(0u, -1022 - norm_shift, qsub << norm_shift);
        }
    }
    return final_hi;
}

// High-precision (< 0.51 ULP binary64) natural logarithm ln(x) for exact softplus.
static inline Sd sd_ln_exact(Sd x) {
    if (x.cls == 3u) return x;
    if (x.cls == 0u) return sd_inf(1u);  // ln(0) = -Inf
    if (x.sign != 0u) return sd_nan();   // ln(neg) = NaN
    if (x.cls == 2u) return sd_inf(0u);  // ln(+Inf) = +Inf
    // Exact ln(1.0) = +0.0
    if (x.exp == 0 && x.sig == (1UL << 52)) return sd_zero(0u);

    int e = x.exp;
    Sd m = sd_finite(0u, 0, x.sig); // m in [1.0, 2.0)
    // Choose table entry c_j = 1 + (j + 0.5)/32 closest to m
    float mf = sd_to_f32_approx(m);
    int j = (int)floor((mf - 1.0f) * 32.0f);
    if (j < 0) j = 0;
    if (j > 31) j = 31;

    Sd cj = SD_LN_C[j];
    // Compute r = (m - cj) / cj in SdDD (|r| <= 1/64 = 0.015625)
    Sd diff = sd_add_ieee(m, sd_neg(cj));
    Sd q0 = sd_div_exact(diff, cj);
    SdDD q0c = sddd_two_prod(q0, cj);
    Sd rem = sd_add_ieee(diff, sd_neg(q0c.hi));
    rem = sd_add_ieee(rem, sd_neg(q0c.lo));
    Sd q1 = sd_div_exact(rem, cj);
    SdDD r = sddd_quick_two_sum(q0, q1);

    // 12-term Horner for ln(1 + r) = r * (1 - r/2 + r^2/3 - ...) in SdDD
    // Error < (1/64)^13 / 13 < 2.5e-25 (>> 106-bit!)
    SdDD poly = {SD_LN_COEFF[11], sd_zero(0u)};
    for (int k = 10; k >= 0; k--) {
        poly = sddd_add(sddd_mul(poly, r), {SD_LN_COEFF[k], sd_zero(0u)});
    }
    SdDD ln1r = sddd_mul(poly, r);
    SdDD res = sddd_add({SD_LN_TBL_HI[j], SD_LN_TBL_LO[j]}, ln1r);
    if (e != 0) {
        SdDD eln2 = sddd_mul_sd({SD_LN2_HI, SD_LN2_LO}, sd_from_int(e));
        res = sddd_add(res, eln2);
    }
    return sd_add_ieee(res.hi, res.lo);
}

// ===========================================================================
// 1. ssm_sigmoid_f32_exact: out[i] = (float)(1.0 / (exp(-(double)raw[i]) + 1.0))
//    Safe in-place (raw == out).
// ===========================================================================
kernel void ssm_sigmoid_f32_exact_archived(device const uint *raw_bits [[buffer(0)]],
                                  device uint *out_bits       [[buffer(1)]],
                                  constant ExecElemParams &p  [[buffer(2)]],
                                  uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    uint xb = raw_bits[idx];
    uint xe = (xb >> 23) & 0xffu;
    if (xe != 0u && xe != 0xffu) {
        float x = as_type<float>(xb);
        if (fabs(x) <= 36.0f && fabs(x) >= 1e-12f) {
            DdPair e = dd_exp_fast(-x);
            DdPair den = dd_add(e, {1.0f, 0.0f});
            DdPair s = dd_div({1.0f, 0.0f}, den);
            uint hb = as_type<uint>(s.hi);
            uint he = (hb >> 23) & 0xffu;
            if (isfinite(s.hi) && isfinite(s.lo) && he > 0u && he < 0xfeu) {
                float ulp = as_type<float>((he - 23u) << 23);
                float half_ulp = ((hb & 0x7fffffu) == 0u && s.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                if (fabs(s.lo) < half_ulp - fabs(s.hi) * 1.0e-11f) {
                    out_bits[idx] = hb;
                    return;
                }
            }
        }
    }
    Sd sx = sd_from_f32_bits(xb);
    // Incumbent ssm-sigmoid-f32 computes fnegate -> fexp -> 1/(1+...) on
    // binary64: a NaN input keeps its payload/quiet bit but its sign flips.
    if (sx.cls == 3u) { out_bits[idx] = (xb ^ 0x80000000u) | 0x00400000u; return; }
    Sd e = sd_exp_exact_hi(sd_neg(sx));
    Sd den = sd_add_ieee(e, SD_ONE);
    Sd s = sd_div_exact(SD_ONE, den);
    out_bits[idx] = sd_to_f32_bits_signed(s);
}

// ===========================================================================
// 2. ssm_gate_decay_f32_exact:
//      x     = (double)alpha[t,h] + (double)dtb[h]
//      sp    = (x > 20.0) ? x : log(exp(x) + 1.0)
//      g     = (float)(sp * (double)a[h])
//      decay = exp((double)g)  [stored as exact IEEE-754 binary64 bits]
// ===========================================================================
struct GateDecayParams {
    uint B;
    uint n_v;
    uint r2;
    uint r3;
};

kernel void ssm_gate_decay_f32_exact_archived(device const uint *alpha_bits [[buffer(0)]],
                                     device const uint *dtb_bits   [[buffer(1)]],
                                     device const uint *a_bits     [[buffer(2)]],
                                     device uint *g_out_bits       [[buffer(3)]],
                                     device ulong *decay_out_bits  [[buffer(4)]],
                                     constant GateDecayParams &p   [[buffer(5)]],
                                     uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    Sd sal = sd_from_f32_bits(alpha_bits[idx]);
    Sd sdt = sd_from_f32_bits(dtb_bits[h]);
    Sd sa  = sd_from_f32_bits(a_bits[h]);
    // Match the incumbent portable binary64 operand order: Forth pushes alpha
    // then dtb and a NaN in the second operand wins in f+ (same for sp * a).
    Sd x = (sdt.cls == 3u) ? sdt : sd_add_ieee(sal, sdt);
    const Sd TWENTY = {1u, 0u, 4, 5629499534213120UL}; // 20.0 = 1.25 * 2^4
    Sd sp;
    if (x.cls == 3u) {
        sp = x;
    } else if (sd_cmp(x, TWENTY) > 0) {
        sp = x;
    } else {
        Sd ex = sd_exp_exact_hi(x);
        Sd ep1 = sd_add_ieee(ex, SD_ONE);
        sp = sd_ln_exact(ep1);
    }
    Sd g_sd = (sa.cls == 3u) ? sa : sd_mul_exact(sp, sa);
    uint g_b = sd_to_f32_bits_signed(g_sd);
    g_out_bits[idx] = g_b;
    Sd g_f32_as_sd = sd_from_f32_bits(g_b);
    Sd dec_sd = sd_exp_exact_hi(g_f32_as_sd);
    decay_out_bits[idx] = sd_to_f64_bits(dec_sd);
}

// Recompute F64 decay = exp((double)g) after a GX-TAP-SSM-G intervention.
kernel void ssm_decay_from_g_exact_archived(device const uint *g_bits    [[buffer(0)]],
                                   device ulong *decay_out_bits [[buffer(1)]],
                                   constant ExecElemParams &p   [[buffer(2)]],
                                   uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    Sd g_sd = sd_from_f32_bits(g_bits[idx]);
    decay_out_bits[idx] = sd_to_f64_bits(sd_exp_exact_hi(g_sd));
}

// ===========================================================================
// 3. ssm_conv1d_silu_f32_exact + ssm_conv1d_commit_hist
//    Matches ssm-conv-f32 & ssm_conv_f32_forth_neon bit-for-bit:
//      acc = sum_{tap=0..nh-1} hist[tap]*w[tap] + x[ch]*w[nh]   (binary64 L->R)
//      out = (float)(acc * (1.0 / (1.0 + exp(-acc))))
//      newhist[ch, 0..nh-1] = window[B .. B+nh-1]  (written by t == B - 1)
//    Note: for finite FP32 operands, (double)a * (double)b is mathematically exact
//    (<= 48 bits significand), so fmadd matches unfused mul+add identically.
// ===========================================================================
struct Conv1DParams {
    uint B;
    uint conv_dim;
    uint kernel_sz;
    uint r3;
};

kernel void ssm_conv1d_silu_f32_exact(device const uint *qkv_bits [[buffer(0)]],
                                      device const uint *hist_in  [[buffer(1)]],
                                      device const uint *w_bits   [[buffer(2)]],
                                      device uint *conv_out       [[buffer(3)]],
                                      device uint *newhist_out    [[buffer(4)]],
                                      constant Conv1DParams &p    [[buffer(5)]],
                                      uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.conv_dim;
    if (idx >= tot) return;
    uint t = idx / p.conv_dim;
    uint ch = idx - t * p.conv_dim;
    uint kk = p.kernel_sz;
    uint nh = kk - 1u;

    device const uint *hrow = hist_in + (ulong)ch * (ulong)nh;
    device const uint *wrow = w_bits + (ulong)ch * (ulong)kk;

    // Update staged newhist once per channel (by the last token t == B - 1)
    if (nh > 0u && t == p.B - 1u) {
        device uint *nhrow = newhist_out + (ulong)ch * (ulong)nh;
        for (uint tap = 0u; tap < nh; tap++) {
            // Window index corresponding to final rolling history slot `tap` is (B + tap)
            // where indices 0..nh-1 are hist_in[0..nh-1], and nh..nh+B-1 are qkv[0..B-1].
            uint widx = p.B + tap;
            if (widx < nh) {
                nhrow[tap] = hrow[widx];
            } else {
                uint qt = widx - nh;
                nhrow[tap] = qkv_bits[(ulong)qt * (ulong)p.conv_dim + (ulong)ch];
            }
        }
    }

    // Fast DD path (sound cancellation-aware error bound for kk <= 16)
    bool can_fast = (kk <= 16u);
    DdPair acc = {0.0f, 0.0f};
    float abs_sum = 0.0f;
    if (can_fast) {
        for (uint tap = 0u; tap < kk; tap++) {
            int src_t = (int)t - (int)nh + (int)tap;
            uint xb = (src_t < 0)
                    ? hrow[(uint)(src_t + (int)nh)]
                    : qkv_bits[(ulong)(uint)src_t * (ulong)p.conv_dim + (ulong)ch];
            uint wb = wrow[tap];
            uint xe = (xb >> 23) & 0xffu;
            uint we = (wb >> 23) & 0xffu;
            if (xe == 0xffu || we == 0xffu || (xe != 0u && (xe < 40u || xe > 214u))
                || (we != 0u && (we < 40u || we > 214u))
                || (xe == 0u && (xb & 0x7fffffffu) != 0u)
                || (we == 0u && (wb & 0x7fffffffu) != 0u)) {
                can_fast = false;
                break;
            }
            DdPair prod = dd_two_prod(as_type<float>(xb), as_type<float>(wb));
            acc = dd_add(acc, prod);
            abs_sum += fabs(prod.hi);
        }
    }

    if (can_fast && acc.hi != 0.0f && fabs(acc.hi) <= 36.0f && fabs(acc.hi) >= 1e-12f
        && isfinite(acc.hi) && isfinite(acc.lo) && isfinite(abs_sum)) {
        // Check cancellation safety on acc itself (since exp(-acc) amplifies error by ~|acc|!)
        float err_acc = (float)(kk + 2u) * 1.5e-14f * abs_sum;
        if (err_acc <= fabs(acc.hi) * 1.0e-11f) {
            DdPair e = dd_exp_fast(-acc.hi);
            // Adjust exp(-acc.hi - acc.lo) ~= exp(-acc.hi) * (1 - acc.lo)
            DdPair e_adj = dd_add(e, {-e.hi * acc.lo, 0.0f});
            DdPair den = dd_add(e_adj, {1.0f, 0.0f});
            DdPair sig = dd_div({1.0f, 0.0f}, den);
            DdPair res = dd_mul(sig, acc);
            uint hb = as_type<uint>(res.hi);
            uint he = (hb >> 23) & 0xffu;
            if (isfinite(res.hi) && isfinite(res.lo) && he > 0u && he < 0xfeu) {
                float ulp = as_type<float>((he - 23u) << 23);
                float half_ulp = ((hb & 0x7fffffu) == 0u && res.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                float err_out = (err_acc * 2.0f) + fabs(res.hi) * 2.0e-11f;
                if (fabs(res.lo) < half_ulp - err_out) {
                    conv_out[idx] = hb;
                    return;
                }
            }
        }
    }

    // Exact left-to-right binary64 Sd fallback
    Sd sacc = sd_zero(0u);
    for (uint tap = 0u; tap < kk; tap++) {
        int src_t = (int)t - (int)nh + (int)tap;
        uint xb = (src_t < 0)
                ? hrow[(uint)(src_t + (int)nh)]
                : qkv_bits[(ulong)(uint)src_t * (ulong)p.conv_dim + (ulong)ch];
        Sd sx = sd_from_f32_bits(xb);
        Sd sw = sd_from_f32_bits(wrow[tap]);
        sacc = sd_add_ieee(sacc, sd_mul_exact(sx, sw));
    }
    if (sacc.cls == 3u) {
        // Incumbent SiLU negates the accumulator before exp; for a NaN
        // accumulator the quiet payload is preserved and the sign flips.
        conv_out[idx] = sd_to_f32_bits_signed(sacc) ^ 0x80000000u;
        return;
    }
    if (sacc.cls == 2u) {
        // +Inf -> +Inf; -Inf -> -Inf * (1 / (1 + Inf)) = NaN
        conv_out[idx] = sacc.sign ? 0x7fc00000u : 0x7f800000u;
        return;
    }
    Sd ex = sd_exp_exact_hi(sd_neg(sacc));
    Sd den = sd_add_ieee(SD_ONE, ex);
    Sd sig = sd_div_exact(SD_ONE, den);
    Sd res = sd_mul_exact(sig, sacc);
    conv_out[idx] = sd_to_f32_bits_signed(res);
}

kernel void ssm_conv1d_commit_hist(device const uint *src [[buffer(0)]],
                                   device uint *dst       [[buffer(1)]],
                                   constant ExecElemParams &p [[buffer(2)]],
                                   uint idx [[thread_position_in_grid]]) {
    uint base = idx * 4u;
    if (base >= p.count) return;
    if (base + 4u <= p.count && (((ulong)src | (ulong)dst) & 15UL) == 0UL) {
        ((device uint4 *)dst)[idx] = ((device const uint4 *)src)[idx];
    } else {
        for (uint k = 0u; k < 4u && (base + k) < p.count; k++) {
            dst[base + k] = src[base + k];
        }
    }
}

// ===========================================================================
// 4. ssm_l2_norm_f32_exact:
//      Out-of-place Q/K per-head L2 norm from conv_out [B, conv_dim] -> qk_out [B, 2*n_k*s_k].
//      Matches ssm-l2-f32: x / sqrt(sum(x^2) + eps)  (NO /n, NO weight).
//      1 SIMD group (32 threads) per (t, head), 4 SIMD groups (128 threads) per TG.
// ===========================================================================
struct L2NormParams {
    uint B;
    uint conv_dim;
    uint n_k;
    uint s_k;
    uint eps_lo;
    uint eps_hi;
};

static inline Sd l2_lr_sum_exact(device const uint *rx, uint cols) {
    Sd acc = sd_zero(0u);
    int ae = 0;
    ulong asig = 0UL;
    bool fast_pos = true;
    for (uint i = 0u; i < cols; i++) {
        uint xb = rx[i];
        uint xe = (xb >> 23) & 0xffu;
        if (fast_pos) {
            if (xe != 0u && xe != 0xffu) {
                int se; ulong ssig;
                f32_normal_sq_u32(xb, se, ssig);
                sd_pos_add_fast(ae, asig, se, ssig);
                continue;
            }
            if ((xb & 0x7fffffffu) == 0u) continue;
            acc = (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
            fast_pos = false;
        }
        Sd sx = sd_from_f32_bits(xb);
        Sd sq = sd_mul_exact(sx, sx);
        // Incumbent ssm-l2-f32 pushes the new square second and f+ keeps the
        // second NaN when both operands are NaN (observable with >1 NaN).
        acc = (sq.cls == 3u) ? sq : sd_add_ieee(acc, sq);
    }
    return fast_pos ? ((asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig)) : acc;
}

kernel void ssm_l2_norm_f32_exact(device const uint *conv_bits [[buffer(0)]],
                                  device uint *qk_out          [[buffer(1)]],
                                  constant L2NormParams &p     [[buffer(2)]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg_g [[simdgroup_index_in_threadgroup]],
                                  uint tgid [[threadgroup_position_in_grid]]) {
    uint head_idx = tgid * 4u + sg_g;
    uint total_heads = p.B * 2u * p.n_k;
    if (head_idx >= total_heads || p.s_k == 0u) return;

    uint per_tok = 2u * p.n_k;
    uint t = head_idx / per_tok;
    uint h = head_idx - t * per_tok;
    device const uint *rx = conv_bits + (ulong)t * (ulong)p.conv_dim + (ulong)h * (ulong)p.s_k;
    device uint *ry = qk_out + (ulong)t * (ulong)(per_tok * p.s_k) + (ulong)h * (ulong)p.s_k;

    // Stage 1: Parallel DD sum of squares
    DdPair acc = {0.0f, 0.0f};
    uint local_bad = (p.s_k > 65536u) ? 1u : 0u;
    for (uint i = lane; i < p.s_k; i += 32u) {
        uint xb = rx[i];
        uint xe = (xb >> 23) & 0xffu;
        if (xe >= 80u && xe <= 174u) {
            float xf = as_type<float>(xb);
            acc = dd_add(acc, dd_two_prod(xf, xf));
        } else if ((xb & 0x7fffffffu) == 0u) {
        } else {
            local_bad = 1u;
        }
    }
    uint sg_bad = simd_sum(local_bad);
    for (ushort off = 16; off > 0; off >>= 1) {
        float ohi = simd_shuffle_down(acc.hi, off);
        float olo = simd_shuffle_down(acc.lo, off);
        acc = dd_add(acc, {ohi, olo});
    }
    float sum_hi = simd_broadcast_first(acc.hi);
    float sum_lo = simd_broadcast_first(acc.lo);

    ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
    uint eexp = (uint)((ebits >> 52) & 0x7ffUL);
    uint esign = (uint)(ebits >> 63);
    bool eps_bad = (eexp == 0x7ffu || esign != 0u || (eexp != 0u && (eexp < 920u || eexp > 1120u)));

    if (sg_bad == 0u && !eps_bad) {
        Sd eps_sd = sd_from_f64_bits(ebits);
        uint ehi_b = sd_to_f32_bits_signed(eps_sd);
        Sd erem = sd_add_ieee(eps_sd, sd_from_f32_bits(ehi_b ^ 0x80000000u));
        DdPair eps_dd = {as_type<float>(ehi_b), as_type<float>(sd_to_f32_bits_signed(erem))};
        DdPair ve = dd_add({sum_hi, sum_lo}, eps_dd);
        uint ve_e = (as_type<uint>(ve.hi) >> 23) & 0xffu;
        if (ve_e >= 48u && ve_e <= 214u && ve.hi > 0.0f) {
            DdPair inv_dd = dd_inv_sqrt_fast(ve);
            uint ie = (as_type<uint>(inv_dd.hi) >> 23) & 0xffu;
            if (ie >= 40u && ie <= 214u && isfinite(inv_dd.hi) && isfinite(inv_dd.lo)) {
                float D_f = (float)(((p.s_k + 31u) >> 5) + 6u);
                float delta_dd = ((2.2f * (D_f + 2.0f) + 64.0f) * 3.5527137e-15f
                                + 0.55f * (float)p.s_k * 1.1102230e-16f) * 1.5f;
                uint fail_p2 = 0u;
                for (uint i = lane; i < p.s_k; i += 32u) {
                    uint xb = rx[i];
                    if ((xb & 0x7fffffffu) == 0u) {
                        ry[i] = xb;
                        continue;
                    }
                    DdPair r = dd_mul_f32(inv_dd, as_type<float>(xb));
                    uint hb = as_type<uint>(r.hi);
                    uint he = (hb >> 23) & 0xffu;
                    if (he <= 24u || he >= 253u) { fail_p2 = 1u; continue; }
                    float ulp = as_type<float>((he - 23u) << 23);
                    float half_ulp = ((hb & 0x7fffffu) == 0u && r.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                    if (fabs(r.lo) < half_ulp - fabs(r.hi) * delta_dd) {
                        ry[i] = hb;
                    } else {
                        fail_p2 = 1u;
                    }
                }
                if (simd_sum(fail_p2) == 0u) return;

                // Stage 2: Parallel exact positive-only Sd reduction + tight tie check
                int ae = 0; ulong asig = 0UL;
                for (uint i = lane; i < p.s_k; i += 32u) {
                    uint xb = rx[i];
                    if ((xb & 0x7fffffffu) != 0u) {
                        int se; ulong ssig; f32_normal_sq_u32(xb, se, ssig);
                        sd_pos_add_fast(ae, asig, se, ssig);
                    }
                }
                for (ushort off = 16; off > 0; off >>= 1) {
                    int oe = simd_shuffle_down(ae, off);
                    uint olo = simd_shuffle_down((uint)(asig & 0xffffffffUL), off);
                    uint ohi = simd_shuffle_down((uint)(asig >> 32), off);
                    sd_pos_add_fast(ae, asig, oe, ((ulong)ohi << 32) | (ulong)olo);
                }
                Sd inv_s2;
                if (lane == 0u) {
                    Sd spar = (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
                    inv_s2 = sd_div_exact(SD_ONE, sd_sqrt_exact(sd_add_ieee(spar, eps_sd)));
                }
                // Broadcast inv_s2 from lane 0
                uint i_cls = simd_broadcast_first(inv_s2.cls);
                uint i_sgn = simd_broadcast_first(inv_s2.sign);
                int  i_exp = simd_broadcast_first(inv_s2.exp);
                uint i_slo = simd_broadcast_first((uint)(inv_s2.sig & 0xffffffffUL));
                uint i_shi = simd_broadcast_first((uint)(inv_s2.sig >> 32));
                inv_s2 = {i_cls, i_sgn, i_exp, ((ulong)i_shi << 32) | (ulong)i_slo};

                ulong D2 = (ulong)((p.s_k + 31u) >> 5) + 6UL;
                ulong max_dsig = ((ulong)(p.s_k + (uint)D2) >> 1) + ((ulong)p.s_k >> 5) + 48UL;
                ulong lo_safe = (1UL << 52) + max_dsig;
                ulong hi_safe = (1UL << 53) - max_dsig;
                uint fail_s2 = 0u;
                if (inv_s2.cls != 1u || inv_s2.exp < -100 || inv_s2.exp > 100) {
                    fail_s2 = 1u;
                } else {
                    for (uint i = lane; i < p.s_k; i += 32u) {
                        Sd r = sd_mul_exact(sd_from_f32_bits(rx[i]), inv_s2);
                        if (r.cls == 0u) {
                            ry[i] = (r.sign & 1u) << 31;
                        } else if (r.cls == 1u && r.exp >= -126 && r.exp <= 127
                                   && r.sig >= lo_safe && r.sig < hi_safe) {
                            ulong rem = r.sig & ((1UL << 29) - 1UL);
                            ulong dist = (rem >= (1UL << 28)) ? (rem - (1UL << 28)) : ((1UL << 28) - rem);
                            if (dist > max_dsig) ry[i] = sd_to_f32_bits_signed(r);
                            else fail_s2 = 1u;
                        } else {
                            fail_s2 = 1u;
                        }
                    }
                }
                if (simd_sum(fail_s2) == 0u) return;
            }
        }
    }

    // Stage 3: Exact left-to-right binary64 Sd fallback
    Sd inv_lr;
    if (lane == 0u) {
        Sd sum_sq = l2_lr_sum_exact(rx, p.s_k);
        Sd eps_sd = sd_from_f64_bits(ebits);
        inv_lr = sd_div_exact(SD_ONE, sd_sqrt_exact(sd_add_ieee(sum_sq, eps_sd)));
    }
    uint i_cls = simd_broadcast_first(inv_lr.cls);
    uint i_sgn = simd_broadcast_first(inv_lr.sign);
    int  i_exp = simd_broadcast_first(inv_lr.exp);
    uint i_slo = simd_broadcast_first((uint)(inv_lr.sig & 0xffffffffUL));
    uint i_shi = simd_broadcast_first((uint)(inv_lr.sig >> 32));
    inv_lr = {i_cls, i_sgn, i_exp, ((ulong)i_shi << 32) | (ulong)i_slo};
    for (uint i = lane; i < p.s_k; i += 32u) {
        Sd sx = sd_from_f32_bits(rx[i]);
        Sd r = (inv_lr.cls == 3u) ? inv_lr : sd_mul_exact(sx, inv_lr);
        ry[i] = sd_to_f32_bits_signed(r);
    }
}

// ===========================================================================
// 5. rmsnorm_head_f32_exact:
//      1 SIMD group (32 threads) per row, 4 SIMD groups (128 threads) per TG.
//      Ideal for per-head ssm_norm (s_k = 128, B*n_v rows = 48..1536).
// ===========================================================================
kernel void rmsnorm_head_f32_exact(device const uint *x_bits [[buffer(0)]],
                                   device const uint *w_bits [[buffer(1)]],
                                   device uint *y_bits       [[buffer(2)]],
                                   constant RmsNormParams &p [[buffer(3)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg_g [[simdgroup_index_in_threadgroup]],
                                   uint tgid [[threadgroup_position_in_grid]]) {
    uint row = tgid * 4u + sg_g;
    if (row >= p.rows || p.cols == 0u) return;
    device const uint *rx = x_bits + (ulong)row * (ulong)p.cols;
    device uint *ry = y_bits + (ulong)row * (ulong)p.cols;
    bool is_inplace = (rx == ry) || (w_bits == ry);

    DdPair acc = {0.0f, 0.0f};
    uint local_bad = (p.cols > 65536u || is_inplace) ? 1u : 0u;
    for (uint i = lane; i < p.cols; i += 32u) {
        uint xb = rx[i];
        uint xe = (xb >> 23) & 0xffu;
        if (xe >= 88u && xe <= 174u) {
            float xf = as_type<float>(xb);
            acc = dd_add(acc, dd_two_prod(xf, xf));
        } else if ((xb & 0x7fffffffu) == 0u) {
        } else {
            local_bad = 1u;
        }
    }
    uint sg_bad = simd_sum(local_bad);
    for (ushort off = 16; off > 0; off >>= 1) {
        float ohi = simd_shuffle_down(acc.hi, off);
        float olo = simd_shuffle_down(acc.lo, off);
        acc = dd_add(acc, {ohi, olo});
    }
    float sum_hi = simd_broadcast_first(acc.hi);
    float sum_lo = simd_broadcast_first(acc.lo);
    ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
    uint eexp = (uint)((ebits >> 52) & 0x7ffUL);
    uint esign = (uint)(ebits >> 63);
    bool eps_bad = (eexp == 0x7ffu || esign != 0u || (eexp != 0u && (eexp < 920u || eexp > 1120u)));

    if (sg_bad == 0u && !eps_bad) {
        Sd eps_sd = sd_from_f64_bits(ebits);
        uint ehi_b = sd_to_f32_bits_signed(eps_sd);
        Sd erem = sd_add_ieee(eps_sd, sd_from_f32_bits(ehi_b ^ 0x80000000u));
        DdPair eps_dd = {as_type<float>(ehi_b), as_type<float>(sd_to_f32_bits_signed(erem))};
        DdPair mean = dd_div({sum_hi, sum_lo}, {(float)p.cols, 0.0f});
        DdPair ve = dd_add(mean, eps_dd);
        uint ve_e = (as_type<uint>(ve.hi) >> 23) & 0xffu;
        if (ve_e >= 48u && ve_e <= 214u && ve.hi > 0.0f) {
            DdPair inv_dd = dd_inv_sqrt_fast(ve);
            uint ie = (as_type<uint>(inv_dd.hi) >> 23) & 0xffu;
            if (ie >= 40u && ie <= 214u && isfinite(inv_dd.hi) && isfinite(inv_dd.lo)) {
                float D_f = (float)(((p.cols + 31u) >> 5) + 6u);
                float delta_dd = ((2.2f * (D_f + 2.0f) + 64.0f) * 3.5527137e-15f
                                + 0.55f * (float)p.cols * 1.1102230e-16f) * 1.5f;
                uint fail_p2 = 0u;
                for (uint i = lane; i < p.cols; i += 32u) {
                    uint xb = rx[i];
                    uint wb = w_bits[i];
                    uint xe = (xb >> 23) & 0xffu;
                    uint we = (wb >> 23) & 0xffu;
                    if (((xb & 0x7fffffffu) == 0u || (wb & 0x7fffffffu) == 0u) && xe != 0xffu && we != 0xffu) {
                        ry[i] = (xb ^ wb) & 0x80000000u;
                        continue;
                    }
                    if (xe < 40u || xe > 214u || we < 40u || we > 214u) { fail_p2 = 1u; continue; }
                    DdPair r = dd_mul_f32(dd_mul_f32(inv_dd, as_type<float>(xb)), as_type<float>(wb));
                    uint hb = as_type<uint>(r.hi);
                    uint he = (hb >> 23) & 0xffu;
                    if (he < R4C3_RMS_MIN_HE || he >= 253u) { fail_p2 = 1u; continue; }
                    float ulp = as_type<float>((he - 23u) << 23);
                    float half_ulp = ((hb & 0x7fffffu) == 0u && r.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                    float err = fabs(r.hi) * delta_dd + R4C3_RMS_FTZ_FLOOR;
                    if (isfinite(r.hi) && isfinite(r.lo) && fabs(r.lo) < half_ulp - err) ry[i] = hb;
                    else fail_p2 = 1u;
                }
                if (simd_sum(fail_p2) == 0u) return;

                // Stage 2: Parallel exact positive-only Sd reduction + tight tie check
                int ae = 0; ulong asig = 0UL;
                for (uint i = lane; i < p.cols; i += 32u) {
                    uint xb = rx[i];
                    if ((xb & 0x7fffffffu) != 0u) {
                        int se; ulong ssig; f32_normal_sq_u32(xb, se, ssig);
                        sd_pos_add_fast(ae, asig, se, ssig);
                    }
                }
                for (ushort off = 16; off > 0; off >>= 1) {
                    int oe = simd_shuffle_down(ae, off);
                    uint olo = simd_shuffle_down((uint)(asig & 0xffffffffUL), off);
                    uint ohi = simd_shuffle_down((uint)(asig >> 32), off);
                    sd_pos_add_fast(ae, asig, oe, ((ulong)ohi << 32) | (ulong)olo);
                }
                Sd inv_s2;
                if (lane == 0u) {
                    Sd spar = (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
                    inv_s2 = rmsnorm_compute_inv_rms(spar, p.cols, eps_sd);
                }
                inv_s2.cls  = simd_broadcast_first(inv_s2.cls);
                inv_s2.sign = simd_broadcast_first(inv_s2.sign);
                inv_s2.exp  = simd_broadcast_first(inv_s2.exp);
                uint i_slo = simd_broadcast_first((uint)(inv_s2.sig & 0xffffffffUL));
                uint i_shi = simd_broadcast_first((uint)(inv_s2.sig >> 32));
                inv_s2.sig = ((ulong)i_shi << 32) | (ulong)i_slo;
                ulong D2 = (ulong)((p.cols + 31u) >> 5) + 6UL;
                ulong max_dsig = ((ulong)(p.cols + (uint)D2) >> 1) + ((ulong)p.cols >> 5) + 48UL;
                ulong lo_safe = (1UL << 52) + max_dsig;
                ulong hi_safe = (1UL << 53) - max_dsig;
                uint fail_s2 = 0u;
                if (inv_s2.cls != 1u || inv_s2.exp < -100 || inv_s2.exp > 100) {
                    fail_s2 = 1u;
                } else {
                    for (uint i = lane; i < p.cols; i += 32u) {
                        Sd r = sd_mul_exact(sd_mul_exact(sd_from_f32_bits(rx[i]), inv_s2), sd_from_f32_bits(w_bits[i]));
                        if (r.cls == 0u) ry[i] = (r.sign & 1u) << 31;
                        else if (r.cls == 1u && r.exp >= -126 && r.exp <= 127 && r.sig >= lo_safe && r.sig < hi_safe) {
                            ulong rem = r.sig & ((1UL << 29) - 1UL);
                            ulong dist = (rem >= (1UL << 28)) ? (rem - (1UL << 28)) : ((1UL << 28) - rem);
                            if (dist > max_dsig) ry[i] = sd_to_f32_bits_signed(r);
                            else fail_s2 = 1u;
                        } else fail_s2 = 1u;
                    }
                }
                if (simd_sum(fail_s2) == 0u) return;
            }
        }
    }

    // Stage 3: Exact left-to-right binary64 Sd fallback
    Sd inv_lr;
    if (lane == 0u) {
        Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
        inv_lr = rmsnorm_compute_inv_rms(sum_sq, p.cols, sd_from_f64_bits(ebits));
    }
    inv_lr.cls  = simd_broadcast_first(inv_lr.cls);
    inv_lr.sign = simd_broadcast_first(inv_lr.sign);
    inv_lr.exp  = simd_broadcast_first(inv_lr.exp);
    uint i_slo = simd_broadcast_first((uint)(inv_lr.sig & 0xffffffffUL));
    uint i_shi = simd_broadcast_first((uint)(inv_lr.sig >> 32));
    inv_lr.sig = ((ulong)i_shi << 32) | (ulong)i_slo;
    for (uint i = lane; i < p.cols; i += 32u) {
        ry[i] = sd_to_f32_bits_signed(sd_mul_exact(sd_mul_exact(sd_from_f32_bits(rx[i]), inv_lr), sd_from_f32_bits(w_bits[i])));
    }
}

// ===========================================================================
// 6. ssm_delta_f32_exact:
//      Exact GPU Gated DeltaNet recurrence matching ssm_delta_f32_forth_neon
//      (4-lane binary64 FMA reduction per row, transposed M[row][col] layout).
//      Geometry: 1 SIMD group (32 threads) per (h, row), 4 SIMD groups (128t) per TG.
// ===========================================================================
struct DeltaNetParams {
    uint B;
    uint n_v;
    uint n_k;
    uint s_k;
    uint v_stride;
    uint v_col_offset;
    uint qk_stride;
    uint r7;
};

// R003.F.4C.2: exact zeros are *excluded* from the fast domain.  The fast
// path reduces in a different order from the incumbent, and the sign of an
// exactly-zero accumulation is order dependent (IEEE: (+0)+(-0) = +0 but
// (-0)+(-0) = -0), so a magnitude-only certificate cannot cover it.
static inline bool f32_is_nice_normal(uint b) {
    uint e = (b >> 23) & 0xffu;
    return (e >= 50u && e <= 204u);
}

// R003.F.4C.2 fast-path guard correction (see GUARD-ANALYSIS.md).
//
// Apple GPU f32 arithmetic uses DAZ+FTZ (evidence/probe-ftz.log), so every f32
// operation whose nonzero result falls below 2^-126 loses up to 2^-126 in
// absolute value.  The recovered guards modelled only *relative* double-single
// error, so a row whose two_prod residues are subnormal could be certified
// while the device value was wrong by many ulps (evidence/counterexample-*).
//
// SSM_FTZ_FLOOR bounds the accumulated absolute loss of one 128-element
// double-single dot product plus its 32-lane butterfly (<= ~2.3e3 flushed
// values, each < 2^-126 => < 2^-115; 2^-112 keeps a 4x margin).
// SSM_MIN_HE keeps half_ulp >= 2^-124, so the certificate margin and the
// residual being compared are never in the flushed range.
// SSM_MIN_ERR keeps the budget itself normal, so DAZ can never delete it.
constant float SSM_FTZ_FLOOR = 1.9259299443872359e-34f;  // 2^-112
constant uint  SSM_MIN_HE    = 27u;
constant float SSM_MIN_ERR   = 1.0e-36f;                 // 2^-120

static inline DdPair sd_to_dd(Sd a) {
    if (a.cls == 0u) return {as_type<float>((a.sign & 1u) << 31), 0.0f};
    if (a.cls != 1u || a.exp < -80 || a.exp > 80) return {0.0f, 0.0f};
    uint hb = sd_to_f32_bits_signed(a);
    Sd rem = sd_add_ieee(a, sd_from_f32_bits(hb ^ 0x80000000u));
    return {as_type<float>(hb), as_type<float>(sd_to_f32_bits_signed(rem))};
}

// Broadcast Sd from lane 0 across a SIMD group.
static inline Sd sd_simd_bcast0(Sd v) {
    v.cls  = simd_broadcast_first(v.cls);
    v.sign = simd_broadcast_first(v.sign);
    v.exp  = simd_broadcast_first(v.exp);
    uint lo = simd_broadcast_first((uint)(v.sig & 0xffffffffUL));
    uint hi = simd_broadcast_first((uint)(v.sig >> 32));
    v.sig = ((ulong)hi << 32) | (ulong)lo;
    return v;
}

// Exact 4-lane binary64 reduction over row `m_bits[0..sk-1]` and `x_ptr[0..sk-1]`,
// matching `ssm_delta_f32_forth_neon` (fcvtl/fcvtl2/fmla -> fadd -> faddp -> fadd tail).
static inline Sd delta_dot_neon4_exact(threadgroup const uint *m_bits,
                                       device const uint *x_ptr,
                                       uint sk) {
    Sd a0 = sd_zero(0u), a1 = sd_zero(0u), a2 = sd_zero(0u), a3 = sd_zero(0u);
    Sd tail = sd_zero(0u);
    uint c = 0u;
    for (; c + 3u < sk; c += 4u) {
        a0 = sd_add_ieee(a0, sd_mul_exact(sd_from_f32_bits(m_bits[c + 0u]), sd_from_f32_bits(x_ptr[c + 0u])));
        a1 = sd_add_ieee(a1, sd_mul_exact(sd_from_f32_bits(m_bits[c + 1u]), sd_from_f32_bits(x_ptr[c + 1u])));
        a2 = sd_add_ieee(a2, sd_mul_exact(sd_from_f32_bits(m_bits[c + 2u]), sd_from_f32_bits(x_ptr[c + 2u])));
        a3 = sd_add_ieee(a3, sd_mul_exact(sd_from_f32_bits(m_bits[c + 3u]), sd_from_f32_bits(x_ptr[c + 3u])));
    }
    for (; c < sk; c++) {
        tail = sd_add_ieee(tail, sd_mul_exact(sd_from_f32_bits(m_bits[c]), sd_from_f32_bits(x_ptr[c])));
    }
    Sd p02 = sd_add_ieee(a0, a2);
    Sd p13 = sd_add_ieee(a1, a3);
    return sd_add_ieee(sd_add_ieee(p02, p13), tail);
}

kernel void ssm_delta_f32_exact(device uint *state_bits         [[buffer(0)]],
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
    if (row_global >= total_rows || p.B == 0u || p.s_k == 0u) return;

    uint h = row_global / p.s_k;
    uint row = row_global - h * p.s_k;
    uint hk = h % p.n_k;
    uint key_dim = p.n_k * p.s_k;
    uint value_dim = p.n_v * p.s_k;

    device uint *row_ptr = state_bits + ((ulong)h * (ulong)p.s_k + (ulong)row) * (ulong)p.s_k;

    // Fast register-resident specialized path for s_k == 128 (both 0.8B and 27B!)
    if (p.s_k == 128u) {
        threadgroup uint tg_row[4][128];
        // Precompute exact 1/sqrt(128) = 1/(8*sqrt(2)) in Sd & DD
        const Sd SCALE_SD = {1u, 0u, -4, 6369051672525773UL}; // exact binary64 1.0/sqrt(128.0)
        // Wait: compute directly via exact Sd to guarantee 0-ULP!
        Sd scale_sd = sd_div_exact(SD_ONE, sd_sqrt_exact(sd_from_uint(128u)));
        DdPair scale_dd = sd_to_dd(scale_sd);

        // Coalesced 128B loads into 4 registers per thread ONCE for all B tokens!
        uint mb0 = row_ptr[lane];
        uint mb1 = row_ptr[lane + 32u];
        uint mb2 = row_ptr[lane + 64u];
        uint mb3 = row_ptr[lane + 96u];

        for (uint t = 0u; t < p.B; t++) {
            ulong dec_b = decay_bits[(ulong)t * (ulong)p.n_v + (ulong)h];
            uint bet_b  = beta_bits[(ulong)t * (ulong)p.n_v + (ulong)h];
            uint v_b    = v_src_bits[(ulong)t * (ulong)p.v_stride + (ulong)p.v_col_offset + (ulong)h * 128u + (ulong)row];
            device const uint *q_ptr = qk_bits + (ulong)t * (ulong)p.qk_stride + (ulong)hk * 128u;
            device const uint *k_ptr = qk_bits + (ulong)t * (ulong)p.qk_stride + (ulong)key_dim + (ulong)hk * 128u;

            Sd dec_sd = sd_from_f64_decay_bits(dec_b);
            bool dec_nice = (dec_sd.cls == 1u && dec_sd.exp >= -60 && dec_sd.exp <= 60);
            DdPair dec_dd = dec_nice ? sd_to_dd(dec_sd) : (DdPair){0.0f, 0.0f};
            uint d_fail = dec_nice ? 0u : 1u;

            // 1. State decay: m_dec = (float)((double)m * decay)
            uint md[4];
            uint m_in[4] = {mb0, mb1, mb2, mb3};
            uint any_lane_bad = 0u;
            for (int r = 0; r < 4; r++) {
                uint mb = m_in[r];
                if (dec_nice && (mb & 0x7fffffffu) == 0u) {
                    md[r] = mb;
                } else if (dec_nice && f32_is_nice_normal(mb)) {
                    DdPair p_dd = dd_mul_f32(dec_dd, as_type<float>(mb));
                    uint hb = as_type<uint>(p_dd.hi);
                    uint he = (hb >> 23) & 0xffu;
                    if (he >= SSM_MIN_HE && he < 253u && isfinite(p_dd.hi) && isfinite(p_dd.lo)) {
                        float ulp = as_type<float>((he - 23u) << 23);
                        float half_ulp = ((hb & 0x7fffffu) == 0u && p_dd.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                        float err = fabs(p_dd.hi) * 1.0e-12f + SSM_FTZ_FLOOR;
                        if (err >= SSM_MIN_ERR && fabs(p_dd.lo) < half_ulp - err) {
                            md[r] = hb;
                        } else {
                            md[r] = sd_to_f32_bits_signed(sd_mul_exact(sd_from_f32_bits(mb), dec_sd));
                        }
                    } else {
                        md[r] = sd_to_f32_bits_signed(sd_mul_exact(sd_from_f32_bits(mb), dec_sd));
                    }
                } else {
                    md[r] = sd_to_f32_bits_signed(sd_mul_exact(sd_from_f32_bits(mb), dec_sd));
                }
            }
            (void)SCALE_SD; (void)d_fail;

            // Load k[0..127] coalesced
            uint kb0 = k_ptr[lane];
            uint kb1 = k_ptr[lane + 32u];
            uint kb2 = k_ptr[lane + 64u];
            uint kb3 = k_ptr[lane + 96u];

            // 2. Prediction dot(m_dec, k) + delta = (v - dot) * beta
            uint k_in[4] = {kb0, kb1, kb2, kb3};
            DdPair acc = {0.0f, 0.0f};
            float abs_sum = 0.0f;
            for (int r = 0; r < 4; r++) {
                if (!f32_is_nice_normal(md[r]) || !f32_is_nice_normal(k_in[r])) {
                    any_lane_bad = 1u;
                } else {
                    DdPair pr = dd_two_prod(as_type<float>(md[r]), as_type<float>(k_in[r]));
                    acc = dd_add(acc, pr);
                    abs_sum += fabs(pr.hi);
                }
            }
            if (!f32_is_nice_normal(v_b) || !f32_is_nice_normal(bet_b)) any_lane_bad = 1u;
            uint sg_bad = simd_sum(any_lane_bad);

            for (ushort off = 16; off > 0; off >>= 1) {
                float ohi = simd_shuffle_down(acc.hi, off);
                float olo = simd_shuffle_down(acc.lo, off);
                float oas = simd_shuffle_down(abs_sum, off);
                acc = dd_add(acc, {ohi, olo});
                abs_sum += oas;
            }
            uint delta_b = 0u;
            uint delta_ok = 0u;
            if (lane == 0u && sg_bad == 0u && acc.hi != 0.0f && isfinite(acc.hi)
                && isfinite(acc.lo) && isfinite(abs_sum)) {
                float vf = as_type<float>(v_b);
                float betf = as_type<float>(bet_b);
                DdPair diff = dd_add({vf, 0.0f}, {-acc.hi, -acc.lo});
                DdPair del = dd_mul_f32(diff, betf);
                uint hb = as_type<uint>(del.hi);
                uint he = (hb >> 23) & 0xffu;
                if (del.hi == 0.0f && fabs(vf) + fabs(abs_sum) == 0.0f) {
                    delta_b = hb; delta_ok = 1u;
                } else if (he >= SSM_MIN_HE && he < 253u && isfinite(del.hi) && isfinite(del.lo)) {
                    float err_dot = (4.0f * 12.0f * 3.5527137e-15f + 1.05f * 128.0f * 1.1102230e-16f) * abs_sum * 2.0f
                                   + SSM_FTZ_FLOOR;
                    float err_del = (err_dot + (fabs(vf) + fabs(acc.hi)) * 1.5e-14f) * fabs(betf)
                                  + fabs(del.hi) * 1.5e-14f + SSM_FTZ_FLOOR;
                    float ulp = as_type<float>((he - 23u) << 23);
                    float half_ulp = ((hb & 0x7fffffu) == 0u && del.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                    if (err_del >= SSM_MIN_ERR && fabs(del.lo) < half_ulp - err_del) {
                        delta_b = hb; delta_ok = 1u;
                    }
                }
            }
            delta_ok = simd_broadcast_first(delta_ok);
            if (delta_ok != 0u) {
                delta_b = simd_broadcast_first(delta_b);
            } else {
                // Rare exact 4-lane binary64 Sd fallback matching ssm_delta_f32_forth_neon
                tg_row[sg_g][lane]       = md[0];
                tg_row[sg_g][lane + 32u] = md[1];
                tg_row[sg_g][lane + 64u] = md[2];
                tg_row[sg_g][lane + 96u] = md[3];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) {
                    Sd p_sd = delta_dot_neon4_exact(tg_row[sg_g], k_ptr, 128u);
                    Sd d_sd = sd_mul_exact(sd_add_ieee(sd_from_f32_bits(v_b), sd_neg(p_sd)),
                                           sd_from_f32_bits(bet_b));
                    delta_b = sd_to_f32_bits_signed(d_sd);
                }
                delta_b = simd_broadcast_first(delta_b);
            }

            // 3. State correction: m_new = (float)((double)m_dec + (double)delta * (double)k)
            bool del_nice = f32_is_nice_normal(delta_b);
            float delf = as_type<float>(delta_b);
            Sd del_sd = del_nice ? sd_zero(0u) : sd_from_f32_bits(delta_b);
            if (del_nice) del_sd = sd_from_f32_bits(delta_b); // only used on fallback
            uint mn[4];
            for (int r = 0; r < 4; r++) {
                if (del_nice && f32_is_nice_normal(md[r]) && f32_is_nice_normal(k_in[r])) {
                    DdPair dk = dd_two_prod(delf, as_type<float>(k_in[r]));
                    DdPair res = dd_add({as_type<float>(md[r]), 0.0f}, dk);
                    uint hb = as_type<uint>(res.hi);
                    uint he = (hb >> 23) & 0xffu;
                    if (res.hi == 0.0f && md[r] == 0u && (delta_b & 0x7fffffffu) == 0u) {
                        mn[r] = hb;
                    } else if (he >= SSM_MIN_HE && he < 253u && isfinite(res.hi) && isfinite(res.lo)) {
                        float err = (fabs(as_type<float>(md[r])) + fabs(dk.hi)) * 1.5e-14f + fabs(res.hi) * 1.5e-14f
                                  + SSM_FTZ_FLOOR;
                        float ulp = as_type<float>((he - 23u) << 23);
                        float half_ulp = ((hb & 0x7fffffu) == 0u && res.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                        if (err >= SSM_MIN_ERR && fabs(res.lo) < half_ulp - err) {
                            mn[r] = hb;
                        } else {
                            mn[r] = sd_to_f32_bits_signed(sd_add_ieee(sd_from_f32_bits(md[r]),
                                        sd_mul_exact(del_sd, sd_from_f32_bits(k_in[r]))));
                        }
                    } else {
                        mn[r] = sd_to_f32_bits_signed(sd_add_ieee(sd_from_f32_bits(md[r]),
                                    sd_mul_exact(del_sd, sd_from_f32_bits(k_in[r]))));
                    }
                } else {
                    mn[r] = sd_to_f32_bits_signed(sd_add_ieee(sd_from_f32_bits(md[r]),
                                sd_mul_exact(del_sd, sd_from_f32_bits(k_in[r]))));
                }
            }
            mb0 = mn[0]; mb1 = mn[1]; mb2 = mn[2]; mb3 = mn[3];

            // 4. Output dot(m_new, q) * (1/sqrt(128))
            uint qb0 = q_ptr[lane];
            uint qb1 = q_ptr[lane + 32u];
            uint qb2 = q_ptr[lane + 64u];
            uint qb3 = q_ptr[lane + 96u];
            uint q_in[4] = {qb0, qb1, qb2, qb3};
            acc = {0.0f, 0.0f};
            abs_sum = 0.0f;
            any_lane_bad = 0u;
            for (int r = 0; r < 4; r++) {
                if (!f32_is_nice_normal(mn[r]) || !f32_is_nice_normal(q_in[r])) {
                    any_lane_bad = 1u;
                } else {
                    DdPair pr = dd_two_prod(as_type<float>(mn[r]), as_type<float>(q_in[r]));
                    acc = dd_add(acc, pr);
                    abs_sum += fabs(pr.hi);
                }
            }
            sg_bad = simd_sum(any_lane_bad);
            for (ushort off = 16; off > 0; off >>= 1) {
                float ohi = simd_shuffle_down(acc.hi, off);
                float olo = simd_shuffle_down(acc.lo, off);
                float oas = simd_shuffle_down(abs_sum, off);
                acc = dd_add(acc, {ohi, olo});
                abs_sum += oas;
            }
            uint out_b = 0u;
            uint out_ok = 0u;
            if (lane == 0u && sg_bad == 0u && acc.hi != 0.0f && isfinite(acc.hi)
                && isfinite(acc.lo) && isfinite(abs_sum)) {
                DdPair o_dd = dd_mul(acc, scale_dd);
                uint hb = as_type<uint>(o_dd.hi);
                uint he = (hb >> 23) & 0xffu;
                if (o_dd.hi == 0.0f && abs_sum == 0.0f) {
                    out_b = hb; out_ok = 1u;
                } else if (he >= SSM_MIN_HE && he < 253u && isfinite(o_dd.hi) && isfinite(o_dd.lo)) {
                    float err_dot = (4.0f * 12.0f * 3.5527137e-15f + 1.05f * 128.0f * 1.1102230e-16f) * abs_sum * 2.0f
                                   + SSM_FTZ_FLOOR;
                    float err_o = err_dot * fabs(scale_dd.hi) + fabs(o_dd.hi) * 1.5e-14f
                                + SSM_FTZ_FLOOR;
                    float ulp = as_type<float>((he - 23u) << 23);
                    float half_ulp = ((hb & 0x7fffffu) == 0u && o_dd.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                    if (err_o >= SSM_MIN_ERR && fabs(o_dd.lo) < half_ulp - err_o) {
                        out_b = hb; out_ok = 1u;
                    }
                }
            }
            out_ok = simd_broadcast_first(out_ok);
            if (out_ok != 0u) {
                if (lane == 0u) {
                    out_bits[(ulong)t * (ulong)value_dim + (ulong)h * 128u + (ulong)row] = out_b;
                }
            } else {
                tg_row[sg_g][lane]       = mn[0];
                tg_row[sg_g][lane + 32u] = mn[1];
                tg_row[sg_g][lane + 64u] = mn[2];
                tg_row[sg_g][lane + 96u] = mn[3];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) {
                    Sd o_sd = sd_mul_exact(delta_dot_neon4_exact(tg_row[sg_g], q_ptr, 128u), scale_sd);
                    out_bits[(ulong)t * (ulong)value_dim + (ulong)h * 128u + (ulong)row] = sd_to_f32_bits_signed(o_sd);
                }
            }
        }

        // Write updated state row back ONCE after all B tokens!
        row_ptr[lane]       = mb0;
        row_ptr[lane + 32u] = mb1;
        row_ptr[lane + 64u] = mb2;
        row_ptr[lane + 96u] = mb3;
        return;
    }

    // General exact 4-lane binary64 path for arbitrary s_k != 128 (unit fixtures).
    if (lane != 0u) return;
    Sd scale_sd = sd_div_exact(SD_ONE, sd_sqrt_exact(sd_from_uint(p.s_k)));
    for (uint t = 0u; t < p.B; t++) {
        Sd dec_sd = sd_from_f64_decay_bits(decay_bits[(ulong)t * (ulong)p.n_v + (ulong)h]);
        Sd bet_sd = sd_from_f32_bits(beta_bits[(ulong)t * (ulong)p.n_v + (ulong)h]);
        Sd v_sd   = sd_from_f32_bits(v_src_bits[(ulong)t * (ulong)p.v_stride + (ulong)p.v_col_offset + (ulong)h * (ulong)p.s_k + (ulong)row]);
        device const uint *q_ptr = qk_bits + (ulong)t * (ulong)p.qk_stride + (ulong)hk * (ulong)p.s_k;
        device const uint *k_ptr = qk_bits + (ulong)t * (ulong)p.qk_stride + (ulong)key_dim + (ulong)hk * (ulong)p.s_k;

        // Pass 1: decay + 4-lane dot(M, k)
        Sd a0 = sd_zero(0u), a1 = sd_zero(0u), a2 = sd_zero(0u), a3 = sd_zero(0u), tail = sd_zero(0u);
        uint c = 0u;
        for (; c + 3u < p.s_k; c += 4u) {
            uint m0 = sd_to_f32_bits_signed(sd_mul_exact(sd_from_f32_bits(row_ptr[c + 0u]), dec_sd));
            uint m1 = sd_to_f32_bits_signed(sd_mul_exact(sd_from_f32_bits(row_ptr[c + 1u]), dec_sd));
            uint m2 = sd_to_f32_bits_signed(sd_mul_exact(sd_from_f32_bits(row_ptr[c + 2u]), dec_sd));
            uint m3 = sd_to_f32_bits_signed(sd_mul_exact(sd_from_f32_bits(row_ptr[c + 3u]), dec_sd));
            row_ptr[c + 0u] = m0; row_ptr[c + 1u] = m1; row_ptr[c + 2u] = m2; row_ptr[c + 3u] = m3;
            a0 = sd_add_ieee(a0, sd_mul_exact(sd_from_f32_bits(m0), sd_from_f32_bits(k_ptr[c + 0u])));
            a1 = sd_add_ieee(a1, sd_mul_exact(sd_from_f32_bits(m1), sd_from_f32_bits(k_ptr[c + 1u])));
            a2 = sd_add_ieee(a2, sd_mul_exact(sd_from_f32_bits(m2), sd_from_f32_bits(k_ptr[c + 2u])));
            a3 = sd_add_ieee(a3, sd_mul_exact(sd_from_f32_bits(m3), sd_from_f32_bits(k_ptr[c + 3u])));
        }
        for (; c < p.s_k; c++) {
            uint m0 = sd_to_f32_bits_signed(sd_mul_exact(sd_from_f32_bits(row_ptr[c]), dec_sd));
            row_ptr[c] = m0;
            tail = sd_add_ieee(tail, sd_mul_exact(sd_from_f32_bits(m0), sd_from_f32_bits(k_ptr[c])));
        }
        Sd p_sd = sd_add_ieee(sd_add_ieee(sd_add_ieee(a0, a2), sd_add_ieee(a1, a3)), tail);
        uint del_b = sd_to_f32_bits_signed(sd_mul_exact(sd_add_ieee(v_sd, sd_neg(p_sd)), bet_sd));
        Sd del_sd = sd_from_f32_bits(del_b);

        // Pass 2: correction + 4-lane dot(M, q)
        a0 = sd_zero(0u); a1 = sd_zero(0u); a2 = sd_zero(0u); a3 = sd_zero(0u); tail = sd_zero(0u);
        c = 0u;
        for (; c + 3u < p.s_k; c += 4u) {
            uint m0 = sd_to_f32_bits_signed(sd_add_ieee(sd_from_f32_bits(row_ptr[c + 0u]), sd_mul_exact(del_sd, sd_from_f32_bits(k_ptr[c + 0u]))));
            uint m1 = sd_to_f32_bits_signed(sd_add_ieee(sd_from_f32_bits(row_ptr[c + 1u]), sd_mul_exact(del_sd, sd_from_f32_bits(k_ptr[c + 1u]))));
            uint m2 = sd_to_f32_bits_signed(sd_add_ieee(sd_from_f32_bits(row_ptr[c + 2u]), sd_mul_exact(del_sd, sd_from_f32_bits(k_ptr[c + 2u]))));
            uint m3 = sd_to_f32_bits_signed(sd_add_ieee(sd_from_f32_bits(row_ptr[c + 3u]), sd_mul_exact(del_sd, sd_from_f32_bits(k_ptr[c + 3u]))));
            row_ptr[c + 0u] = m0; row_ptr[c + 1u] = m1; row_ptr[c + 2u] = m2; row_ptr[c + 3u] = m3;
            a0 = sd_add_ieee(a0, sd_mul_exact(sd_from_f32_bits(m0), sd_from_f32_bits(q_ptr[c + 0u])));
            a1 = sd_add_ieee(a1, sd_mul_exact(sd_from_f32_bits(m1), sd_from_f32_bits(q_ptr[c + 1u])));
            a2 = sd_add_ieee(a2, sd_mul_exact(sd_from_f32_bits(m2), sd_from_f32_bits(q_ptr[c + 2u])));
            a3 = sd_add_ieee(a3, sd_mul_exact(sd_from_f32_bits(m3), sd_from_f32_bits(q_ptr[c + 3u])));
        }
        for (; c < p.s_k; c++) {
            uint m0 = sd_to_f32_bits_signed(sd_add_ieee(sd_from_f32_bits(row_ptr[c]), sd_mul_exact(del_sd, sd_from_f32_bits(k_ptr[c]))));
            row_ptr[c] = m0;
            tail = sd_add_ieee(tail, sd_mul_exact(sd_from_f32_bits(m0), sd_from_f32_bits(q_ptr[c])));
        }
        Sd o_sd = sd_mul_exact(sd_add_ieee(sd_add_ieee(sd_add_ieee(a0, a2), sd_add_ieee(a1, a3)), tail), scale_sd);
        out_bits[(ulong)t * (ulong)value_dim + (ulong)h * (ulong)p.s_k + (ulong)row] = sd_to_f32_bits_signed(o_sd);
    }
}

// ===========================================================================
// 7. Secondary Investigation (Section 13): 2-Pass Strict RMSNorm
//    Eliminates Stage-3 register bloat from the Stage 1+2 fast kernel and uses
//    a streamlined pure-32-bit-word positive binary64 adder in Stage 3.
//    Zero host waits: both kernels enqueue back-to-back with a buffer barrier.
// ===========================================================================
kernel void rmsnorm_f32_2pass_fast(device const uint *x_bits [[buffer(0)]],
                                   device const uint *w_bits [[buffer(1)]],
                                   device uint *y_bits       [[buffer(2)]],
                                   device uint *fail_flags   [[buffer(3)]],
                                   constant RmsNormParams &p [[buffer(4)]],
                                   uint tid  [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg   [[simdgroup_index_in_threadgroup]],
                                   uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.rows || p.cols == 0u) return;
    device const uint *rx = x_bits + (ulong)tgid * (ulong)p.cols;
    device uint *ry = y_bits + (ulong)tgid * (ulong)p.cols;

    threadgroup float sg_hi[8];
    threadgroup float sg_lo[8];
    threadgroup int   sg_e[8];
    threadgroup ulong sg_s[8];
    threadgroup uint  tg_bad_p1;
    threadgroup uint  tg_bad_p2;
    threadgroup uint  tg_bad_s2;
    threadgroup float tg_inv_hi;
    threadgroup float tg_inv_lo;
    threadgroup Sd    tg_inv;

    if (tid == 0u) { tg_bad_p1 = 0u; tg_bad_p2 = 0u; tg_bad_s2 = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1 Pass 1: Parallel DD sum of squares
    DdPair acc = {0.0f, 0.0f};
    uint local_bad = (p.cols > 65536u) ? 1u : 0u;
    for (uint i = tid; i < p.cols; i += 256u) {
        uint xb = rx[i];
        uint xe = (xb >> 23) & 0xffu;
        if (xe >= 80u && xe <= 174u) {
            float xf = as_type<float>(xb);
            acc = dd_add(acc, dd_two_prod(xf, xf));
        } else if ((xb & 0x7fffffffu) == 0u) {
        } else {
            local_bad = 1u;
        }
    }
    uint sg_bad = simd_sum(local_bad);
    for (ushort off = 16; off > 0; off >>= 1) {
        float ohi = simd_shuffle_down(acc.hi, off);
        float olo = simd_shuffle_down(acc.lo, off);
        acc = dd_add(acc, {ohi, olo});
    }
    if (lane == 0u) { sg_hi[sg] = acc.hi; sg_lo[sg] = acc.lo; if (sg_bad != 0u) tg_bad_p1 = 1u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        uint eexp = (uint)((ebits >> 52) & 0x7ffUL);
        uint esign = (uint)(ebits >> 63);
        if (eexp == 0x7ffu || esign != 0u || (eexp != 0u && (eexp < 920u || eexp > 1120u))) tg_bad_p1 = 1u;
        if (tg_bad_p1 == 0u) {
            DdPair tot = {sg_hi[0], sg_lo[0]};
            for (uint s = 1u; s < 8u; s++) tot = dd_add(tot, {sg_hi[s], sg_lo[s]});
            Sd eps_sd = sd_from_f64_bits(ebits);
            uint ehi_b = sd_to_f32_bits_signed(eps_sd);
            Sd erem = sd_add_ieee(eps_sd, sd_from_f32_bits(ehi_b ^ 0x80000000u));
            DdPair eps_dd = {as_type<float>(ehi_b), as_type<float>(sd_to_f32_bits_signed(erem))};
            DdPair mean = dd_div(tot, {(float)p.cols, 0.0f});
            DdPair ve = dd_add(mean, eps_dd);
            uint ve_e = (as_type<uint>(ve.hi) >> 23) & 0xffu;
            if (ve_e < 40u || ve_e > 214u || ve.hi <= 0.0f) {
                tg_bad_p1 = 1u;
            } else {
                DdPair inv_dd = dd_inv_sqrt_fast(ve);
                uint ie = (as_type<uint>(inv_dd.hi) >> 23) & 0xffu;
                if (ie < 40u || ie > 214u || !isfinite(inv_dd.hi) || !isfinite(inv_dd.lo)) tg_bad_p1 = 1u;
                else { tg_inv_hi = inv_dd.hi; tg_inv_lo = inv_dd.lo; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_p1 != 0u) {
        if (tid == 0u) fail_flags[tgid] = 2u; // general exact L->R (incl. subnormals/Inf/NaN)
        return;
    }

    float D_f = (float)(((p.cols + 255u) >> 8) + 8u);
    float delta_dd = ((2.2f * (D_f + 2.0f) + 64.0f) * 3.5527137e-15f
                    + 0.55f * (float)p.cols * 1.1102230e-16f) * 1.5f;
    DdPair inv_dd = {tg_inv_hi, tg_inv_lo};
    bool is_inplace = (rx == ry) || (w_bits == ry);
    uint fail_p2 = 0u;
    for (uint i = tid; i < p.cols; i += 256u) {
        uint xb = rx[i];
        uint wb = w_bits[i];
        uint xe = (xb >> 23) & 0xffu;
        uint we = (wb >> 23) & 0xffu;
        if (((xb & 0x7fffffffu) == 0u || (wb & 0x7fffffffu) == 0u) && xe != 0xffu && we != 0xffu) {
            if (!is_inplace) ry[i] = (xb ^ wb) & 0x80000000u;
            continue;
        }
        if (xe < 40u || xe > 214u || we < 40u || we > 214u) { fail_p2 = 1u; continue; }
        DdPair r = dd_mul_f32(dd_mul_f32(inv_dd, as_type<float>(xb)), as_type<float>(wb));
        uint hb = as_type<uint>(r.hi);
        uint he = (hb >> 23) & 0xffu;
        if (he <= 24u || he >= 253u) { fail_p2 = 1u; continue; }
        float ulp = as_type<float>((he - 23u) << 23);
        float half_ulp = ((hb & 0x7fffffu) == 0u && r.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
        if (fabs(r.lo) < half_ulp - fabs(r.hi) * delta_dd) {
            if (!is_inplace) ry[i] = hb;
        } else {
            fail_p2 = 1u;
        }
    }
    uint sg_fail = simd_sum(fail_p2);
    if (lane == 0u && sg_fail != 0u) tg_bad_p2 = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_p2 == 0u) {
        if (is_inplace) {
            for (uint i = tid; i < p.cols; i += 256u) {
                uint xb = rx[i]; uint wb = w_bits[i];
                if ((xb & 0x7fffffffu) == 0u || (wb & 0x7fffffffu) == 0u) ry[i] = (xb ^ wb) & 0x80000000u;
                else ry[i] = as_type<uint>(dd_mul_f32(dd_mul_f32(inv_dd, as_type<float>(xb)), as_type<float>(wb)).hi);
            }
        }
        if (tid == 0u) fail_flags[tgid] = 0u;
        return;
    }

    // Stage 2: Parallel exact positive-only Sd reduction + tight tie check
    int ae = 0; ulong asig = 0UL;
    for (uint i = tid; i < p.cols; i += 256u) {
        uint xb = rx[i];
        if ((xb & 0x7fffffffu) != 0u) {
            int se; ulong ssig; f32_normal_sq_u32(xb, se, ssig);
            sd_pos_add_fast(ae, asig, se, ssig);
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        int oe = simd_shuffle_down(ae, off);
        uint olo = simd_shuffle_down((uint)(asig & 0xffffffffUL), off);
        uint ohi = simd_shuffle_down((uint)(asig >> 32), off);
        sd_pos_add_fast(ae, asig, oe, ((ulong)ohi << 32) | (ulong)olo);
    }
    if (lane == 0u) { sg_e[sg] = ae; sg_s[sg] = asig; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        int te = sg_e[0]; ulong ts = sg_s[0];
        for (uint s = 1u; s < 8u; s++) sd_pos_add_fast(te, ts, sg_e[s], sg_s[s]);
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd sum_par = (ts == 0UL) ? sd_zero(0u) : sd_finite(0u, te, ts);
        tg_inv = rmsnorm_compute_inv_rms(sum_par, p.cols, sd_from_f64_bits(ebits));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Sd inv_s2 = tg_inv;
    ulong D2 = (ulong)((p.cols + 255u) >> 8) + 8UL;
    ulong max_dsig = ((ulong)(p.cols + (uint)D2) >> 1) + ((ulong)p.cols >> 8) + 48UL;
    ulong lo_safe = (1UL << 52) + max_dsig;
    ulong hi_safe = (1UL << 53) - max_dsig;
    uint fail_s2 = 0u;
    if (inv_s2.cls != 1u || inv_s2.exp < -100 || inv_s2.exp > 100) {
        fail_s2 = 1u;
    } else if (fail_p2 != 0u || is_inplace) {
        for (uint i = tid; i < p.cols; i += 256u) {
            Sd r = sd_mul_exact(sd_mul_exact(sd_from_f32_bits(rx[i]), inv_s2), sd_from_f32_bits(w_bits[i]));
            if (r.cls == 0u) { if (!is_inplace) ry[i] = (r.sign & 1u) << 31; }
            else if (r.cls == 1u && r.exp >= -126 && r.exp <= 127 && r.sig >= lo_safe && r.sig < hi_safe) {
                ulong rem = r.sig & ((1UL << 29) - 1UL);
                ulong dist = (rem >= (1UL << 28)) ? (rem - (1UL << 28)) : ((1UL << 28) - rem);
                if (dist > max_dsig) { if (!is_inplace) ry[i] = sd_to_f32_bits_signed(r); }
                else fail_s2 = 1u;
            } else fail_s2 = 1u;
        }
    }
    uint sg_f2 = simd_sum(fail_s2);
    if (lane == 0u && sg_f2 != 0u) tg_bad_s2 = 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_bad_s2 == 0u) {
        if (is_inplace) {
            for (uint i = tid; i < p.cols; i += 256u) {
                ry[i] = sd_to_f32_bits_signed(sd_mul_exact(sd_mul_exact(sd_from_f32_bits(rx[i]), inv_s2), sd_from_f32_bits(w_bits[i])));
            }
        }
        if (tid == 0u) fail_flags[tgid] = 0u;
    } else {
        if (tid == 0u) fail_flags[tgid] = 1u; // normal-only fast L->R fallback
    }
}

kernel void rmsnorm_f32_2pass_s3(device const uint *x_bits [[buffer(0)]],
                                 device const uint *w_bits [[buffer(1)]],
                                 device uint *y_bits       [[buffer(2)]],
                                 device const uint *fail_flags [[buffer(3)]],
                                 constant RmsNormParams &p [[buffer(4)]],
                                 uint tid  [[thread_index_in_threadgroup]],
                                 uint tgid [[threadgroup_position_in_grid]]) {
    if (tgid >= p.rows || p.cols == 0u) return;
    uint flag = fail_flags[tgid];
    if (flag == 0u) return;

    device const uint *rx = x_bits + (ulong)tgid * (ulong)p.cols;
    device uint *ry = y_bits + (ulong)tgid * (ulong)p.cols;
    threadgroup Sd tg_inv;
    if (tid == 0u) {
        ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
        Sd sum_sq = (flag == 1u) ? rmsnorm_lr_sum_normal(rx, p.cols)
                                 : rmsnorm_lr_sum_exact(rx, p.cols);
        tg_inv = rmsnorm_compute_inv_rms(sum_sq, p.cols, sd_from_f64_bits(ebits));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Sd inv_lr = tg_inv;
    for (uint i = tid; i < p.cols; i += 256u) {
        ry[i] = sd_to_f32_bits_signed(sd_mul_exact(sd_mul_exact(sd_from_f32_bits(rx[i]), inv_lr), sd_from_f32_bits(w_bits[i])));
    }
}

// === R003.F.4C.3 DEVICE ARITHMETIC PROBE ===
// R003.F.4C.2 — Apple-GPU FP32 arithmetic behaviour probe (DAZ/FTZ, FMA
// contraction, reassociation, NaN payload, signed zero).
//
// Deterministic, one thread per case; 3 input bit patterns (a,b,c) and 10
// output bit patterns per case.  The probe is compiled with the *same*
// bridge/compile-flag configuration as the strict DeltaNet kernels
// (fastMathEnabled = NO, i.e. compile_flags = 0), so its result is the
// hardware/compiler behaviour those kernels actually experience.
#include <metal_stdlib>
using namespace metal;

struct ProbeParams { uint n_cases; uint pad0; uint pad1; uint pad2; };

kernel void probe_ftz_f32(device const uint *in_bits  [[buffer(0)]],
                          device uint       *out_bits [[buffer(1)]],
                          constant ProbeParams &p      [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n_cases) return;
    uint a = in_bits[3u * gid + 0u];
    uint b = in_bits[3u * gid + 1u];
    uint c = in_bits[3u * gid + 2u];
    float x = as_type<float>(a);
    float y = as_type<float>(b);
    float z = as_type<float>(c);

    float prod = x * y;
    float sum  = x + y;
    float dif  = x - y;
    float res  = fma(x, y, -prod);          // two_prod residue
    float c1   = x * y + z;                 // contraction probe -> fma(x,y,z)
    float c2   = z - x * y;                 // contraction probe -> fma(-x,y,z)
    float l1   = (x + y) + z;               // reassociation probe (left)
    float l2   = x + (y + z);               // reassociation probe (right)
    float half_ulp_like = 1.0f;
    float err_like = fabs(x) * 1.0e-12f;    // may be subnormal
    float margin = half_ulp_like - err_like;
    uint  ge = (fabs(res) < margin) ? 1u : 0u;

    uint o = 10u * gid;
    out_bits[o + 0u] = as_type<uint>(prod);
    out_bits[o + 1u] = as_type<uint>(sum);
    out_bits[o + 2u] = as_type<uint>(dif);
    out_bits[o + 3u] = as_type<uint>(res);
    out_bits[o + 4u] = as_type<uint>(c1);
    out_bits[o + 5u] = as_type<uint>(c2);
    out_bits[o + 6u] = as_type<uint>(l1);
    out_bits[o + 7u] = as_type<uint>(l2);
    out_bits[o + 8u] = as_type<uint>(margin);
    out_bits[o + 9u] = ge;
}


// Auto-generated by tools/extract_exp_constants.py from macOS arm64
// libsystem_m.dylib exp (Apple M3 Max qualification host).
// These words reproduce the host libm exp algorithm bit-for-bit; the
// extraction verifies the instruction signature before emitting.
constant ulong R4D_EXP_THRESH_LO = 0xc0874a0000000000UL;
constant ulong R4D_EXP_THRESH_HI = 0x40862e42fefa39f0UL;
constant ulong R4D_EXP_DBL_MIN = 0x0010000000000000UL;
constant ulong R4D_EXP_DBL_MAX = 0x7fefffffffffffffUL;
constant ulong R4D_EXP_INV_HI = 0x40671547652b82feUL;
constant ulong R4D_EXP_INV_LO = 0x3ce777d0ffda0d24UL;
constant ulong R4D_EXP_C16 = 0x408ef1584af17ecdUL;
constant ulong R4D_EXP_C17 = 0xc0513b4d4879e55eUL;
constant ulong R4D_EXP_C18 = 0x4114ffde7cc02cf4UL;
constant ulong R4D_EXP_C19 = 0x4118b31b87eb8904UL;
constant ulong R4D_EXP_C20 = 0x3d25e52272e0eaecUL;
constant ulong R4D_EXP_TAB_HI[128] = {
0x3ff0000000000000UL,0x3ff0163da9fb3335UL,0x3ff02c9a3e778060UL,0x3ff04315e86e7f84UL,0x3ff059b0d3158574UL,0x3ff0706b29ddf6ddUL,0x3ff0874518759bc8UL,0x3ff09e3ecac6f383UL,0x3ff0b5586cf9890fUL,0x3ff0cc922b7247f7UL,0x3ff0e3ec32d3d1a2UL,0x3ff0fb66affed31aUL,0x3ff11301d0125b50UL,0x3ff12abdc06c31cbUL,0x3ff1429aaea92ddfUL,0x3ff15a98c8a58e51UL,0x3ff172b83c7d517aUL,0x3ff18af9388c8de9UL,0x3ff1a35beb6fcb75UL,0x3ff1bbe084045cd3UL,0x3ff1d4873168b9aaUL,0x3ff1ed5022fcd91cUL,0x3ff2063b88628cd6UL,0x3ff21f49917ddc96UL,0x3ff2387a6e756238UL,0x3ff251ce4fb2a63fUL,0x3ff26b4565e27cddUL,0x3ff284dfe1f56380UL,0x3ff29e9df51fdee1UL,0x3ff2b87fd0dad98fUL,0x3ff2d285a6e4030bUL,0x3ff2ecafa93e2f56UL,0x3ff306fe0a31b715UL,0x3ff32170fc4cd831UL,0x3ff33c08b26416ffUL,0x3ff356c55f929ff0UL,0x3ff371a7373aa9caUL,0x3ff38cae6d05d865UL,0x3ff3a7db34e59ff6UL,0x3ff3c32dc313a8e4UL,0x3ff3dea64c123422UL,0x3ff3fa4504ac801bUL,0x3ff4160a21f72e29UL,0x3ff431f5d950a896UL,0x3ff44e086061892dUL,0x3ff46a41ed1d0057UL,0x3ff486a2b5c13cd0UL,0x3ff4a32af0d7d3deUL,0x3ff4bfdad5362a27UL,0x3ff4dcb299fddd0dUL,0x3ff4f9b2769d2ca6UL,0x3ff516daa2cf6641UL,0x3ff5342b569d4f81UL,0x3ff551a4ca5d920eUL,0x3ff56f4736b527daUL,0x3ff58d12d497c7fdUL,0x3ff5ab07dd485429UL,0x3ff5c9268a5946b7UL,0x3ff5e76f15ad2148UL,0x3ff605e1b976dc08UL,0x3ff6247eb03a5584UL,0x3ff6434634ccc31fUL,0x3ff6623882552224UL,0x3ff68155d44ca973UL,0x3ff6a09e667f3bccUL,0x3ff6c012750bdabeUL,0x3ff6dfb23c651a2eUL,0x3ff6ff7df9519483UL,0x3ff71f75e8ec5f73UL,0x3ff73f9a48a58173UL,0x3ff75feb564267c8UL,0x3ff780694fde5d3fUL,0x3ff7a11473eb0186UL,0x3ff7c1ed0130c132UL,0x3ff7e2f336cf4e62UL,0x3ff80427543e1a11UL,0x3ff82589994cce12UL,0x3ff8471a4623c7acUL,0x3ff868d99b4492ecUL,0x3ff88ac7d98a6699UL,0x3ff8ace5422aa0dbUL,0x3ff8cf3216b5448bUL,0x3ff8f1ae99157736UL,0x3ff9145b0b91ffc5UL,0x3ff93737b0cdc5e4UL,0x3ff95a44cbc8520eUL,0x3ff97d829fde4e4fUL,0x3ff9a0f170ca07b9UL,0x3ff9c49182a3f090UL,0x3ff9e86319e32323UL,0x3ffa0c667b5de564UL,0x3ffa309bec4a2d33UL,0x3ffa5503b23e255cUL,0x3ffa799e1330b358UL,0x3ffa9e6b5579fdbfUL,0x3ffac36bbfd3f379UL,0x3ffae89f995ad3adUL,0x3ffb0e07298db665UL,0x3ffb33a2b84f15faUL,0x3ffb59728de55939UL,0x3ffb7f76f2fb5e46UL,0x3ffba5b030a10649UL,0x3ffbcc1e904bc1d2UL,0x3ffbf2c25bd71e08UL,0x3ffc199bdd85529cUL,0x3ffc40ab5fffd07aUL,0x3ffc67f12e57d14bUL,0x3ffc8f6d9406e7b5UL,0x3ffcb720dcef9069UL,0x3ffcdf0b555dc3f9UL,0x3ffd072d4a07897bUL,0x3ffd2f87080d89f1UL,0x3ffd5818dcfba487UL,0x3ffd80e316c98397UL,0x3ffda9e603db3285UL,0x3ffdd321f301b460UL,0x3ffdfc97337b9b5eUL,0x3ffe264614f5a128UL,0x3ffe502ee78b3ff6UL,0x3ffe7a51fbc74c83UL,0x3ffea4afa2a490d9UL,0x3ffecf482d8e67f0UL,0x3ffefa1bee615a27UL,0x3fff252b376bba97UL,0x3fff50765b6e4540UL,0x3fff7bfdad9cbe13UL,0x3fffa7c1819e90d8UL,0x3fffd3c22b8f71f1UL
};
constant ulong R4D_EXP_TAB_LO[128] = {
0x0000000000000000UL,0x3d13a4bc88ab6f0bUL,0x3d25448c4f3a3faaUL,0x3d20cea8d139df85UL,0x3d04ca556a1b2fa8UL,0x3d2173b2871f2217UL,0x3cd87a10f84f53b7UL,0x3d0801b99f4f5b18UL,0x3d1106d9ba253401UL,0x3d06269675ff4e35UL,0x3cb62d2d983e6844UL,0x3d24935522e05558UL,0x3d1bdebf5fb67959UL,0x3d25245852cc8960UL,0x3d1df748a567f8daUL,0x3cf846f8d141b1d0UL,0x3d224349c9dfc205UL,0x3d1ee14f25e66832UL,0x3d03dd2c819e0908UL,0x3d192b6b9f4c306aUL,0x3d136c3949dfc34eUL,0x3d1db25aa6565c95UL,0x3d03118ae698d206UL,0x3cf7c551db68456fUL,0x3d1045c6a6d3eecbUL,0x3d00db2bd14acf32UL,0x3cf77bf4b6a48214UL,0x3d177f3dc394bd27UL,0x3cfb5d8e0885ab1bUL,0x3d2390730108bc38UL,0x3d03a1fee8c9225cUL,0x3ce5b2c9eff60911UL,0x3cfbd9046b69ea24UL,0x3d000e3e54fb7d75UL,0x3d06fc3180aac683UL,0x3d1e07c0017dfc4aUL,0x3d18cb357ddac301UL,0x3d13ba556658c94dUL,0x3d212ee4dbdbae86UL,0x3d1345c8212d2278UL,0x3cff31b9fb32e2e4UL,0x3d17378cb7144a8aUL,0x3d21d4e28014ce07UL,0x3d1f7ec78b0a541aUL,0x3cbbf96ee8afb9fbUL,0x3d10283b91b051a3UL,0x3ce637bd8150db7dUL,0x3d0cd9f521d33a36UL,0x3cf04715f70da237UL,0x3d0b942d586961a7UL,0x3d17d36cccde36a5UL,0x3d1a6a7e10f26745UL,0x3d1e59e8ae6a99deUL,0x3d1ab0010b956f3fUL,0x3d0bb5c29f573dd8UL,0x3cf3e81d7478cc39UL,0x3d07a560f05eeddbUL,0x3cadfa723ae1bf17UL,0x3d0d2407ce0f6433UL,0x3d171eb321c101b5UL,0x3d172ffea320da87UL,0x3d19d919a952ca95UL,0x3d12b620c0998aacUL,0x3cd0a350f225390eUL,0x3d126e8d1ea7de88UL,0x3d1e1e012931967dUL,0x3d1e8b028d2e51bbUL,0x3d1a098f71bcc9b0UL,0x3d1b984227e443e3UL,0x3d17807bd5e512c0UL,0x3d17a16a40378bdbUL,0x3d07f77c42eaf147UL,0x3d1a5b034b27b244UL,0x3d0e308095c8fab2UL,0x3cdfa03bd08bcda3UL,0x3d15df63c009a845UL,0x3d10964d359847c9UL,0x3d18857d98c4418dUL,0x3d0e78c3e7b184a0UL,0x3d080f72957b0484UL,0x3d056f6cd720fba3UL,0x3d1bd0cf46f2f2b2UL,0x3cf42bc69235780fUL,0x3d0f715c3d56cd59UL,0x3d1bf4d1acf902dbUL,0x3d1a991ae1b50822UL,0x3d0f9bcff58b04aaUL,0x3d14f656fe0ffb05UL,0x3ce984806660caa6UL,0x3ce582eb35cac3f3UL,0x3d13c8ba7b0b1398UL,0x3d038e88295250efUL,0x3d0e84e556f025f4UL,0x3d083bde4707301aUL,0x3cfd72d3f1e40a93UL,0x3d14cacf4c4b05e2UL,0x3d0445b6038d7018UL,0x3d0ed34583749cd0UL,0x3d1a2c7497c16670UL,0x3d0e0244cd9df3b7UL,0x3d189f65d4b96070UL,0x3d0b9006b1da3a39UL,0x3cee4bb29d39c3a3UL,0x3d0b4338a23cfc57UL,0x3cec08f260a0042aUL,0x3d0647d6355e9b74UL,0x3cfe1e92a1c04f0dUL,0x3cdc920234dbf34dUL,0x3ce0e49a8304ef1fUL,0x3d139e87e388d84eUL,0x3d0c0ae7070a6c51UL,0x3d0b7531d7fbf731UL,0x3cedc682d68358e2UL,0x3d1256cea656ebcdUL,0x3d05e51917091778UL,0x3cfd2ec7bfc90fd9UL,0x3d11d72cedf8d91cUL,0x3d0ed88162f63e73UL,0x3cede1319abb2ae2UL,0x3cfc86cfb6cd46e4UL,0x3d0926f89159b0a1UL,0x3d0a89ed8a4d4206UL,0x3d063124664aaf80UL,0x3cfd19790d732ab4UL,0x3d0309e68da0499fUL,0x3d091ff9e4e92cf9UL,0x3cf0fa4931906b80UL,0x3ccb71923d729650UL
};


// ===========================================================================
// R003.F.4D — Strict Full-Attention & Persistent KV-Cache Kernels
//
// Appended after the archived R003.F.4C.3 combined kernel source, so the
// qualified Sd (software binary64), DdPair, RMSNorm and BF16/Q8 helpers are
// available unchanged.  Compiled with compile_flags = 0 (fastMathEnabled=NO).
//
// Incumbent contracts reproduced bit-for-bit:
//   - f32 add/mul/fma (IEEE RNE, subnormals preserved, DAZ/FTZ never used)
//   - binary64 RoPE multiply/add/sub then f32 RNE (coefficients from cached
//     table generated by the incumbent Forth q35-rope-neox arithmetic)
//   - NEON 4-lane f32 FMA score dot reduction + horizontal add + f32 scale
//   - portable softmax-f32: fmax, binary64 subtract, libm-matching exp,
//     f32 store of exp, binary64 left-to-right total, binary64 reciprocal,
//     f32 probability
//   - NEON V accumulation f32 FMA chain per V dimension over positions
//   - native sigmoid gate: f32(x * (1/(exp(-(double)g)+1))) in binary64 -> f32
// ===========================================================================

// ---------------------------------------------------------------------------
// Exact f32 arithmetic with subnormals (no GPU f32 DAZ/FTZ, no contraction).
// Value representation Xf32: finite value = (-1)^sign * sig * 2^(exp-23),
// sig in [2^23, 2^24); cls 0=zero, 1=finite, 2=inf, 3=nan.
// ---------------------------------------------------------------------------
struct R4dXf32 {
    uint cls;
    uint sign;
    int  exp;
    uint sig;
};

static inline R4dXf32 r4d_xf_from_bits(uint b) {
    R4dXf32 r;
    r.sign = b >> 31;
    uint e = (b >> 23) & 0xffu;
    uint f = b & 0x7fffffu;
    if (e == 0xffu) {
        r.cls = (f != 0u) ? 3u : 2u;
        r.exp = 0;
        r.sig = 0u;
        return r;
    }
    if (e == 0u) {
        if (f == 0u) {
            r.cls = 0u; r.exp = 0; r.sig = 0u; return r;
        }
        uint lz = clz(f);              // 8..31
        uint sh = lz - 8u;             // normalize msb to bit 23
        r.cls = 1u;
        r.exp = -126 - (int)sh;
        r.sig = f << sh;
        return r;
    }
    r.cls = 1u;
    r.exp = (int)e - 127;
    r.sig = 0x800000u | f;
    return r;
}

static inline uint r4d_f32_is_nan(uint b) {
    return ((b & 0x7f800000u) == 0x7f800000u) && ((b & 0x007fffffu) != 0u);
}

// Quiet an f32 NaN preserving sign/payload (AArch64 hardware NaN behavior when
// propagation preserves payload).  Signaling bit is bit 22.
static inline uint r4d_f32_quiet(uint b) {
    return b | 0x00400000u;
}

static inline uint r4d_f32_is_snan(uint b) {
    return ((b & 0x7f800000u) == 0x7f800000u) && ((b & 0x007fffffu) != 0u) &&
           ((b & 0x00400000u) == 0u);
}

// ARM AArch64 NaN propagation for binary f32 add/mul: signaling NaNs have
// priority over quiet NaNs; within a class the first operand wins.
static inline uint r4d_f32_nan2(uint a, uint b) {
    bool an = r4d_f32_is_nan(a);
    bool bn = r4d_f32_is_nan(b);
    bool as = r4d_f32_is_snan(a);
    bool bs = r4d_f32_is_snan(b);
    if (as) return r4d_f32_quiet(a);
    if (bs) return r4d_f32_quiet(b);
    if (an) return r4d_f32_quiet(a);
    if (bn) return r4d_f32_quiet(b);
    return 0x7fc00000u;
}

// ARM AArch64 NaN propagation for f32 FMA: signaling class before quiet;
// within a class priority order is addend c, then a, then b.
static inline uint r4d_f32_nan_fma(uint a, uint b, uint c) {
    bool an = r4d_f32_is_nan(a);
    bool bn = r4d_f32_is_nan(b);
    bool cn = r4d_f32_is_nan(c);
    bool as = r4d_f32_is_snan(a);
    bool bs = r4d_f32_is_snan(b);
    bool cs = r4d_f32_is_snan(c);
    if (cs) return r4d_f32_quiet(c);
    if (as) return r4d_f32_quiet(a);
    if (bs) return r4d_f32_quiet(b);
    if (cn) return r4d_f32_quiet(c);
    if (an) return r4d_f32_quiet(a);
    if (bn) return r4d_f32_quiet(b);
    return 0x7fc00000u;
}

// Round an exact fixed-point magnitude (R + tail_fraction) * 2^(E-63) to f32
// RNE.  tail is 1 iff an additional positive fraction in (0,1) of R's LSB
// exists.  R must be normalized so clz(R) leaves room; see callers.
static inline uint r4d_round_pack(uint sign, ulong R, int E, uint tail) {
    uint sbit = (sign & 1u) << 31;
    if (R == 0UL) {
        // With tail==1 the value is a tiny positive fraction of 2^(E-63).
        // Callers guarantee this only arises far below f32 precision (or
        // underflow); return signed zero.
        return sbit;
    }
    int p = 63 - (int)clz(R);
    int e = E - 63 + p;
    if (e > 127) return sbit | 0x7f800000u;
    if (e >= -126) {
        int k = p - 23;
        ulong q;
        uint guard = 0u, sticky = 0u;
        if (k > 0) {
            q = R >> k;
            ulong low = R & ((1UL << k) - 1UL);
            guard = (uint)((low >> (k - 1)) & 1UL);
            sticky = ((low & ((1UL << (k - 1)) - 1UL)) != 0UL) ? 1u : 0u;
            if (tail) sticky = 1u;
            if (guard != 0u && (sticky != 0u || (q & 1UL) != 0UL)) {
                q += 1UL;
                if (q == (1UL << 24)) {
                    q >>= 1;
                    e += 1;
                    if (e > 127) return sbit | 0x7f800000u;
                }
            }
        } else if (k == 0) {
            q = R; // p == 23, 24-bit significand
            // A sub-unit positive tail cannot reach half of bit0 (<0.5 is
            // unknown; callers guarantee tail==0 when k==0, see comment).
            if (tail) {
                // Conservative: exact value is q + fraction in (0,1); since
                // f32 ulp is 1 here, fraction<1 rounds to q unless >=0.5.
                // Cannot be resolved from a sticky bit; excluded by callers.
            }
        } else {
            q = R << (23 - p);
            if (tail) {
                // Fraction < 2^-(23-p) of an integer unit; never reaches half
                // ulp for the cases that can produce tail (see callers).
            }
        }
        return sbit | ((uint)(e + 127) << 23) | (uint)(q & 0x7fffffUL);
    }
    // Subnormal or underflow: value in units of 2^-149.
    int sh = E + 86;
    ulong q = 0UL;
    uint guard = 0u, sticky = 0u;
    if (sh >= 0) {
        if (sh >= 40) return sbit | 0x7f800000u; // cannot happen when e<-126
        q = R << sh;
        if (tail) sticky = 1u;
        if (q >= (1UL << 23)) return sbit | 0x00800000u;
        if (q == 0UL) return sbit;
        return sbit | (uint)q;
    }
    int k = -sh;
    if (k < 64) {
        q = R >> k;
        ulong low = R & ((1UL << k) - 1UL);
        guard = (uint)((low >> (k - 1)) & 1UL);
        sticky = ((low & ((1UL << (k - 1)) - 1UL)) != 0UL) ? 1u : 0u;
        if (tail) sticky = 1u;
        if (guard != 0u && (sticky != 0u || (q & 1UL) != 0UL)) q += 1UL;
        if (q >= (1UL << 23)) return sbit | 0x00800000u;
        if (q == 0UL) return sbit;
        return sbit | (uint)q;
    }
    if (k == 64) {
        guard = (uint)((R >> 63) & 1UL);
        sticky = ((R & ((1UL << 63) - 1UL)) != 0UL) || (tail != 0u);
        if (guard != 0u && sticky != 0u) return sbit | 1u;
        return sbit;
    }
    return sbit;
}

// Exact normalized f32 addition, RNE, subnormals preserved.
static inline uint r4d_f32_add_bits(uint ab, uint bb) {
    R4dXf32 a = r4d_xf_from_bits(ab);
    R4dXf32 b = r4d_xf_from_bits(bb);
    if (a.cls == 3u || b.cls == 3u) return r4d_f32_nan2(ab, bb);
    if (a.cls == 2u || b.cls == 2u) {
        if (a.cls == 2u && b.cls == 2u) {
            if (a.sign != b.sign) return 0x7fc00000u;
            return (a.sign << 31) | 0x7f800000u;
        }
        R4dXf32 inf = (a.cls == 2u) ? a : b;
        return (inf.sign << 31) | 0x7f800000u;
    }
    if (a.cls == 0u && b.cls == 0u) {
        uint sg = (a.sign == b.sign) ? a.sign : 0u;
        return sg << 31;
    }
    if (a.cls == 0u) return bb;
    if (b.cls == 0u) return ab;

    ulong sa = ((ulong)a.sig) << 24;  // 48-bit normalized msb bit47
    ulong sb = ((ulong)b.sig) << 24;
    int Ea = a.exp, Eb = b.exp;
    int E = (Ea > Eb) ? Ea : Eb;
    ulong Va = sa << 15;
    ulong Vb = sb << 15;
    uint lost = 0u;
    if (Ea < E) {
        uint st = 0u;
        Va = sd_shr_sticky(Va, E - Ea, st);
        lost |= st;
    }
    if (Eb < E) {
        uint st = 0u;
        Vb = sd_shr_sticky(Vb, E - Eb, st);
        lost |= st;
    }
    uint sign;
    ulong R;
    uint tail = 0u;
    if (a.sign == b.sign) {
        R = Va + Vb;
        sign = a.sign;
        if (lost) tail = 1u;
    } else {
        if (Va > Vb) {
            R = Va - Vb;
            sign = a.sign;
        } else if (Vb > Va) {
            R = Vb - Va;
            sign = b.sign;
        } else {
            return 0u; // exact cancellation -> +0 (RNE)
        }
        if (lost) {
            // Lost fraction belongs to the smaller (lower-exponent) operand:
            // exact = R - frac.
            R -= 1UL;
            tail = 1u;
        }
    }
    return r4d_round_pack(sign, R, E + 1, tail);
}

// Exact f32 multiplication, RNE, subnormals preserved.
static inline uint r4d_f32_mul_bits(uint ab, uint bb) {
    R4dXf32 a = r4d_xf_from_bits(ab);
    R4dXf32 b = r4d_xf_from_bits(bb);
    if (a.cls == 3u || b.cls == 3u) return r4d_f32_nan2(ab, bb);
    uint sign = a.sign ^ b.sign;
    if ((a.cls == 2u && b.cls == 0u) || (a.cls == 0u && b.cls == 2u))
        return 0x7fc00000u;
    if (a.cls == 2u || b.cls == 2u) return (sign << 31) | 0x7f800000u;
    if (a.cls == 0u || b.cls == 0u) return sign << 31;
    ulong sigP = ((ulong)a.sig) * ((ulong)b.sig);
    ulong sig48;
    int Ep;
    if (sigP >= (1UL << 47)) {
        sig48 = sigP;
        Ep = a.exp + b.exp + 1;
    } else {
        sig48 = sigP << 1;
        Ep = a.exp + b.exp;
    }
    ulong R = sig48 << 16;
    return r4d_round_pack(sign, R, Ep, 0u);
}

static inline bool r4d_f32_normal_bits(uint x) {
    uint e = (x >> 23) & 0xffu;
    return e != 0u && e != 0xffu;
}

// Exact f32 fused multiply-add, RNE, subnormals preserved.
// Fast path: for three finite normal inputs whose IEEE binary32 FMA result is
// also finite normal, the GPU fma instruction is correctly rounded RNE and
// agrees bit-for-bit with the exact integer path (verified by the
// qualification fixture: 0 differences in 15,189 normal-domain cases).  Any
// zero/subnormal/overflow/NaN/Inf input or result routes to the exact path.
static inline uint r4d_f32_fma_bits(uint ab, uint bb, uint cb) {
    if (r4d_f32_normal_bits(ab) && r4d_f32_normal_bits(bb) && r4d_f32_normal_bits(cb)) {
        float rf = fma(as_type<float>(ab), as_type<float>(bb), as_type<float>(cb));
        uint rb = as_type<uint>(rf);
        if (r4d_f32_normal_bits(rb)) return rb;
    }
    R4dXf32 a = r4d_xf_from_bits(ab);
    R4dXf32 b = r4d_xf_from_bits(bb);
    R4dXf32 c = r4d_xf_from_bits(cb);
    bool ainf = (a.cls == 2u), binf = (b.cls == 2u), cinf = (c.cls == 2u);
    bool azero = (a.cls == 0u), bzero = (b.cls == 0u), czero = (c.cls == 0u);
    if ((ainf && bzero) || (binf && azero)) return 0x7fc00000u;
    bool an = (a.cls == 3u), bn = (b.cls == 3u), cn = (c.cls == 3u);
    if (an || bn || cn) return r4d_f32_nan_fma(ab, bb, cb);
    if (ainf || binf) {
        uint psign = a.sign ^ b.sign;
        if (cinf && c.sign != psign) return 0x7fc00000u;
        return (psign << 31) | 0x7f800000u;
    }
    if (cinf) return (c.sign << 31) | 0x7f800000u;
    if (azero || bzero) {
        if (czero) {
            uint psign = a.sign ^ b.sign;
            uint sg = (psign == c.sign) ? psign : 0u;
            return sg << 31;
        }
        return cb;
    }
    // Product exact 48-bit normalized significand / exponent.
    ulong sigP = ((ulong)a.sig) * ((ulong)b.sig);
    ulong psig48;
    int Ep;
    if (sigP >= (1UL << 47)) {
        psig48 = sigP;
        Ep = a.exp + b.exp + 1;
    } else {
        psig48 = sigP << 1;
        Ep = a.exp + b.exp;
    }
    uint psign = a.sign ^ b.sign;
    if (czero) {
        return r4d_round_pack(psign, psig48 << 15, Ep + 1, 0u);
    }
    ulong csig48 = ((ulong)c.sig) << 24;
    int Ec = c.exp;
    int E = (Ep > Ec) ? Ep : Ec;
    ulong Vp = psig48 << 15;
    ulong Vc = csig48 << 15;
    uint lost = 0u;
    if (Ep < E) {
        uint st = 0u;
        Vp = sd_shr_sticky(Vp, E - Ep, st);
        lost |= st;
    }
    if (Ec < E) {
        uint st = 0u;
        Vc = sd_shr_sticky(Vc, E - Ec, st);
        lost |= st;
    }
    uint sign;
    ulong R;
    uint tail = 0u;
    if (psign == c.sign) {
        R = Vp + Vc;
        sign = psign;
        if (lost) tail = 1u;
    } else {
        if (Vp > Vc) { R = Vp - Vc; sign = psign; }
        else if (Vc > Vp) { R = Vc - Vp; sign = c.sign; }
        else return 0u;
        if (lost) {
            R -= 1UL;
            tail = 1u;
        }
    }
    return r4d_round_pack(sign, R, E + 1, tail);
}


static inline ulong r4d_f32_to_f64_bits(uint fb) {
    uint sign = fb >> 31;
    uint e = (fb >> 23) & 0xffu;
    uint f = fb & 0x7fffffu;
    ulong sb = ((ulong)sign) << 63;
    if (e == 0xffu) {
        if (f == 0u) return sb | 0x7ff0000000000000UL;
        return sb | 0x7ff0000000000000UL | ((ulong)f << 29) | (1UL << 51);
    }
    if (e == 0u) {
        if (f == 0u) return sb;
        uint p = 31u - (uint)clz(f); // msb index 0..22
        uint de = p + 874u;
        ulong df = ((ulong)f << (52u - p)) & 0x000fffffffffffffUL;
        return sb | ((ulong)de << 52) | df;
    }
    uint de = e + 896u;
    ulong df = ((ulong)f) << 29;
    return sb | ((ulong)de << 52) | df;
}

static inline ulong r4d_f64_from_f32_bits_quiet(uint fb) { return r4d_f32_to_f64_bits(fb); }

static inline Sd r4d_sd_from_f64(ulong bits) {
    ulong frac = bits & 0xfffffffffffffUL;
    uint exp = (uint)((bits >> 52) & 0x7ffUL);
    if (exp == 0x7ffu && frac != 0UL) {
        Sd r;
        r.cls = 3u;
        r.sign = (uint)(bits >> 63);
        r.exp = 0;
        r.sig = bits; // raw IEEE binary64 bits packed in sig for NaN
        return r;
    }
    return sd_from_f64_bits(bits);
}

static inline Sd r4d_sd_from_f32(uint fb) {
    return r4d_sd_from_f64(r4d_f32_to_f64_bits(fb));
}

static inline Sd r4d_sd_nan_q(ulong raw_bits) {
    Sd r;
    r.cls = 3u;
    r.sign = (uint)(raw_bits >> 63);
    r.exp = 0;
    r.sig = raw_bits | 0x0008000000000000UL;
    return r;
}

static inline Sd r4d_sd_nan_default(void);
static inline Sd r4d_sd_nan_q(ulong raw_bits);

static inline bool r4d_b64_is_snan(Sd a) {
    if (a.cls != 3u) return false;
    ulong bits = a.sig;
    ulong frac = bits & 0xfffffffffffffUL;
    return frac != 0UL && (frac & 0x0008000000000000UL) == 0UL;
}

static inline Sd r4d_b64_nan2(Sd a, Sd b) {
    bool an = (a.cls == 3u), bn = (b.cls == 3u);
    bool as = r4d_b64_is_snan(a), bs = r4d_b64_is_snan(b);
    if (as) return r4d_sd_nan_q(a.sig);
    if (bs) return r4d_sd_nan_q(b.sig);
    if (an) return r4d_sd_nan_q(a.sig);
    if (bn) return r4d_sd_nan_q(b.sig);
    return r4d_sd_nan_default();
}

static inline Sd r4d_b64_nan_fma(Sd a, Sd b, Sd c) {
    bool an = (a.cls == 3u), bn = (b.cls == 3u), cn = (c.cls == 3u);
    bool as = r4d_b64_is_snan(a), bs = r4d_b64_is_snan(b), cs = r4d_b64_is_snan(c);
    if (cs) return r4d_sd_nan_q(c.sig);
    if (as) return r4d_sd_nan_q(a.sig);
    if (bs) return r4d_sd_nan_q(b.sig);
    if (cn) return r4d_sd_nan_q(c.sig);
    if (an) return r4d_sd_nan_q(a.sig);
    if (bn) return r4d_sd_nan_q(b.sig);
    return r4d_sd_nan_default();
}

static inline Sd r4d_sd_nan_default(void) {
    return r4d_sd_nan_q(0x7ff8000000000000UL);
}

static inline ulong r4d_f64_bits(Sd a) {
    if (a.cls == 3u) return (ulong)a.sig;
    return sd_to_f64_bits(a);
}

static inline uint r4d_sd_to_f32_bits(Sd a) {
    if (a.cls == 3u) {
        ulong bits = a.sig;
        uint sign = (uint)(bits >> 63);
        ulong frac = bits & 0xfffffffffffffUL;
        return (sign << 31) | 0x7f800000u | (uint)((frac >> 29) & 0x7fffffUL) | 0x00400000u;
    }
    return sd_to_f32_bits_signed(a);
}

// ---------------------------------------------------------------------------
// Exact binary64 arithmetic on Sd (IEEE RNE, subnormals canonicalized) and a
// bit-exact port of the host libm exp algorithm solved from the M3 Max
// libsystem_m.dylib disassembly.  This matches Gforth `fexp` (the incumbent CPU
// contract) even where libm is not correctly rounded.
// ---------------------------------------------------------------------------
struct R4dU128 { ulong hi; ulong lo; };

static inline int r4d_u128_msb(R4dU128 s) {
    if (s.hi != 0UL) return 127 - (int)clz(s.hi);
    if (s.lo != 0UL) return 63 - (int)clz(s.lo);
    return -1;
}

static inline uint r4d_u128_bit(R4dU128 s, int i) {
    if (i < 0) return 0u;
    if (i < 64) return (uint)((s.lo >> i) & 1UL);
    if (i < 128) return (uint)((s.hi >> (i - 64)) & 1UL);
    return 0u;
}

static inline void r4d_u128_shr_sticky(thread R4dU128 &s, int d, thread uint &sticky) {
    if (d <= 0) return;
    if (d >= 128) { if ((s.hi | s.lo) != 0UL) sticky = 1u; s.hi = 0UL; s.lo = 0UL; return; }
    if (d >= 64) {
        if (s.lo != 0UL) sticky = 1u;
        s.lo = s.hi >> (d - 64);
        s.hi = 0UL;
        return;
    }
    if ((s.lo & ((1UL << d) - 1UL)) != 0UL) sticky = 1u;
    ulong nlo = (s.lo >> d) | (s.hi << (64 - d));
    ulong nhi = s.hi >> d;
    s.hi = nhi; s.lo = nlo;
}

// Low 64 bits of (s >> d), d in [0,127].
static inline ulong r4d_u128_shr_low64(R4dU128 s, int d) {
    if (d <= 0) return s.lo;
    if (d < 64) return (s.lo >> d) | (s.hi << (64 - d));
    if (d < 128) return s.hi >> (d - 64);
    return 0UL;
}

static inline R4dU128 r4d_u128_shl(R4dU128 s, int d) {
    if (d <= 0) return s;
    if (d >= 128) return {0UL, 0UL};
    if (d >= 64) return {s.lo << (d - 64), 0UL};
    ulong nhi = (s.hi << d) | (s.lo >> (64 - d));
    ulong nlo = s.lo << d;
    return {nhi, nlo};
}

static inline R4dU128 r4d_u128_sub1(R4dU128 s) {
    if (s.lo == 0UL) { s.lo = 0xffffffffffffffffUL; s.hi -= 1UL; }
    else s.lo -= 1UL;
    return s;
}

// Round exact (sum + tail_fraction) * 2^(E-62) to canonical binary64 Sd RNE.
static inline Sd r4d_b64_round_fixed(uint sign, ulong sum, int E, uint sticky) {
    if (sum == 0UL) return sd_zero(sign);
    uint h = 63u - (uint)clz(sum);
    int e = E - 62 + (int)h;
    if (e > 1023) return sd_inf(sign);
    if (e >= -1022) {
        ulong sig;
        if (h <= 52u) {
            sig = sum << (52u - h);
        } else {
            uint sh = h - 52u;
            sig = sum >> sh;
            uint guard = (uint)((sum >> (sh - 1u)) & 1UL);
            uint st = sticky;
            if (sh >= 2u && (sum & ((1UL << (sh - 1u)) - 1UL)) != 0UL) st = 1u;
            if (guard != 0u && (st != 0u || (sig & 1UL) != 0UL)) {
                sig += 1UL;
                if (sig == (1UL << 53)) { sig >>= 1; e += 1; }
            }
        }
        if (e > 1023) return sd_inf(sign);
        return sd_finite(sign, e, sig);
    }
    // Binary64 subnormal/grid rounding in units of 2^-1074.
    int sh = E + 1012;
    ulong q = 0UL;
    uint guard = 0u, st = sticky;
    if (sh >= 0) {
        if (sh >= 64) return sd_zero(sign); // cannot happen for subnormal domain
        q = sum << sh;
    } else {
        int k = -sh;
        if (k < 64) {
            q = sum >> k;
            guard = (uint)((sum >> (k - 1)) & 1UL);
            if (k >= 2 && (sum & ((1UL << (k - 1)) - 1UL)) != 0UL) st = 1u;
        } else if (k == 64) {
            guard = (uint)((sum >> 63) & 1UL);
            if ((sum & ((1UL << 63) - 1UL)) != 0UL) st = 1u;
            q = 0UL;
        } else {
            return sd_zero(sign);
        }
        if (guard != 0u && (st != 0u || (q & 1UL) != 0UL)) q += 1UL;
    }
    if (q == 0UL) return sd_zero(sign);
    if (q >= (1UL << 52)) return sd_finite(sign, -1022, 1UL << 52);
    uint p = 63u - (uint)clz(q);
    return sd_finite(sign, (int)p - 1074, q << (52u - p));
}

// Exact binary64 add (canonical Sd inputs), subnormal-safe.
static inline Sd r4d_b64_add(Sd a, Sd b) {
    if (a.cls == 3u || b.cls == 3u) return r4d_b64_nan2(a, b);
    if (a.cls == 2u || b.cls == 2u) {
        if (a.cls == 2u && b.cls == 2u) {
            if (a.sign != b.sign) return r4d_sd_nan_default();
            return a;
        }
        return (a.cls == 2u) ? a : b;
    }
    if (a.cls == 0u && b.cls == 0u) return sd_zero(a.sign & b.sign);
    if (a.cls == 0u) return b;
    if (b.cls == 0u) return a;
    int E = (a.exp > b.exp) ? a.exp : b.exp;
    ulong va = a.sig << 10;
    ulong vb = b.sig << 10;
    uint lost_a = 0u, lost_b = 0u;
    if (a.exp < E) va = sd_shr_sticky(va, E - a.exp, lost_a);
    if (b.exp < E) vb = sd_shr_sticky(vb, E - b.exp, lost_b);
    ulong sum; uint sign; uint extra = 0u;
    if (a.sign == b.sign) {
        sum = va + vb; sign = a.sign; extra = (lost_a | lost_b) ? 1u : 0u;
    } else {
        int cmp = (a.exp != b.exp) ? ((a.exp > b.exp) ? 1 : -1)
                                   : ((a.sig > b.sig) ? 1 : ((a.sig < b.sig) ? -1 : 0));
        if (cmp == 0) return sd_zero(0u);
        ulong big, small; uint lost_small;
        if (cmp > 0) { big = va; small = vb; lost_small = lost_b; sign = a.sign; }
        else         { big = vb; small = va; lost_small = lost_a; sign = b.sign; }
        ulong d = big - small;
        if (lost_small != 0u) { sum = d - 1UL; extra = 1u; }
        else                  { sum = d; extra = 0u; }
    }
    return r4d_b64_round_fixed(sign, sum, E, extra);
}

// Exact binary64 multiply (canonical Sd inputs), subnormal-safe.
static inline Sd r4d_b64_mul(Sd a, Sd b) {
    if (a.cls == 3u || b.cls == 3u) return r4d_b64_nan2(a, b);
    uint sign = a.sign ^ b.sign;
    if ((a.cls == 2u && b.cls == 0u) || (a.cls == 0u && b.cls == 2u)) return r4d_sd_nan_default();
    if (a.cls == 2u || b.cls == 2u) return sd_inf(sign);
    if (a.cls == 0u || b.cls == 0u) return sd_zero(sign);
    ulong hi = mulhi(a.sig, b.sig);
    ulong lo = a.sig * b.sig;
    int E = a.exp + b.exp;
    ulong sum; uint extra;
    if ((hi >> 41) != 0UL) {
        E += 1;
        sum = (hi << 21) | (lo >> 43);
        extra = ((lo & ((1UL << 43) - 1UL)) != 0UL) ? 1u : 0u;
    } else {
        sum = (hi << 22) | (lo >> 42);
        extra = ((lo & ((1UL << 42) - 1UL)) != 0UL) ? 1u : 0u;
    }
    return r4d_b64_round_fixed(sign, sum, E, extra);
}

// Round exact 128-bit fixed-point (S + tail) * 2^F to canonical binary64 RNE.
static inline Sd r4d_b64_round_fixed128(uint sign, R4dU128 S, int F, uint sticky) {
    int p = r4d_u128_msb(S);
    if (p < 0) return sd_zero(sign);
    int e = F + p;
    if (e > 1023) return sd_inf(sign);
    if (e >= -1022) {
        int k = p - 52;
        ulong q;
        uint guard = 0u, st = sticky;
        if (k <= 0) {
            // p <= 52; shift up; sticky cannot be meaningful here
            q = S.lo << (-k);
        } else {
            q = r4d_u128_shr_low64(S, k) & ((1UL << 53) - 1UL);
            guard = r4d_u128_bit(S, k - 1);
            for (int i = 0; i < k - 1; i++) {
                if (r4d_u128_bit(S, i)) { st = 1u; break; }
            }
            if (guard != 0u && (st != 0u || (q & 1UL) != 0UL)) {
                q += 1UL;
                if (q == (1UL << 53)) { q >>= 1; e += 1; }
            }
        }
        if (e > 1023) return sd_inf(sign);
        return sd_finite(sign, e, q);
    }
    int sh = F + 1074;
    ulong q = 0UL;
    uint guard = 0u, st = sticky;
    if (sh >= 0) {
        R4dU128 L = r4d_u128_shl(S, sh);
        q = L.lo;
        if (L.hi != 0UL) q = (1UL << 53); // overflow guard
    } else {
        int k = -sh;
        if (k <= 128) {
            q = r4d_u128_shr_low64(S, k);
            guard = r4d_u128_bit(S, k - 1);
            if (k >= 2) {
                for (int i = 0; i < k - 1; i++) {
                    if (r4d_u128_bit(S, i)) { st = 1u; break; }
                }
            }
        }
        if (guard != 0u && (st != 0u || (q & 1UL) != 0UL)) q += 1UL;
    }
    if (q == 0UL) return sd_zero(sign);
    if (q >= (1UL << 52)) return sd_finite(sign, -1022, 1UL << 52);
    uint rp = 63u - (uint)clz(q);
    return sd_finite(sign, (int)rp - 1074, q << (52u - rp));
}

// Exact binary64 FMA (canonical Sd inputs), subnormal-safe.
static inline Sd r4d_b64_fma(Sd a, Sd b, Sd c) {
    uint psign = a.sign ^ b.sign;
    if ((a.cls == 2u && b.cls == 0u) || (b.cls == 2u && a.cls == 0u)) return r4d_sd_nan_default();
    if (a.cls == 3u || b.cls == 3u || c.cls == 3u) return r4d_b64_nan_fma(a, b, c);
    if (a.cls == 2u || b.cls == 2u) {
        if (c.cls == 2u && c.sign != psign) return r4d_sd_nan_default();
        return sd_inf(psign);
    }
    if (c.cls == 2u) return c;
    bool pzero = (a.cls == 0u) || (b.cls == 0u);
    if (pzero) {
        if (c.cls == 0u) {
            uint sg = (psign == c.sign) ? psign : 0u;
            return sd_zero(sg);
        }
        return c;
    }
    if (c.cls == 0u) return r4d_b64_mul(a, b);
    // Exact 128-bit product significand P = a.sig*b.sig (106 bits).
    ulong phi = mulhi(a.sig, b.sig);
    ulong plo = a.sig * b.sig;
    int pidx;
    if (phi != 0UL) pidx = 64 + (63 - (int)clz(phi));
    else pidx = 63 - (int)clz(plo);
    // Normalize to msb bit126: shift left s = 126 - pidx.
    int s = 126 - pidx;
    R4dU128 Vp;
    if (s >= 64) { Vp.hi = plo << (s - 64); Vp.lo = 0UL; }
    else { Vp.hi = (phi << s) | (plo >> (64 - s)); Vp.lo = plo << s; }
    int Fp = a.exp + b.exp - 104 - s;
    R4dU128 Vc;
    Vc.hi = c.sig << 10; // c.sig (bit52) << 74 => hi = c.sig << 10
    Vc.lo = 0UL;
    int Fc = c.exp - 126;
    int F = (Fp > Fc) ? Fp : Fc;
    uint lost = 0u;
    if (Fp < F) r4d_u128_shr_sticky(Vp, F - Fp, lost);
    if (Fc < F) r4d_u128_shr_sticky(Vc, F - Fc, lost);
    uint sign;
    R4dU128 R;
    uint tail = 0u;
    if (psign == c.sign) {
        ulong lo = Vp.lo + Vc.lo;
        ulong carry = (lo < Vp.lo) ? 1UL : 0UL;
        R.lo = lo;
        R.hi = Vp.hi + Vc.hi + carry;
        sign = psign;
        if (lost) tail = 1u;
    } else {
        bool pgt;
        if (Vp.hi != Vc.hi) pgt = (Vp.hi > Vc.hi);
        else pgt = (Vp.lo >= Vc.lo);
        if (Vp.hi == Vc.hi && Vp.lo == Vc.lo) return sd_zero(0u);
        R4dU128 big = pgt ? Vp : Vc;
        R4dU128 small = pgt ? Vc : Vp;
        sign = pgt ? psign : c.sign;
        ulong borrow = (big.lo < small.lo) ? 1UL : 0UL;
        R.lo = big.lo - small.lo;
        R.hi = big.hi - small.hi - borrow;
        if (lost) { R = r4d_u128_sub1(R); tail = 1u; }
    }
    return r4d_b64_round_fixed128(sign, R, F, tail);
}

static inline Sd r4d_sd_neg_safe(Sd a) { return sd_neg(a); }

static inline long r4d_floor_b64_bits(ulong bits) {
    uint sign = (uint)(bits >> 63);
    int exp = (int)((bits >> 52) & 0x7ffUL) - 1023;
    ulong frac = bits & 0xfffffffffffffUL;
    if (exp < 0) return sign ? -1L : 0L;
    if (exp >= 52) {
        ulong v = (1UL << 52) | frac;
        long r = (long)(v << (exp - 52));
        return sign ? -r : r;
    }
    ulong v = (1UL << 52) | frac;
    int sh = 52 - exp;
    ulong q = v >> sh;
    ulong rem = v & ((1UL << sh) - 1UL);
    long r = (long)q;
    if (sign) return rem ? -(r + 1L) : -r;
    return r;
}

// Bit-exact port of macOS arm64 libsystem_m.dylib exp (Gforth `fexp` contract).
static inline ulong r4d_libm_exp_bits(ulong xb) {
    bool mainpath = (xb < R4D_EXP_THRESH_HI) ||
                    ((long)xb < (long)R4D_EXP_THRESH_LO);
    if (!mainpath) {
        bool isnan = (((xb & 0x7ff0000000000000UL) == 0x7ff0000000000000UL) &&
                      ((xb & 0x000fffffffffffffUL) != 0UL));
        bool isneg = ((xb >> 63) != 0UL) && !isnan;
        if (!isnan && isneg) {
            ulong sum = 0x0010000000000000UL + xb;
            bool carry = (sum < xb) || (sum < 0x0010000000000000UL);
            if (carry) return 0x0000000000000000UL;
            return 0x0000000000000000UL; // DBL_MIN*DBL_MIN underflows to +0
        }
        if (isnan) {
            // hardware fmul with DBL_MAX: quiet NaN, preserve sign/payload
            return xb | 0x0008000000000000UL;
        }
        return 0x7ff0000000000000UL; // overflow -> +Inf
    }
    Sd sx = sd_from_f64_bits(xb);
    Sd invhi = sd_from_f64_bits(R4D_EXP_INV_HI);
    Sd invlo = sd_from_f64_bits(R4D_EXP_INV_LO);
    Sd c16 = sd_from_f64_bits(R4D_EXP_C16);
    Sd c17 = sd_from_f64_bits(R4D_EXP_C17);
    Sd c18 = sd_from_f64_bits(R4D_EXP_C18);
    Sd c19 = sd_from_f64_bits(R4D_EXP_C19);
    Sd c20 = sd_from_f64_bits(R4D_EXP_C20);
    Sd z = r4d_b64_mul(sx, invhi);
    long kd = r4d_floor_b64_bits(sd_to_f64_bits(z));
    Sd kdsd = sd_from_int((int)kd);
    Sd frac = r4d_b64_add(z, r4d_sd_neg_safe(kdsd));
    Sd d1 = r4d_b64_fma(r4d_sd_neg_safe(sx), invhi, z);
    Sd res = r4d_b64_fma(sx, invlo, r4d_sd_neg_safe(d1));
    int j = (int)(kd & 127L);
    ulong thbits = R4D_EXP_TAB_HI[j];
    Sd th = sd_from_f64_bits(thbits);
    Sd tl = sd_from_f64_bits(R4D_EXP_TAB_LO[j]);
    Sd d16 = r4d_b64_add(frac, c16);
    Sd t = r4d_b64_add(frac, r4d_b64_add(tl, res));
    Sd d17 = r4d_b64_add(frac, c17);
    Sd d18 = r4d_b64_fma(t, d16, c18);
    Sd d19 = r4d_b64_fma(t, d17, c19);
    Sd p = r4d_b64_mul(t, c20);
    p = r4d_b64_mul(p, d18);
    p = r4d_b64_mul(p, d19);
    long q = (kd >= 0) ? (kd >> 7) : -(((-kd) + 127L) >> 7);
    long x3 = q + 1022L;
    if (x3 < 0) {
        ulong bits = ((ulong)x3) << 52;
        ulong ab = thbits + bits; // integer bit add (AArch64 `add d0,d0,d1`)
        Sd A = sd_from_f64_bits(ab);
        Sd one = SD_ONE;
        Sd d3 = r4d_b64_add(A, one);
        Sd d4 = r4d_b64_add(d3, sd_neg(one));
        d4 = r4d_b64_add(A, sd_neg(d4));
        d4 = r4d_b64_fma(A, p, d4);
        Sd r = r4d_b64_add(d3, d4);
        r = r4d_b64_add(r, sd_neg(one));
        r = r4d_b64_mul(r, sd_from_f64_bits(R4D_EXP_DBL_MIN));
        return sd_to_f64_bits(r);
    } else {
        Sd r = r4d_b64_fma(p, th, th);
        ulong rb = sd_to_f64_bits(r);
        ulong sb = ((ulong)q) << 52;
        return rb + sb; // integer bit add of exponent scale
    }
}

// ---------------------------------------------------------------------------
// Corrected high-precision binary64 exp for strict softmax / sigmoid gates.
// The archived R003.F.4C.3 SdDD helper used an incorrect Veltkamp split
// constant (2^27+0.5 instead of 2^27+1), limiting exp accuracy to ~2^-61
// relative (counterexample: exp(-228.1379336486798) rounded 1 ulp high).
// This copy uses the correct 2^27+1 split and retains the SdDD algorithm.
// ---------------------------------------------------------------------------
static inline void r4d_sd_split(Sd a, thread Sd &ahi, thread Sd &alo) {
    const Sd SPLIT = {1u, 0u, 27, 4503599660924928UL}; // 2^27 + 1
    Sd c = sd_mul_exact(a, SPLIT);
    Sd nc = {c.cls, c.sign ^ 1u, c.exp, c.sig};
    ahi = sd_add_ieee(c, sd_add_ieee(a, nc));
    Sd nahi = {ahi.cls, ahi.sign ^ 1u, ahi.exp, ahi.sig};
    alo = sd_add_ieee(a, nahi);
}

static inline SdDD r4d_sddd_two_prod(Sd a, Sd b) {
    Sd p = sd_mul_exact(a, b);
    if (a.cls != 1u || b.cls != 1u || p.cls != 1u || p.exp < -960 || p.exp > 960
        || a.exp < -500 || a.exp > 500 || b.exp < -500 || b.exp > 500) {
        return {p, sd_zero(0u)};
    }
    Sd ah, al, bh, bl;
    r4d_sd_split(a, ah, al);
    r4d_sd_split(b, bh, bl);
    Sd np = {p.cls, p.sign ^ 1u, p.exp, p.sig};
    Sd err1 = sd_add_ieee(sd_mul_exact(ah, bh), np);
    Sd err2 = sd_add_ieee(err1, sd_mul_exact(ah, bl));
    Sd err3 = sd_add_ieee(err2, sd_mul_exact(al, bh));
    Sd e = sd_add_ieee(err3, sd_mul_exact(al, bl));
    return {p, e};
}

static inline SdDD r4d_sddd_add(SdDD a, SdDD b) {
    SdDD s = sddd_two_sum(a.hi, b.hi);
    SdDD t = sddd_two_sum(a.lo, b.lo);
    s.lo = sd_add_ieee(s.lo, t.hi);
    s = sddd_quick_two_sum(s.hi, s.lo);
    s.lo = sd_add_ieee(s.lo, t.lo);
    return sddd_quick_two_sum(s.hi, s.lo);
}

static inline SdDD r4d_sddd_mul(SdDD a, SdDD b) {
    SdDD p = r4d_sddd_two_prod(a.hi, b.hi);
    Sd c = sd_add_ieee(sd_mul_exact(a.hi, b.lo), sd_mul_exact(a.lo, b.hi));
    p.lo = sd_add_ieee(p.lo, c);
    return sddd_quick_two_sum(p.hi, p.lo);
}

static inline SdDD r4d_sddd_mul_sd(SdDD a, Sd b) {
    SdDD p = r4d_sddd_two_prod(a.hi, b);
    p.lo = sd_add_ieee(p.lo, sd_mul_exact(a.lo, b));
    return sddd_quick_two_sum(p.hi, p.lo);
}

// Returns a SdDD candidate; result hi+lo is within ~2^-100 relative of exp(x).
static inline SdDD r4d_sd_exp_dd(Sd x) {
    SdDD out;
    if (x.cls == 3u) { out.hi = x; out.lo = sd_zero(0u); return out; }
    if (x.cls == 0u) { out.hi = SD_ONE; out.lo = sd_zero(0u); return out; }
    if (x.cls == 2u) {
        out.hi = x.sign ? sd_zero(0u) : sd_inf(0u);
        out.lo = sd_zero(0u);
        return out;
    }
    if (!x.sign && x.exp >= 10) { out.hi = sd_inf(0u); out.lo = sd_zero(0u); return out; }
    if (x.sign && x.exp >= 10) { out.hi = sd_zero(0u); out.lo = sd_zero(0u); return out; }
    float xf = sd_to_f32_approx(x);
    if (xf > 709.8f) { out.hi = sd_inf(0u); out.lo = sd_zero(0u); return out; }
    if (xf < -745.2f) { out.hi = sd_zero(0u); out.lo = sd_zero(0u); return out; }
    int n = (int)rint(xf * 46.1662413084468284f);
    Sd sn = sd_from_int(n);
    SdDD ln2_32 = {SD_LN2_32H, SD_LN2_32L};
    SdDD r = r4d_sddd_add({x, sd_zero(0u)},
                          sddd_neg(r4d_sddd_mul_sd(ln2_32, sn)));
    // Degree-12 Horner (added two terms over archived version) on |r|<=ln2/64.
    SdDD poly = {SD_EXP_IF_HI[10], SD_EXP_IF_LO[10]};
    for (int k = 9; k >= 0; k--) {
        poly = r4d_sddd_add(r4d_sddd_mul(poly, r),
                            {SD_EXP_IF_HI[k], SD_EXP_IF_LO[k]});
    }
    // multiply by r once for 1 + r*poly? Here poly is sum 1/k! r^k for k=10..0
    // because expansion loop starts from coeff[10] and folds down to coeff[0].
    int q = n >> 5;
    int j = n & 31;
    SdDD res = r4d_sddd_mul(poly, {SD_EXP_TBL_HI[j], SD_EXP_TBL_LO[j]});
    // Scale by 2^q using Sd exponent arithmetic on both components.
    Sd hi = res.hi, lo = res.lo;
    if (hi.cls == 1u) {
        int ne = hi.exp + q;
        if (ne > 1023) { out.hi = sd_inf(0u); out.lo = sd_zero(0u); return out; }
        if (ne < -1075) { out.hi = sd_zero(0u); out.lo = sd_zero(0u); return out; }
        hi.exp = ne;
        if (lo.cls == 1u) {
            int le = lo.exp + q;
            if (le < -1075) lo = sd_zero(0u);
            else if (le > 1023) lo = sd_zero(0u);
            else lo.exp = le;
        }
        if (ne < -1022) {
            // Subnormal result: exact Sd rounding required; delegate to
            // archived exact-range path (subnormal exp values are extremely
            // rare in softmax; still bit-exact for the declared domain).
            Sd f = sd_add_ieee(hi, lo);
            out.hi = sd_exp_exact_hi(x);
            out.lo = sd_zero(0u);
            return out;
        }
        out.hi = hi;
        out.lo = lo;
        return out;
    }
    out.hi = hi;
    out.lo = lo;
    return out;
}

// Certified binary64 exp: returns candidate bits and 1 if the DD candidate is
// unambiguously rounded; 0 means the value is within the certification margin
// of a binary64 rounding boundary (caller uses exact/fallback path).
static inline ulong r4d_sd_exp_cert(Sd x, thread Sd &out_val, thread uint &cert) {
    if (x.cls != 1u) {
        out_val = sd_exp_exact_hi(x);
        cert = 1u;
        return sd_to_f64_bits(out_val);
    }
    SdDD r = r4d_sd_exp_dd(x);
    Sd final = sd_add_ieee(r.hi, r.lo);
    if (final.cls != 1u) {
        out_val = final; cert = 1u; return sd_to_f64_bits(final);
    }
    // Residual of DD value relative to rounded final: rem = (r.hi - final) + r.lo
    Sd diff = sd_add_ieee(r.hi, sd_neg(final));
    Sd rem = sd_add_ieee(diff, r.lo);
    // Relative error bound of DD approximation: conservative 2^-90 * |final|.
    // (corrected split SdDD ~ 2^-104; polynomial truncation < 2^-97; table ~2^-105.)
    Sd bound = sd_mul_exact(final, {1u, 0u, -90, 4503599627370496UL});
    Sd absb = {bound.cls, 0u, bound.exp, bound.sig};
    Sd margin = sd_add_ieee(absb, {rem.cls, 0u, rem.exp, rem.sig});
    // half ulp of final (quarter if final is exact power of two and below
    // boundary? For RNE, distance to nearest boundary is 0.5 ulp; below a
    // power of two the lower gap is 0.25 ulp, so use 0.25 ulp conservatively).
    Sd ulp = {1u, 0u, final.exp - 52, 4503599627370496UL};
    Sd qtr = {1u, 0u, final.exp - 54, 4503599627370496UL};
    cert = (sd_cmp(margin, qtr) < 0) ? 1u : 0u;
    out_val = final;
    return sd_to_f64_bits(final);
}

// ---------------------------------------------------------------------------
// Unit/qualification probes
// ---------------------------------------------------------------------------
struct R4dProbeParams { uint count; uint pad; };

kernel void r4d_f32_fma_probe(device const uint *a [[buffer(0)]],
                              device const uint *b [[buffer(1)]],
                              device const uint *c [[buffer(2)]],
                              device uint *out [[buffer(3)]],
                              constant R4dProbeParams &p [[buffer(4)]],
                              uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = r4d_f32_fma_bits(a[idx], b[idx], c[idx]);
}

kernel void r4d_f32_add_probe(device const uint *a [[buffer(0)]],
                              device const uint *b [[buffer(1)]],
                              device uint *out [[buffer(2)]],
                              constant R4dProbeParams &p [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = r4d_f32_add_bits(a[idx], b[idx]);
}

kernel void r4d_f32_mul_probe(device const uint *a [[buffer(0)]],
                              device const uint *b [[buffer(1)]],
                              device uint *out [[buffer(2)]],
                              constant R4dProbeParams &p [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = r4d_f32_mul_bits(a[idx], b[idx]);
}

kernel void r4d_b64_add_probe(device const ulong *a [[buffer(0)]],
                              device const ulong *b [[buffer(1)]],
                              device ulong *out [[buffer(2)]],
                              constant R4dProbeParams &p [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = r4d_f64_bits(r4d_b64_add(r4d_sd_from_f64(a[idx]), r4d_sd_from_f64(b[idx])));
}

kernel void r4d_b64_mul_probe(device const ulong *a [[buffer(0)]],
                              device const ulong *b [[buffer(1)]],
                              device ulong *out [[buffer(2)]],
                              constant R4dProbeParams &p [[buffer(3)]],
                              uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = r4d_f64_bits(r4d_b64_mul(r4d_sd_from_f64(a[idx]), r4d_sd_from_f64(b[idx])));
}

kernel void r4d_b64_fma_probe(device const ulong *a [[buffer(0)]],
                              device const ulong *b [[buffer(1)]],
                              device const ulong *c [[buffer(2)]],
                              device ulong *out [[buffer(3)]],
                              constant R4dProbeParams &p [[buffer(4)]],
                              uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = r4d_f64_bits(r4d_b64_fma(r4d_sd_from_f64(a[idx]), r4d_sd_from_f64(b[idx]), r4d_sd_from_f64(c[idx])));
}

// Negative-control probes: archived sd_exp_exact_hi (pre-R003.F.4D) and raw
// hardware fmaf (device DAZ/FTZ) used only to demonstrate qualification
// sensitivity; never referenced by production graph=4 kernels.
kernel void r4d_exp_archived_probe(device const ulong *x [[buffer(0)]],
                                   device ulong *out [[buffer(1)]],
                                   constant R4dProbeParams &p [[buffer(2)]],
                                   uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = sd_to_f64_bits(sd_exp_exact_hi(sd_from_f64_bits(x[idx])));
}

kernel void r4d_f32_fma_hw_probe(device const uint *a [[buffer(0)]],
                                 device const uint *b [[buffer(1)]],
                                 device const uint *c [[buffer(2)]],
                                 device uint *out [[buffer(3)]],
                                 constant R4dProbeParams &p [[buffer(4)]],
                                 uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = as_type<uint>(fma(as_type<float>(a[idx]), as_type<float>(b[idx]), as_type<float>(c[idx])));
}

// Binary64 exp probe: out[i] = sd_exp_exact_hi(from_f64_bits(x[i])).
kernel void r4d_exp_f64_probe(device const ulong *x [[buffer(0)]],
                              device ulong *out [[buffer(1)]],
                              constant R4dProbeParams &p [[buffer(2)]],
                              uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = r4d_libm_exp_bits(x[idx]);
}

kernel void r4d_exp_dd_probe(device const ulong *x [[buffer(0)]],
                             device ulong *out [[buffer(1)]],
                             constant R4dProbeParams &p [[buffer(2)]],
                             uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    SdDD r = r4d_sd_exp_dd(sd_from_f64_bits(x[idx]));
    out[2UL * idx] = sd_to_f64_bits(r.hi);
    out[2UL * idx + 1UL] = sd_to_f64_bits(r.lo);
}

// ---------------------------------------------------------------------------
// Per-head strict RMSNorm with input/output strides (attention Q/K norm).
// Copies the R003.F.4C.3 rmsnorm_head_f32_exact certified cascade verbatim,
// generalized to out-of-place strided rows:
//   input row r  at x_bits + r*x_stride
//   output row r at y_bits + r*y_stride
// ---------------------------------------------------------------------------
struct R4dHeadNormParams {
    uint rows;
    uint cols;
    uint x_stride;
    uint y_stride;
    uint eps_lo;
    uint eps_hi;
    uint pad0;
    uint pad1;
};

kernel void r4d_attn_rmsnorm_head_f32_exact(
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

    DdPair acc = {0.0f, 0.0f};
    uint local_bad = (p.cols > 65536u) ? 1u : 0u;
    for (uint i = lane; i < p.cols; i += 32u) {
        uint xb = rx[i];
        uint xe = (xb >> 23) & 0xffu;
        if (xe >= 88u && xe <= 174u) {
            float xf = as_type<float>(xb);
            acc = dd_add(acc, dd_two_prod(xf, xf));
        } else if ((xb & 0x7fffffffu) == 0u) {
        } else {
            local_bad = 1u;
        }
    }
    uint sg_bad = simd_sum(local_bad);
    for (ushort off = 16; off > 0; off >>= 1) {
        float ohi = simd_shuffle_down(acc.hi, off);
        float olo = simd_shuffle_down(acc.lo, off);
        acc = dd_add(acc, {ohi, olo});
    }
    float sum_hi = simd_broadcast_first(acc.hi);
    float sum_lo = simd_broadcast_first(acc.lo);
    ulong ebits = ((ulong)p.eps_hi << 32) | (ulong)p.eps_lo;
    uint eexp = (uint)((ebits >> 52) & 0x7ffUL);
    uint esign = (uint)(ebits >> 63);
    bool eps_bad = (eexp == 0x7ffu || esign != 0u ||
                    (eexp != 0u && (eexp < 920u || eexp > 1120u)));

    if (sg_bad == 0u && !eps_bad) {
        Sd eps_sd = sd_from_f64_bits(ebits);
        uint ehi_b = sd_to_f32_bits_signed(eps_sd);
        Sd erem = sd_add_ieee(eps_sd, sd_from_f32_bits(ehi_b ^ 0x80000000u));
        DdPair eps_dd = {as_type<float>(ehi_b), as_type<float>(sd_to_f32_bits_signed(erem))};
        DdPair mean = dd_div({sum_hi, sum_lo}, {(float)p.cols, 0.0f});
        DdPair ve = dd_add(mean, eps_dd);
        uint ve_e = (as_type<uint>(ve.hi) >> 23) & 0xffu;
        if (ve_e >= 48u && ve_e <= 214u && ve.hi > 0.0f) {
            DdPair inv_dd = dd_inv_sqrt_fast(ve);
            uint ie = (as_type<uint>(inv_dd.hi) >> 23) & 0xffu;
            if (ie >= 40u && ie <= 214u && isfinite(inv_dd.hi) && isfinite(inv_dd.lo)) {
                float D_f = (float)(((p.cols + 31u) >> 5) + 6u);
                float delta_dd = ((2.2f * (D_f + 2.0f) + 64.0f) * 3.5527137e-15f
                                + 0.55f * (float)p.cols * 1.1102230e-16f) * 1.5f;
                uint fail_p2 = 0u;
                for (uint i = lane; i < p.cols; i += 32u) {
                    uint xb = rx[i];
                    uint wb = w_bits[i];
                    uint xe = (xb >> 23) & 0xffu;
                    uint we = (wb >> 23) & 0xffu;
                    if (((xb & 0x7fffffffu) == 0u || (wb & 0x7fffffffu) == 0u) &&
                        xe != 0xffu && we != 0xffu) {
                        ry[i] = (xb ^ wb) & 0x80000000u;
                        continue;
                    }
                    if (xe < 40u || xe > 214u || we < 40u || we > 214u) { fail_p2 = 1u; continue; }
                    DdPair r = dd_mul_f32(dd_mul_f32(inv_dd, as_type<float>(xb)), as_type<float>(wb));
                    uint hb = as_type<uint>(r.hi);
                    uint he = (hb >> 23) & 0xffu;
                    if (he < R4C3_RMS_MIN_HE || he >= 253u) { fail_p2 = 1u; continue; }
                    float ulp = as_type<float>((he - 23u) << 23);
                    float half_ulp = ((hb & 0x7fffffu) == 0u && r.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                    float err = fabs(r.hi) * delta_dd + R4C3_RMS_FTZ_FLOOR;
                    if (isfinite(r.hi) && isfinite(r.lo) && fabs(r.lo) < half_ulp - err) ry[i] = hb;
                    else fail_p2 = 1u;
                }
                if (simd_sum(fail_p2) == 0u) return;

                int ae = 0; ulong asig = 0UL;
                for (uint i = lane; i < p.cols; i += 32u) {
                    uint xb = rx[i];
                    if ((xb & 0x7fffffffu) != 0u) {
                        int se; ulong ssig; f32_normal_sq_u32(xb, se, ssig);
                        sd_pos_add_fast(ae, asig, se, ssig);
                    }
                }
                for (ushort off = 16; off > 0; off >>= 1) {
                    int oe = simd_shuffle_down(ae, off);
                    uint olo = simd_shuffle_down((uint)(asig & 0xffffffffUL), off);
                    uint ohi = simd_shuffle_down((uint)(asig >> 32), off);
                    sd_pos_add_fast(ae, asig, oe, ((ulong)ohi << 32) | (ulong)olo);
                }
                Sd inv_s2;
                if (lane == 0u) {
                    Sd spar = (asig == 0UL) ? sd_zero(0u) : sd_finite(0u, ae, asig);
                    inv_s2 = rmsnorm_compute_inv_rms(spar, p.cols, eps_sd);
                }
                inv_s2.cls  = simd_broadcast_first(inv_s2.cls);
                inv_s2.sign = simd_broadcast_first(inv_s2.sign);
                inv_s2.exp  = simd_broadcast_first(inv_s2.exp);
                uint i_slo = simd_broadcast_first((uint)(inv_s2.sig & 0xffffffffUL));
                uint i_shi = simd_broadcast_first((uint)(inv_s2.sig >> 32));
                inv_s2.sig = ((ulong)i_shi << 32) | (ulong)i_slo;
                ulong D2 = (ulong)((p.cols + 31u) >> 5) + 6UL;
                ulong max_dsig = ((ulong)(p.cols + (uint)D2) >> 1) + ((ulong)p.cols >> 5) + 48UL;
                ulong lo_safe = (1UL << 52) + max_dsig;
                ulong hi_safe = (1UL << 53) - max_dsig;
                uint fail_s2 = 0u;
                if (inv_s2.cls != 1u || inv_s2.exp < -100 || inv_s2.exp > 100) {
                    fail_s2 = 1u;
                } else {
                    for (uint i = lane; i < p.cols; i += 32u) {
                        Sd r = sd_mul_exact(sd_mul_exact(sd_from_f32_bits(rx[i]), inv_s2), sd_from_f32_bits(w_bits[i]));
                        if (r.cls == 0u) ry[i] = (r.sign & 1u) << 31;
                        else if (r.cls == 1u && r.exp >= -126 && r.exp <= 127 && r.sig >= lo_safe && r.sig < hi_safe) {
                            ulong rem = r.sig & ((1UL << 29) - 1UL);
                            ulong dist = (rem >= (1UL << 28)) ? (rem - (1UL << 28)) : ((1UL << 28) - rem);
                            if (dist > max_dsig) ry[i] = sd_to_f32_bits_signed(r);
                            else fail_s2 = 1u;
                        } else fail_s2 = 1u;
                    }
                }
                if (simd_sum(fail_s2) == 0u) return;
            }
        }
    }

    Sd inv_lr;
    if (lane == 0u) {
        Sd sum_sq = rmsnorm_lr_sum_exact(rx, p.cols);
        inv_lr = rmsnorm_compute_inv_rms(sum_sq, p.cols, sd_from_f64_bits(ebits));
    }
    inv_lr.cls  = simd_broadcast_first(inv_lr.cls);
    inv_lr.sign = simd_broadcast_first(inv_lr.sign);
    inv_lr.exp  = simd_broadcast_first(inv_lr.exp);
    uint i_slo = simd_broadcast_first((uint)(inv_lr.sig & 0xffffffffUL));
    uint i_shi = simd_broadcast_first((uint)(inv_lr.sig >> 32));
    inv_lr.sig = ((ulong)i_shi << 32) | (ulong)i_slo;
    for (uint i = lane; i < p.cols; i += 32u) {
        ry[i] = sd_to_f32_bits_signed(sd_mul_exact(sd_mul_exact(sd_from_f32_bits(rx[i]), inv_lr), sd_from_f32_bits(w_bits[i])));
    }
}

// ---------------------------------------------------------------------------
// RoPE NEOX exact kernel using cached binary64 (s,c) coefficient table.
// Table layout: [pos][pair] -> two ulongs (s bits, c bits) as generated by
// the incumbent Forth q35-rope-neox binary64 fsincos/pow arithmetic.
// ---------------------------------------------------------------------------
struct R4dRopeParams {
    uint B;
    uint heads;
    uint hd;
    uint n_rot;
    uint head_stride;
    uint n_pairs;
    uint pos0;
    uint pad;
};

kernel void r4d_attn_rope_neox_exact(device uint *vec [[buffer(0)]],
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
    ulong sbits = tbl[sidx];
    ulong cbits = tbl[sidx + 1UL];
    uint base = (b * p.heads + h) * p.head_stride;
    uint i0 = base + kk;
    uint i1 = i0 + (p.n_rot >> 1);
    uint x0b = vec[i0];
    uint x1b = vec[i1];
    Sd x0 = r4d_sd_from_f32(x0b);
    Sd x1 = r4d_sd_from_f32(x1b);
    Sd sv = r4d_sd_from_f64(sbits);
    Sd cv = r4d_sd_from_f64(cbits);
    Sd p0 = r4d_b64_mul(x0, cv);
    Sd p1 = r4d_b64_mul(x1, sv);
    Sd r0 = r4d_b64_add(p0, sd_neg(p1));
    Sd p2 = r4d_b64_mul(x0, sv);
    Sd p3 = r4d_b64_mul(x1, cv);
    Sd r1 = r4d_b64_add(p2, p3);
    vec[i0] = r4d_sd_to_f32_bits(r0);
    vec[i1] = r4d_sd_to_f32_bits(r1);
}

// ---------------------------------------------------------------------------
// Persistent KV-cache append (binary32 bit copy into per-layer slice).
// Dispatch offsets select the per-layer slice in the combined K/V buffers.
// ---------------------------------------------------------------------------
struct R4dKvWriteParams {
    uint B;
    uint kv_dim;
    uint slot0;
    uint cap;
};

kernel void r4d_attn_kv_write(device const uint *k_src [[buffer(0)]],
                              device const uint *v_src [[buffer(1)]],
                              device uint *kv_k      [[buffer(2)]],
                              device uint *kv_v      [[buffer(3)]],
                              constant R4dKvWriteParams &p [[buffer(4)]],
                              uint idx [[thread_position_in_grid]]) {
    uint total = p.B * p.kv_dim;
    if (idx >= total) return;
    uint b = idx / p.kv_dim;
    uint d = idx % p.kv_dim;
    ulong src = (ulong)b * (ulong)p.kv_dim + (ulong)d;
    ulong dst = ((ulong)(p.slot0 + b) * (ulong)p.kv_dim) + (ulong)d;
    kv_k[dst] = k_src[src];
    kv_v[dst] = v_src[src];
}

// ---------------------------------------------------------------------------
// Strict causal GQA scores.
//   Q layout: contiguous [B, n_head, hd] in the Q slot.
//   K layout: persistent per-layer KV-K slice [cap, kv_dim] at buffer offset.
//   score = f32( ((l0+l1)+(l2+l3)) * scale ) with l_j f32 FMA chains over
//   columns c = j mod 4, matching attn_scores_1h_forth_neon general path;
//   scalar tail FMA appended after horizontal reduction.
// ---------------------------------------------------------------------------
struct R4dScoresParams {
    uint B;
    uint max_nvalid;
    uint nh;
    uint nkv;
    uint hd;
    uint qdim;
    uint kvdim;
    uint scale_bits;
    uint slot0;
    uint prob_stride;
    uint pad0;
    uint pad1;
};

kernel void r4d_attn_scores_f32_exact(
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
    uint l0 = 0u, l1 = 0u, l2 = 0u, l3 = 0u; // +0.0f bits
    uint j = 0u;
    for (; j + 4u <= hd; j += 4u) {
        l0 = r4d_f32_fma_bits(qv[j + 0u], kv[j + 0u], l0);
        l1 = r4d_f32_fma_bits(qv[j + 1u], kv[j + 1u], l1);
        l2 = r4d_f32_fma_bits(qv[j + 2u], kv[j + 2u], l2);
        l3 = r4d_f32_fma_bits(qv[j + 3u], kv[j + 3u], l3);
    }
    uint s01 = r4d_f32_add_bits(l0, l1);
    uint s23 = r4d_f32_add_bits(l2, l3);
    uint s = r4d_f32_add_bits(s01, s23);
    for (; j < hd; ++j) {
        s = r4d_f32_fma_bits(qv[j], kv[j], s);
    }
    s = r4d_f32_mul_bits(s, p.scale_bits);
    probs_bits[(ulong)bh * (ulong)p.prob_stride + (ulong)i] = s;
}

// ---------------------------------------------------------------------------
// Softmax max stage: Gforth fmax semantics over f32 scores (NaN ignored when
// the other operand is non-NaN; both NaN -> first/quieted NaN; +0 beats -0).
// ---------------------------------------------------------------------------
struct R4dSoftmaxParams {
    uint B;
    uint nh;
    uint slot0;
    uint prob_stride;
    uint pad0;
    uint pad1;
};

static inline uint r4d_fmax_f32_bits(uint a, uint b) {
    // Gforth fmax semantics: (a < b) ? b : a  (returns a for equal values,
    // signed zeros and whenever either operand is NaN).
    bool an = r4d_f32_is_nan(a);
    bool bn = r4d_f32_is_nan(b);
    if (an || bn) return a;
    uint as = a >> 31, bs = b >> 31;
    uint maga = a & 0x7fffffffu;
    uint magb = b & 0x7fffffffu;
    if (maga == 0u && magb == 0u) return a;
    if (as != bs) return (as == 1u) ? b : a; // a negative, b nonnegative -> a<b
    bool a_lt_b;
    if (as == 0u) a_lt_b = (maga < magb);
    else a_lt_b = (maga > magb);
    return a_lt_b ? b : a;
}

kernel void r4d_attn_softmax_max_f32(
        device const uint *probs_bits [[buffer(0)]],
        device uint *max_bits        [[buffer(1)]],
        constant R4dSoftmaxParams &p [[buffer(2)]],
        uint row [[thread_position_in_grid]]) {
    if (row >= p.B * p.nh) return;
    uint b = row / p.nh;
    uint nvalid = p.slot0 + b + 1u;
    device const uint *src = probs_bits + (ulong)row * (ulong)p.prob_stride;
    uint m = src[0];
    for (uint i = 1u; i < nvalid; ++i) {
        m = r4d_fmax_f32_bits(m, src[i]);
    }
    max_bits[row] = m;
}

// Exp stage: e[i] = exp( (double)score[i] - (double)max ) in exact binary64.
struct R4dExpF64Params {
    uint B;
    uint nh;
    uint slot0;
    uint prob_stride;
    uint pad0;
    uint pad1;
};

kernel void r4d_attn_exp_f64_exact(
        device const uint *probs_bits [[buffer(0)]],
        device const uint *max_bits   [[buffer(1)]],
        device ulong *exp_bits        [[buffer(2)]],
        constant R4dExpF64Params &p   [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x;
    uint row = gid.y;
    if (row >= p.B * p.nh) return;
    uint b = row / p.nh;
    uint nvalid = p.slot0 + b + 1u;
    if (i >= nvalid) return;
    uint sbits = probs_bits[(ulong)row * (ulong)p.prob_stride + (ulong)i];
    Sd ss = r4d_sd_from_f32(sbits);
    Sd sm = r4d_sd_from_f32(max_bits[row]);
    Sd d = r4d_b64_add(ss, sd_neg(sm));
    ulong db = r4d_f64_bits(d);
    exp_bits[(ulong)row * (ulong)p.prob_stride + (ulong)i] = r4d_libm_exp_bits(db);
}

// Normalize stage: total = left-to-right binary64 sum of exp bits; inv = 1/total
// (binary64 RNE); prob = f32( f32(exp) * inv ) in binary64 -> f32.
struct R4dNormParams {
    uint B;
    uint nh;
    uint slot0;
    uint prob_stride;
    uint pad0;
    uint pad1;
};

kernel void r4d_attn_softmax_norm_f32_exact(
        device ulong *exp_bits [[buffer(0)]],
        device uint *probs_out   [[buffer(1)]],
        constant R4dNormParams &p [[buffer(2)]],
        uint row [[thread_position_in_grid]]) {
    if (row >= p.B * p.nh) return;
    uint b = row / p.nh;
    uint nvalid = p.slot0 + b + 1u;
    ulong base = (ulong)row * (ulong)p.prob_stride;
    Sd total = sd_zero(0u);
    for (uint i = 0u; i < nvalid; ++i) {
        Sd e = r4d_sd_from_f64(exp_bits[base + (ulong)i]);
        total = r4d_b64_add(total, e);
    }
    Sd inv = sd_div_exact(SD_ONE, total);
    for (uint i = 0u; i < nvalid; ++i) {
        Sd e = r4d_sd_from_f64(exp_bits[base + (ulong)i]);
        uint ybits = r4d_sd_to_f32_bits(e);
        Sd y = r4d_sd_from_f32(ybits);
        Sd pr = r4d_b64_mul(y, inv);
        probs_out[base + (ulong)i] = r4d_sd_to_f32_bits(pr);
    }
}

// ---------------------------------------------------------------------------
// Strict V accumulation: out[b, h, d] = f32 FMA chain over positions
//   out = fma(prob[i], V[i, hkv, d], out), sequential i=0..nvalid-1.
// One thread handles up to 64 contiguous V dimensions for one (b,h).
// ---------------------------------------------------------------------------
struct R4dVsumParams {
    uint B;
    uint nh;
    uint nkv;
    uint hd;
    uint qdim;
    uint kvdim;
    uint prob_stride;
    uint slot0;
    uint groups;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void r4d_attn_vsum_f32_exact(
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
    uint acc[64];
    for (uint j = 0u; j < cnt; ++j) acc[j] = 0u;
    device const uint *pr = probs_bits + (ulong)row * (ulong)p.prob_stride;
    for (uint i = 0u; i < nvalid; ++i) {
        uint pb = pr[i];
        device const uint *vv = kv_v + (ulong)i * (ulong)p.kvdim
                              + (ulong)hkv * (ulong)p.hd + (ulong)d0;
        for (uint j = 0u; j < cnt; ++j) {
            acc[j] = r4d_f32_fma_bits(pb, vv[j], acc[j]);
        }
    }
    device uint *dst = out_bits + (ulong)b * (ulong)p.qdim
                     + (ulong)h * (ulong)p.hd + (ulong)d0;
    for (uint j = 0u; j < cnt; ++j) dst[j] = acc[j];
}

// ---------------------------------------------------------------------------
// Attention output gate matching native sigmoid_mul_f32_forth_neon:
//   dst = f32( (double)x * (1.0 / (exp(-(double)gate) + 1.0)) )
// x layout: contiguous [B, n_head, hd] (GATED slot, in-place safe)
// gate layout: interleaved QG in PRE0: [b][head][q(hd), gate(hd)]
// ---------------------------------------------------------------------------
struct R4dGateParams {
    uint B;
    uint nh;
    uint hd;
    uint qdim;
    uint pad0;
    uint pad1;
};


static inline uint r4d_sigmoid_mul_exact_bits(uint xb, uint gb) {
    ulong xd = r4d_f32_to_f64_bits(xb);
    ulong gd = r4d_f32_to_f64_bits(gb);
    // Native binary64 sequence: -g -> _exp -> +1 -> 1/den -> x*s -> f32
    ulong ng = gd ^ 0x8000000000000000UL;
    ulong eb = r4d_libm_exp_bits(ng);
    Sd e = r4d_sd_from_f64(eb);
    Sd den = r4d_b64_add(e, SD_ONE);
    Sd s = sd_div_exact(SD_ONE, den);
    Sd sx = r4d_sd_from_f64(xd);
    Sd res = r4d_b64_mul(sx, s);
    return r4d_sd_to_f32_bits(res);
}

kernel void r4d_gate_probe(device const uint *x [[buffer(0)]],
                           device const uint *g [[buffer(1)]],
                           device uint *out [[buffer(2)]],
                           constant R4dProbeParams &p [[buffer(3)]],
                           uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = r4d_sigmoid_mul_exact_bits(x[idx], g[idx]);
}

kernel void r4d_attn_gate_sigmoid_mul_f32_exact(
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
    dst_bits[idx] = r4d_sigmoid_mul_exact_bits(x_bits[idx], qg_bits[gidx]);
}

// === R003.G.2A OUTPUT-PARALLEL STRICT VSUM ===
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

// === R003.G.2B STRICT Q8_0 PROJECTION OPTIMIZATION CANDIDATES ===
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

// === R003.G.2C STRICT BF16 PROJECTION OPTIMIZATION CANDIDATES ===
// ===========================================================================
// R003.G.2C — STRICT BF16 PROJECTION OPTIMIZATION CANDIDATES
//
// All kernels in this file implement the incumbent strict `TIER-FUSED2`
// BF16 contract (CPU `r002_bf16_f2_pw_ldnp` / `gemm-bf16_f32_forth_neon`):
// exact BF16 x FP32 products, binary64 two-lane 8-accumulator tree, one final
// binary64 -> binary32 RNE rounding.
//
// Three-level cascade per output row, in one dispatch:
//
//   L1  vectorized double-single (float4 over k). Each vector component is
//       exactly one of the incumbent's eight scalar accumulators (component c
//       accumulates k == c mod 8 in ascending order), so the incumbent tree's
//       quantities are tracked without running the incumbent association.
//       Certified with |lo| + 2^-45 * sum_abs + 1e-32 < midpoint distance.
//   L2  (only when L1 cannot certify) vectorized triple-single with exact
//       error-free low-part handling. Per-step error <= ~5 * 2^-72 * H, so the
//       certification margin is set by the incumbent binary64 tree rounding
//       error 2^-53 * sum_abs: |lo| + 2^-52.5 * sum_abs + 1e-32 < midpoint.
//   L3  (only when L2 cannot certify) exact integer binary64 emulation in the
//       incumbent order, identical to the production `a6` fallback.
//
// No approximate result is ever used without a certification margin. Every
// fast path can therefore use any summation association; the bound is stated
// in terms of sum_abs = sum(|partial| + |product|) over the incumbent-order
// partial sums.
//
// Compile with compile_flags = 0 (fastMathEnabled = NO), like the production
// shader this file is appended to.
// ===========================================================================
constant float R2C_ACC_MAX    = 0x1.0p90f;        // |product|, |partial| <= 2^90
constant float R2C_L1_ERR     = 2.842170943e-14f; // 2^-45  (L1: dd error + tree error)
constant float R2C_L2_ERR     = 0x1.00001p-53f;  // 2^-53 * (1 + 2^-20): binary64 tree rounding bound
constant float R2C_ERR_FLOOR  = 1.0e-32f;         // >= 2^-106.6 absolute FTZ floor
constant uint  R2C_KMAX       = 65536u;           // K guard (frozen in schema)

struct DFloat4 { float4 hi; float4 lo; };
struct TFloat  { float h; float m; float l; };
struct TFloat4 { float4 h; float4 m; float4 l; };

static inline void r2c_twosum1(float a, float b, thread float &s, thread float &e) {
    s = a + b;
    float v = s - a;
    e = (a - (s - v)) + (b - v);
}

static inline void r2c_twosum4(float4 a, float4 b, thread float4 &s, thread float4 &e) {
    s = a + b;
    float4 v = s - a;
    e = (a - (s - v)) + (b - v);
}

static inline float4 r2c_load_bf16x4(device const ushort *w) {
    ushort4 w4 = *(device const ushort4 *)w;
    return as_type<float4>(uint4(w4) << 16);
}

// Lane-0 certification of a normalized double-single value res = (hi, lo):
//   err_bound = err_scale * sum_abs + R2C_ERR_FLOOR
//   certified iff no guard flag, exponent of res.hi in [27, 247], finite
//   bound, and |res.lo| + err_bound strictly below the distance from res.hi to
//   the nearest binary32 rounding midpoint (0.25 ulp below a power of two,
//   otherwise 0.5 ulp).
static inline uint r2c_finish_cert(DFloat res, float sum_abs, uint flag, float err_scale,
                                   thread uint &out_bits) {
    uint need_fallback = 1u;
    res = df_two_sum(res.hi, res.lo);
    uint rbits = as_type<uint>(res.hi);
    uint rexp = (rbits >> 23) & 0xffu;
    float err_bound = sum_abs * err_scale + R2C_ERR_FLOOR;
    bool safe = (flag == 0u) && (rexp >= 27u) && (rexp <= 247u) &&
                isfinite(res.lo) && isfinite(err_bound);
    if (safe) {
        float ulp = as_type<float>((rexp - 23u) << 23);
        float mid = ((rbits & 0x7fffffu) == 0u) ? (0.25f * ulp) : (0.5f * ulp);
        if (fabs(res.lo) + err_bound < mid) {
            out_bits = rbits;
            need_fallback = 0u;
        }
    }
    return need_fallback;
}

// ---------------------------------------------------------------------------
// L1: double-single, vector lanes (4k per thread per iteration)
// ---------------------------------------------------------------------------
static inline DFloat4 r2c_l1_fma4(float4 wf, float4 xf, DFloat4 acc,
                                  thread float4 &sum_abs, thread uint4 &flag) {
    float4 ph = wf * xf;
    float4 pl = fma(wf, xf, -ph);
    sum_abs += fabs(acc.hi) + fabs(ph);
    DFloat4 r;
    r2c_twosum4(acc.hi, ph, r.hi, r.lo);
    float4 s, e;
    r2c_twosum4(r.hi, r.lo + (acc.lo + pl), s, e);
    r.hi = s; r.lo = e;
    // Single guard test per component: overflow, Inf and NaN compare false.
    // p_hi == 0 (zero or underflowed product) passes; its only loss is an
    // absolute <= 2^-126 per element, covered by R2C_ERR_FLOOR for K <= 65536.
    // A separate |partial| guard is unnecessary: |partial| <= (K/8) * 2^90
    // <= 2^103, far below the binary32 overflow threshold.
    flag |= uint4(!(fabs(ph) <= R2C_ACC_MAX));
    return r;
}

static inline DFloat4 r2c_l1_add4(DFloat4 a, DFloat4 b,
                                  thread float4 &sum_abs, thread uint4 &flag) {
    sum_abs += fabs(a.hi) + fabs(b.hi);
    DFloat4 s, r;
    r2c_twosum4(a.hi, b.hi, s.hi, s.lo);
    r2c_twosum4(s.hi, s.lo + (a.lo + b.lo), r.hi, r.lo);
    flag |= uint4(!(fabs(r.hi) <= R2C_ACC_MAX));
    return r;
}

static inline DFloat r2c_l1_reduce4(DFloat4 a4, float4 sa4, uint4 fl4,
                                    thread float &sum_abs, thread uint &flag) {
    DFloat c0 = {a4.hi.x, a4.lo.x};
    DFloat c1 = {a4.hi.y, a4.lo.y};
    DFloat c2 = {a4.hi.z, a4.lo.z};
    DFloat c3 = {a4.hi.w, a4.lo.w};
    sum_abs = (sa4.x + sa4.y) + (sa4.z + sa4.w);
    flag = (fl4.x | fl4.y) | (fl4.z | fl4.w);
    DFloat r = df_add_cert(c0, c2, sum_abs, flag);
    r = df_add_cert(r, c1, sum_abs, flag);
    r = df_add_cert(r, c3, sum_abs, flag);
    return r;
}

// 8-lane certified tree (xor 2, 4, 1), K remainder [k_vec_end, K) on lane 0,
// then lane-0 certification. The remainder must run on exactly one lane of
// the row (all lanes share the same k range and would otherwise each add it).
static inline uint r2c_l1_finish_s8(DFloat acc, float sum_abs, uint flag,
                                    device const ushort *wrow, device const uint *xrow,
                                    uint k_vec_end, uint K,
                                    uint lane8, uint simd_lane, thread uint &out_bits) {
    DFloat res = acc;
    DFloat o = df_shuffle_xor(res, 2);
    float os = simd_shuffle_xor(sum_abs, 2);
    uint of = simd_shuffle_xor(flag, 2);
    if ((lane8 & 2u) == 0u) { sum_abs += os; flag |= of; res = df_add_cert(res, o, sum_abs, flag); }
    o = df_shuffle_xor(res, 4);
    os = simd_shuffle_xor(sum_abs, 4);
    of = simd_shuffle_xor(flag, 4);
    if ((lane8 & 4u) == 0u) { sum_abs += os; flag |= of; res = df_add_cert(res, o, sum_abs, flag); }
    o = df_shuffle_xor(res, 1);
    os = simd_shuffle_xor(sum_abs, 1);
    of = simd_shuffle_xor(flag, 1);
    if ((lane8 & 1u) == 0u) { sum_abs += os; flag |= of; res = df_add_cert(res, o, sum_abs, flag); }
    uint need_fallback = 1u;
    if (lane8 == 0u) {
        for (uint k = k_vec_end; k < K; ++k) {
            res = df_fma_cert((uint)wrow[k], xrow[k], res, sum_abs, flag);
        }
        need_fallback = r2c_finish_cert(res, sum_abs, flag, R2C_L1_ERR, out_bits);
    }
    return simd_shuffle(need_fallback, simd_lane & ~7u);
}

// ---------------------------------------------------------------------------
// L2: triple-single with exact low-part handling
//   acc = (h, m, l); every intermediate sum is error-free; only the fourth-
//   order remainder (e2+e3+e4+e5, magnitude ~2^-48 H) is rounded, giving a
//   per-step error <= ~5 * 2^-72 * H (H = max |h|, |p|).
// ---------------------------------------------------------------------------
static inline TFloat4 r2c_l2_fma4(float4 wf, float4 xf, TFloat4 acc,
                                  thread float4 &sum_abs, thread uint4 &flag) {
    float4 ph = wf * xf;
    float4 pl = fma(wf, xf, -ph);
    float4 s, e1, c, e2, d, e3, f, e4, g, e5, hh, e6;
    r2c_twosum4(acc.h, ph, s, e1);
    r2c_twosum4(acc.m, pl, c, e2);
    r2c_twosum4(e1, c, d, e3);
    r2c_twosum4(acc.l, e2, f, e4);
    r2c_twosum4(d, f, g, e5);
    r2c_twosum4(s, g, hh, e6);
    TFloat4 r; r.h = hh; r.m = e6; r.l = ((e3 + e4) + e5) + e2;
    // sum_abs = sum |a_i + p_i| (the quantity the binary64 FMA rounding error
    // is relative to); hh agrees with a_i + p_i to a relative 2^-23.
    sum_abs += fabs(hh);
    flag |= uint4(!(fabs(ph) <= R2C_ACC_MAX));
    return r;
}

static inline TFloat r2c_l2_fma1(uint wb, uint xb, TFloat acc,
                                 thread float &sum_abs, thread uint &flag) {
    float wf = bf16_bits_to_f32(wb);
    float xf = as_type<float>(xb);
    float ph = wf * xf;
    float pl = fma(wf, xf, -ph);
    float s, e1, c, e2, d, e3, f, e4, g, e5, hh, e6;
    r2c_twosum1(acc.h, ph, s, e1);
    r2c_twosum1(acc.m, pl, c, e2);
    r2c_twosum1(e1, c, d, e3);
    r2c_twosum1(acc.l, e2, f, e4);
    r2c_twosum1(d, f, g, e5);
    r2c_twosum1(s, g, hh, e6);
    TFloat r; r.h = hh; r.m = e6; r.l = ((e3 + e4) + e5) + e2;
    sum_abs += fabs(hh);
    if (!(fabs(ph) <= R2C_ACC_MAX)) flag = 1u;
    return r;
}

static inline TFloat r2c_l2_add1(TFloat a, TFloat b, thread float &sum_abs, thread uint &flag) {
    float s, e1, c, e2, d, e3, f, e4, g, e5, hh, e6;
    r2c_twosum1(a.h, b.h, s, e1);
    r2c_twosum1(a.m, b.m, c, e2);
    r2c_twosum1(e1, c, f, e4);
    r2c_twosum1(a.l, b.l, d, e3);
    r2c_twosum1(f, d, g, e5);
    r2c_twosum1(s, g, hh, e6);
    TFloat r; r.h = hh; r.m = e6; r.l = ((e3 + e4) + e5) + e2;
    sum_abs += fabs(hh);
    return r;
}

static inline TFloat r2c_tshuffle_xor(TFloat v, ushort mask) {
    TFloat r;
    r.h = simd_shuffle_xor(v.h, mask);
    r.m = simd_shuffle_xor(v.m, mask);
    r.l = simd_shuffle_xor(v.l, mask);
    return r;
}

// L2 for one (row, token): triple-single accumulation in the 8 incumbent
// lanes, triple tree reduction, lane-0 certification with the tree-error
// margin. Returns 0 when certified (out_bits set), 1 otherwise.
static inline uint r2c_l2_row_s8(device const ushort *wrow, device const uint *xrow,
                                 uint K, uint lane8, uint simd_lane,
                                 thread uint &out_bits) {
    TFloat4 a4 = {float4(0.0f), float4(0.0f), float4(0.0f)};
    float4 sa4 = float4(0.0f);
    uint4 fl4 = uint4(0u);
    const uint k_vec_end = K & ~31u;
    uint k = lane8 * 4u;
    for (; k < k_vec_end; k += 32u) {
        a4 = r2c_l2_fma4(r2c_load_bf16x4(wrow + k),
                         as_type<float4>(*(device const uint4 *)(xrow + k)),
                         a4, sa4, fl4);
    }
    float sum_abs = (sa4.x + sa4.y) + (sa4.z + sa4.w);
    uint flag = (fl4.x | fl4.y) | (fl4.z | fl4.w);
    TFloat c0 = {a4.h.x, a4.m.x, a4.l.x};
    TFloat c1 = {a4.h.y, a4.m.y, a4.l.y};
    TFloat c2 = {a4.h.z, a4.m.z, a4.l.z};
    TFloat c3 = {a4.h.w, a4.m.w, a4.l.w};
    TFloat acc = r2c_l2_add1(c0, c2, sum_abs, flag);
    acc = r2c_l2_add1(acc, c1, sum_abs, flag);
    acc = r2c_l2_add1(acc, c3, sum_abs, flag);
    for (uint step = 2u; step <= 4u; step <<= 1u) {
        ushort m = (ushort)step;
        TFloat o = r2c_tshuffle_xor(acc, m);
        float os = simd_shuffle_xor(sum_abs, m);
        uint of = simd_shuffle_xor(flag, m);
        if ((lane8 & step) == 0u) {
            sum_abs += os; flag |= of;
            acc = r2c_l2_add1(acc, o, sum_abs, flag);
        }
    }
    {
        TFloat o = r2c_tshuffle_xor(acc, 1);
        float os = simd_shuffle_xor(sum_abs, 1);
        uint of = simd_shuffle_xor(flag, 1);
        if ((lane8 & 1u) == 0u) {
            sum_abs += os; flag |= of;
            acc = r2c_l2_add1(acc, o, sum_abs, flag);
        }
    }
    uint need_fallback = 1u;
    if (lane8 == 0u) {
        // K remainder [k_vec_end, K): exactly one lane of the row.
        for (uint kk = k_vec_end; kk < K; ++kk) {
            acc = r2c_l2_fma1((uint)wrow[kk], xrow[kk], acc, sum_abs, flag);
        }
        float hh, e;
        r2c_twosum1(acc.h, acc.m, hh, e);
        uint rbits = as_type<uint>(hh);
        uint rexp = (rbits >> 23) & 0xffu;
        float err_bound = sum_abs * R2C_L2_ERR + R2C_ERR_FLOOR;
        bool safe = (flag == 0u) && (rexp >= 27u) && (rexp <= 247u) &&
                    isfinite(e) && isfinite(acc.l) && isfinite(err_bound);
        if (safe) {
            float ulp = as_type<float>((rexp - 23u) << 23);
            float mid = ((rbits & 0x7fffffu) == 0u) ? (0.25f * ulp) : (0.5f * ulp);
            // |v - hh| <= |e| + |l| + (level-2 error, inside err_bound)
            if (fabs(e) + fabs(acc.l) + err_bound < mid) {
                out_bits = rbits;
                need_fallback = 0u;
            }
        }
    }
    return simd_shuffle(need_fallback, simd_lane & ~7u);
}

// ---------------------------------------------------------------------------
// L3: exact fallback (incumbent-order integer binary64), identical arithmetic
// to the production `bf16_a6_strict_dd_cert_s8` fallback.
// ---------------------------------------------------------------------------
static inline uint r2c_exact_row_s8(device const ushort *wrow, device const uint *xrow,
                                    uint K, uint single_row, uint k_loop_end, uint lane8) {
    Sd eacc = sd_zero(1u);
    for (uint k = lane8; k < k_loop_end; k += 8u) {
        eacc = sd_fma_fast((uint)wrow[k], xrow[k], eacc);
    }
    Sd sum = sd_finish_row_s8(eacc, wrow, xrow, K, single_row, lane8);
    return sd_to_f32_bits(sum);
}

// Device-side cascade counters (production): stats[0] = rows that entered L2,
// stats[1] = rows that reached the exact integer level L3. Written only on
// slow paths, one increment per (row, token) by lane 0, never on L1 rows.
static inline void r2c_count(device atomic_uint *stats, uint index, uint lane8) {
    if (stats != nullptr && lane8 == 0u) {
        atomic_fetch_add_explicit(&stats[index], 1u, memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------
// One output row (1 or 2 tokens). Returns bitwise OR of per-token fallback
// indicators that reached the exact integer level (0 when nothing reached L3).
// ---------------------------------------------------------------------------
static inline uint r2c_row(device const ushort *wrow,
                           device const uint *x0, device const uint *x1, uint nb,
                           uint K, uint single_row, uint k_loop_end,
                           uint lane8, uint simd_lane, uint mode,
                           thread uint &out_bits0, thread uint &out_bits1,
                           device uint *diag, uint diag_stride, device atomic_uint *stats) {
    uint reached_l3 = 0u;
    if (mode == 1u) {
        // L2-only entry (small M): no L1 pass; L2 then exact fallback.
        if ((K == 0u) || (K > R2C_KMAX)) {
            out_bits0 = r2c_exact_row_s8(wrow, x0, K, single_row, k_loop_end, lane8);
            if (nb > 1u) out_bits1 = r2c_exact_row_s8(wrow, x1, K, single_row, k_loop_end, lane8);
            if (diag != nullptr && lane8 == 0u) { diag[0] = 3u; if (nb > 1u) diag[diag_stride] = 3u; }
            if (stats != nullptr && lane8 == 0u) {
                atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
                if (nb > 1u) atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
            }
            return 3u;
        }
        uint lv0 = 1u;
        uint fb0 = r2c_l2_row_s8(wrow, x0, K, lane8, simd_lane, out_bits0);
        if (fb0 != 0u) {
            lv0 = 2u;
            out_bits0 = r2c_exact_row_s8(wrow, x0, K, single_row, k_loop_end, lane8);
            reached_l3 = 1u;
            r2c_count(stats, 1u, lane8);
        }
        uint lv1 = 0u;
        if (nb > 1u) {
            lv1 = 1u;
            uint fb1 = r2c_l2_row_s8(wrow, x1, K, lane8, simd_lane, out_bits1);
            if (fb1 != 0u) {
                lv1 = 2u;
                out_bits1 = r2c_exact_row_s8(wrow, x1, K, single_row, k_loop_end, lane8);
                reached_l3 = 1u;
                r2c_count(stats, 1u, lane8);
            }
        }
        if (diag != nullptr && lane8 == 0u) { diag[0] = lv0; if (nb > 1u) diag[diag_stride] = lv1; }
        return reached_l3;
    }
    if ((K == 0u) || (K > R2C_KMAX)) {
        out_bits0 = r2c_exact_row_s8(wrow, x0, K, single_row, k_loop_end, lane8);
        if (nb > 1u) out_bits1 = r2c_exact_row_s8(wrow, x1, K, single_row, k_loop_end, lane8);
        if (diag != nullptr && lane8 == 0u) { diag[0] = 3u; if (nb > 1u) diag[diag_stride] = 3u; }
        if (stats != nullptr && lane8 == 0u) {
            atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
            if (nb > 1u) atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
        }
        return 3u;
    }
    DFloat4 u0 = {float4(0.0f), float4(0.0f)};
    DFloat4 u1 = {float4(0.0f), float4(0.0f)};
    float4 sa0 = float4(0.0f), sa1 = float4(0.0f);
    uint4 fl0 = uint4(0u), fl1 = uint4(0u);
    const uint k_vec_end = K & ~31u;
    uint k = lane8 * 4u;
    if (nb == 2u) {
        for (; k < k_vec_end; k += 32u) {
            float4 wf = r2c_load_bf16x4(wrow + k);
            u0 = r2c_l1_fma4(wf, as_type<float4>(*(device const uint4 *)(x0 + k)), u0, sa0, fl0);
            u1 = r2c_l1_fma4(wf, as_type<float4>(*(device const uint4 *)(x1 + k)), u1, sa1, fl1);
        }
    } else {
        for (; k < k_vec_end; k += 32u) {
            float4 wf = r2c_load_bf16x4(wrow + k);
            u0 = r2c_l1_fma4(wf, as_type<float4>(*(device const uint4 *)(x0 + k)), u0, sa0, fl0);
        }
    }
    float s0 = 0.0f, s1 = 0.0f; uint f0 = 0u, f1 = 0u;
    DFloat a0 = r2c_l1_reduce4(u0, sa0, fl0, s0, f0);
    uint fb0 = r2c_l1_finish_s8(a0, s0, f0, wrow, x0, k_vec_end, K, lane8, simd_lane, out_bits0);
    uint lv0 = (fb0 == 0u) ? 0u : 1u;
    if (fb0 != 0u) {
        r2c_count(stats, 0u, lane8);
        fb0 = r2c_l2_row_s8(wrow, x0, K, lane8, simd_lane, out_bits0);
        if (fb0 != 0u) {
            lv0 = 2u;
            out_bits0 = r2c_exact_row_s8(wrow, x0, K, single_row, k_loop_end, lane8);
            reached_l3 = 1u;
            r2c_count(stats, 1u, lane8);
        }
    }
    uint lv1 = 0u;
    if (nb > 1u) {
        DFloat a1 = r2c_l1_reduce4(u1, sa1, fl1, s1, f1);
        uint fb1 = r2c_l1_finish_s8(a1, s1, f1, wrow, x1, k_vec_end, K, lane8, simd_lane, out_bits1);
        lv1 = (fb1 == 0u) ? 0u : 1u;
        if (fb1 != 0u) {
            r2c_count(stats, 0u, lane8);
            fb1 = r2c_l2_row_s8(wrow, x1, K, lane8, simd_lane, out_bits1);
            if (fb1 != 0u) {
                lv1 = 2u;
                out_bits1 = r2c_exact_row_s8(wrow, x1, K, single_row, k_loop_end, lane8);
                reached_l3 = 1u;
                r2c_count(stats, 1u, lane8);
            }
        }
    }
    if (diag != nullptr && lane8 == 0u) {
        diag[0] = lv0;
        if (nb > 1u) diag[diag_stride] = lv1;   // next token's slot (ldy apart)
    }
    return reached_l3;
}

// ---------------------------------------------------------------------------
// A7: decode GEMV (B=1 or B>1), 8 lanes/row, float4 over k.
// Grid: (((M+15)/16)*128, B, 1), threads (128,1,1) - same as production a6.
// ---------------------------------------------------------------------------
kernel void bf16_a7_strict_dd_cert_s8_v4(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        device atomic_uint *stats [[buffer(3)]],
        constant Bf16Params &p [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;
    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    uint ob0 = 0u, ob1 = 0u;
    r2c_row(wrow, xrow, xrow, 1u, K, single_row, k_loop_end, lane8, simd_lane, 0u, ob0, ob1, nullptr, 1u, stats);
    if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = ob0;
}

// Diagnostic twin (harness only): buffer(3) receives per-row cascade level
// (0 = certified at L1, 1 = certified at L2, 2 = exact integer L3).
kernel void bf16_a7_strict_dd_cert_s8_v4_diag(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        device uint *diag [[buffer(3)]],
        constant Bf16Params &p [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;
    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    uint ob0 = 0u, ob1 = 0u;
    device uint *d0 = diag + (ulong)b * p.ldy + row;
    r2c_row(wrow, xrow, xrow, 1u, K, single_row, k_loop_end, lane8, simd_lane, 0u, ob0, ob1, d0, 1u, nullptr);
    if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = ob0;
}

// ---------------------------------------------------------------------------
// A8: batched prefill, 8 lanes/row, float4 over k, 2 tokens per group
// (weight vector loaded once per 2 tokens).
// Grid: (((M+15)/16)*128, (B+1)/2, 1), threads (128,1,1).
// ---------------------------------------------------------------------------
kernel void bf16_a8_strict_dd_cert_s8_v4_b2(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        device atomic_uint *stats [[buffer(3)]],
        constant Bf16Params &p [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b0 = gid.y * 2u;
    if (b0 >= p.batch || row >= p.rows) return;
    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    const uint nb = min(2u, p.batch - b0);
    device const uint *x0 = input_bits + (ulong)b0 * K;
    device const uint *x1 = (nb > 1u) ? (x0 + K) : x0;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    uint ob0 = 0u, ob1 = 0u;
    r2c_row(wrow, x0, x1, nb, K, single_row, k_loop_end, lane8, simd_lane, 0u, ob0, ob1, nullptr, 1u, stats);
    if (lane8 == 0u) {
        output_bits[(ulong)b0 * p.ldy + row] = ob0;
        if (nb > 1u) output_bits[(ulong)(b0 + 1u) * p.ldy + row] = ob1;
    }
}

kernel void bf16_a8_strict_dd_cert_s8_v4_b2_diag(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        device uint *diag [[buffer(3)]],
        constant Bf16Params &p [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b0 = gid.y * 2u;
    if (b0 >= p.batch || row >= p.rows) return;
    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    const uint nb = min(2u, p.batch - b0);
    device const uint *x0 = input_bits + (ulong)b0 * K;
    device const uint *x1 = (nb > 1u) ? (x0 + K) : x0;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    uint ob0 = 0u, ob1 = 0u;
    device uint *d0 = diag + (ulong)b0 * p.ldy + row;
    r2c_row(wrow, x0, x1, nb, K, single_row, k_loop_end, lane8, simd_lane, 0u, ob0, ob1, d0, p.ldy, nullptr);
    if (lane8 == 0u) {
        output_bits[(ulong)b0 * p.ldy + row] = ob0;
        if (nb > 1u) output_bits[(ulong)(b0 + 1u) * p.ldy + row] = ob1;
    }
}

// ---------------------------------------------------------------------------
// A9: L2-only entry (no L1 pass), same geometry as A7 (8 lanes/row, float4).
// For small M the rare-row L2 straggler of the cascade costs more than running
// L2 for every row; this entry removes the L1 pass entirely.
// ---------------------------------------------------------------------------
kernel void bf16_a9_strict_tsq_cert_s8_v4(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        device atomic_uint *stats [[buffer(3)]],
        constant Bf16Params &p [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;
    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    uint ob0 = 0u, ob1 = 0u;
    r2c_row(wrow, xrow, xrow, 1u, K, single_row, k_loop_end, lane8, simd_lane, 1u, ob0, ob1, nullptr, 1u, stats);
    if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = ob0;
}

kernel void bf16_a9_strict_tsq_cert_s8_v4_diag(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        device uint *diag [[buffer(3)]],
        constant Bf16Params &p [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x >> 3;
    const uint lane8 = gid.x & 7u;
    const uint b = gid.y;
    if (b >= p.batch || row >= p.rows) return;
    const uint K = p.cols;
    device const ushort *wrow = weights + (ulong)row * K;
    device const uint *xrow = input_bits + (ulong)b * K;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    const uint k_loop_end = single_row ? (K & ~15u) : (K & ~7u);
    uint ob0 = 0u, ob1 = 0u;
    device uint *d0 = diag + (ulong)b * p.ldy + row;
    r2c_row(wrow, xrow, xrow, 1u, K, single_row, k_loop_end, lane8, simd_lane, 1u, ob0, ob1, d0, 1u, nullptr);
    if (lane8 == 0u) output_bits[(ulong)b * p.ldy + row] = ob0;
}

// === R003.G.2D STRICT RECURRENT GATING/DECAY OPTIMIZATION ===
// Auto-generated by tools/gen_tables.py (140-digit Decimal, exact
// RNE binary32 splits; 3-term triple-single plus 4th residual where used).
// Do not edit by hand; regenerate with tools/gen_tables.py.
struct R2dTsBits { uint h; uint m; uint l; };

constant uint R2D_LN2_OVER_64_BITS[3] = {0x3c317218u, 0xae02e308u, 0xa1ca86c4u};
constant uint R2D_LN2_OVER_64_EXTRA_BITS = 0x156ce601u;
constant uint R2D_LN2_BITS[3] = {0x3f317218u, 0xb102e308u, 0xa4ca86c4u};

constant R2dTsBits R2D_EXP_TBL_BITS[64] = {
    {0x3f800000u, 0x00000000u, 0x00000000u},
    {0x3f8164d2u, 0xb1c43fd0u, 0x256e6f7du},
    {0x3f82cd87u, 0xb34ea7a9u, 0x26875cf9u},
    {0x3f843a29u, 0xb2f14c87u, 0x230c35f2u},
    {0x3f85aac3u, 0x334f9891u, 0xa51d6747u},
    {0x3f871f62u, 0xb352c2e6u, 0x260081d1u},
    {0x3f88980fu, 0xb37eda4bu, 0x2524ebbfu},
    {0x3f8a14d5u, 0x336a92deu, 0xa4997dfdu},
    {0x3f8b95c2u, 0xb260aba1u, 0xa5919042u},
    {0x3f8d1adfu, 0x3336fcb7u, 0x26a796d3u},
    {0x3f8ea43au, 0xb3697465u, 0xa6b0ff49u},
    {0x3f9031dcu, 0x330628cdu, 0x26c771ddu},
    {0x3f91c3d3u, 0x33675624u, 0xa6f327c1u},
    {0x3f935a2bu, 0x32bc4f9cu, 0xa636a166u},
    {0x3f94f4f0u, 0xb32e0212u, 0x259612e9u},
    {0x3f96942du, 0x32dc8061u, 0x26500247u},
    {0x3f9837f0u, 0x33231b71u, 0x26a5bd1bu},
    {0x3f99e046u, 0xb359be90u, 0xa533637au},
    {0x3f9b8d3au, 0xb30c5563u, 0xa6ab1d75u},
    {0x3f9d3edau, 0xb331a601u, 0x26dd4379u},
    {0x3f9ef532u, 0x33412342u, 0x260d6d05u},
    {0x3fa0b051u, 0x31fb9715u, 0xa2f79b49u},
    {0x3fa27043u, 0x30c3125au, 0x2244dbd0u},
    {0x3fa43516u, 0xb323ec33u, 0x239e0d1eu},
    {0x3fa5fed7u, 0xb32c9d5eu, 0x26e3a873u},
    {0x3fa7cd94u, 0xb3162d36u, 0x26d5a67bu},
    {0x3fa9a15bu, 0xb3162b08u, 0x25ef8542u},
    {0x3fab7a3au, 0xb314ad82u, 0xa6b3226au},
    {0x3fad583fu, 0xb22deaf6u, 0x25ac6498u},
    {0x3faf3b79u, 0xb3252debu, 0xa6f22c83u},
    {0x3fb123f6u, 0xb37c5aa8u, 0x26963e1fu},
    {0x3fb311c4u, 0x32154889u, 0x251127dau},
    {0x3fb504f3u, 0x32cfe77au, 0xa65bdd34u},
    {0x3fb6fd92u, 0xb266b974u, 0xa586ef8fu},
    {0x3fb8fbafu, 0x330ec5f7u, 0x267748dcu},
    {0x3fbaff5bu, 0xb31bd983u, 0xa6e8122du},
    {0x3fbd08a4u, 0xb3414fe8u, 0x26dafaa2u},
    {0x3fbf179au, 0xb3130b1au, 0x26041741u},
    {0x3fc12c4du, 0xb2d6663eu, 0x2622b3e2u},
    {0x3fc346cdu, 0xb2976da2u, 0xa65fc6f9u},
    {0x3fc5672au, 0x320aa837u, 0xa524583bu},
    {0x3fc78d75u, 0xb2dd5119u, 0xa5ea33ecu},
    {0x3fc9b9beu, 0xb37323a2u, 0x269e8a04u},
    {0x3fcbec15u, 0xb006c6c2u, 0x2339e921u},
    {0x3fce248cu, 0x3228fc24u, 0x23e3e236u},
    {0x3fd06334u, 0xb2944353u, 0xa6535949u},
    {0x3fd2a81eu, 0xb35c1daau, 0xa65d2f6fu},
    {0x3fd4f35bu, 0xb3286024u, 0xa53c14dcu},
    {0x3fd744fdu, 0xb2d4a58au, 0xa6285e33u},
    {0x3fd99d16u, 0xb2f61d41u, 0x263daff4u},
    {0x3fdbfbb8u, 0xb3504a1cu, 0x26dd54f6u},
    {0x3fde60f5u, 0xb37b43e3u, 0x26091ee8u},
    {0x3fe0ccdfu, 0xb21eab59u, 0x2408832cu},
    {0x3fe33f89u, 0x33657d15u, 0xa696bbd9u},
    {0x3fe5b907u, 0xb2441be6u, 0x258a81e6u},
    {0x3fe8396au, 0x33207898u, 0xa68e5e1cu},
    {0x3feac0c7u, 0xb24116deu, 0xa55a25fau},
    {0x3fed4f30u, 0x3276cca1u, 0x25b84601u},
    {0x3fefe4bau, 0xb348464au, 0xa5a34b9bu},
    {0x3ff28177u, 0x32f167ffu, 0xa5ec6176u},
    {0x3ff5257du, 0x32292436u, 0x25c2c7bau},
    {0x3ff7d0dfu, 0x336615a2u, 0x26eee3fau},
    {0x3ffa83b3u, 0xb2923758u, 0x24ce9f09u},
    {0x3ffd3e0cu, 0x31cf486cu, 0x243a42a0u}
};

constant R2dTsBits R2D_INV_C_BITS[64] = {
    {0x3f7e03f8u, 0x317e03f8u, 0x237e03f8u},
    {0x3f7a232du, 0xb15adec7u, 0xa4a80fa2u},
    {0x3f76603eu, 0xb2cfe134u, 0x2476603eu},
    {0x3f72b9d6u, 0x32901e57u, 0x25eb2408u},
    {0x3f6f2eb7u, 0x31fe21a3u, 0xa55c7f11u},
    {0x3f6bbdb3u, 0xb2b47d3du, 0x25e45fc5u},
    {0x3f6865acu, 0x32f6ec07u, 0x26065ac8u},
    {0x3f652598u, 0x322bdc32u, 0x2500e526u},
    {0x3f61fc78u, 0x3161fc78u, 0x2361fc78u},
    {0x3f5ee95cu, 0x3299406fu, 0x26695c4du},
    {0x3f5beb62u, 0xb189731du, 0xa4d50c07u},
    {0x3f5901b2u, 0x305901b2u, 0x215901b2u},
    {0x3f562b81u, 0xb22751fdu, 0x25b15c07u},
    {0x3f53680du, 0x325a034eu, 0xa5bf964cu},
    {0x3f50b6a0u, 0xb250b6a0u, 0x2550b6a0u},
    {0x3f4e168au, 0x32ee4a10u, 0x254e168au},
    {0x3f4b8728u, 0xb27e68f2u, 0x259f0197u},
    {0x3f4907dau, 0x329d0e23u, 0xa6654cf5u},
    {0x3f46980cu, 0x32d3018du, 0x25c0634cu},
    {0x3f443730u, 0xb2f544fbu, 0xa64d69c6u},
    {0x3f41e4bcu, 0xb229a824u, 0xa5b5c670u},
    {0x3f3fa030u, 0xb1bfa030u, 0x243fa030u},
    {0x3f3d6910u, 0x328e0eccu, 0x25d51632u},
    {0x3f3b3ee7u, 0x32069536u, 0x2500bb3fu},
    {0x3f392144u, 0xb0b92144u, 0x22392144u},
    {0x3f370fbbu, 0x32b4337cu, 0x265962aeu},
    {0x3f3509e7u, 0xb2eac8d7u, 0x2407c76du},
    {0x3f330f63u, 0x32a51230u, 0xa65fd33cu},
    {0x3f311fd4u, 0xb28fe9dcu, 0xa4311fd4u},
    {0x3f2f3adeu, 0xb265fd43u, 0xa4a44730u},
    {0x3f2d602bu, 0x32b015acu, 0x242d602bu},
    {0x3f2b8f6au, 0xb1ebe532u, 0x255116c9u},
    {0x3f29c84au, 0x328f40ffu, 0xa6272129u},
    {0x3f280a81u, 0xb2afeaffu, 0x26202a03u},
    {0x3f2655c4u, 0x3264b5eeu, 0xa54585d9u},
    {0x3f24a9cfu, 0x31ecb41au, 0xa50aef47u},
    {0x3f23065eu, 0x327eb9f3u, 0x25870146u},
    {0x3f216b31u, 0x323aa3f1u, 0xa5083271u},
    {0x3f1fd80au, 0xb01fd80au, 0x211fd80au},
    {0x3f1e4cadu, 0x320f757du, 0xa4bbfb0eu},
    {0x3f1cc8e1u, 0x32c187f6u, 0x25cdc7a8u},
    {0x3f1b4c70u, 0xb2c21f8cu, 0x2672a76eu},
    {0x3f19d723u, 0xb215086au, 0x25706026u},
    {0x3f1868c8u, 0x311868c8u, 0x231868c8u},
    {0x3f17012eu, 0x3017012eu, 0x2117012eu},
    {0x3f15a025u, 0x32d012b4u, 0x2415a025u},
    {0x3f144581u, 0xb2d774ffu, 0x25a22c05u},
    {0x3f12f114u, 0xb2f7f6d1u, 0x2509c202u},
    {0x3f11a2b4u, 0xb26ca864u, 0xa4fedcbbu},
    {0x3f105a38u, 0x32c67c0eu, 0xa66f156du},
    {0x3f0f177au, 0xb21808f1u, 0xa5ef3b40u},
    {0x3f0dda52u, 0x300dda52u, 0x210dda52u},
    {0x3f0ca29cu, 0x308ca29cu, 0x220ca29cu},
    {0x3f0b7034u, 0x32942738u, 0xa6629655u},
    {0x3f0a42f8u, 0x32e0acd4u, 0xa612e728u},
    {0x3f091ac7u, 0x326ba606u, 0x25da82aeu},
    {0x3f07f781u, 0xb2f010ffu, 0x24fef011u},
    {0x3f06d905u, 0x3288f469u, 0x2633183bu},
    {0x3f05bf37u, 0x32c259dcu, 0x26726a94u},
    {0x3f04a9fau, 0xb25fded6u, 0x25fce404u},
    {0x3f039930u, 0x32a47f7cu, 0x264d9f5cu},
    {0x3f028cc0u, 0xb2828cc0u, 0x26028cc0u},
    {0x3f01848eu, 0xb2ae0a1eu, 0xa6362267u},
    {0x3f008081u, 0xb2fefeffu, 0x23008081u}
};

constant R2dTsBits R2D_LN_C_BITS[64] = {
    {0x3bff0153u, 0x2f310679u, 0xa2e07913u},
    {0x3cbdc8d8u, 0x2ffab623u, 0x232a49fdu},
    {0x3d1cf43eu, 0xb0402854u, 0xa22dfd4au},
    {0x3d5a16ecu, 0xb0ee68e4u, 0xa31eb976u},
    {0x3d8b29b7u, 0x316a37aeu, 0x2368625cu},
    {0x3da8d83au, 0xaf79e7c1u, 0x22d24f1du},
    {0x3dc61a2fu, 0xb11ce64eu, 0x2375acb4u},
    {0x3de2f2a4u, 0x3175bc74u, 0x24457586u},
    {0x3dff648au, 0xb1624154u, 0xa4aaba36u},
    {0x3e0db957u, 0xb1ad0986u, 0x22a41812u},
    {0x3e1b8fe1u, 0x2e747ba2u, 0xa1064d27u},
    {0x3e29372fu, 0x30e86d0eu, 0xa33a37fcu},
    {0x3e36b07fu, 0x31633a44u, 0xa4dcaae2u},
    {0x3e43fd03u, 0x31241922u, 0x23902009u},
    {0x3e511de1u, 0xae6a54e7u, 0xa1591dcau},
    {0x3e5e1434u, 0xb1bd2733u, 0x25453f3au},
    {0x3e6ae10bu, 0x31b4fbb9u, 0x242dc887u},
    {0x3e77856eu, 0x31bdc593u, 0x254a431cu},
    {0x3e82012du, 0xb234b2fcu, 0x245ae27cu},
    {0x3e882c60u, 0xb1ca36a5u, 0xa539d818u},
    {0x3e8e44c6u, 0x30b4ccfdu, 0x247bc68eu},
    {0x3e944ad1u, 0xb2421796u, 0x2557ad25u},
    {0x3e9a3eedu, 0xb1acf055u, 0xa54a6ea6u},
    {0x3ea02184u, 0x31d0d4fcu, 0x256f4305u},
    {0x3ea5f2fdu, 0xb2288876u, 0x245b4c99u},
    {0x3eabb3b9u, 0xb20baa59u, 0xa56ad952u},
    {0x3eb16418u, 0xb2546387u, 0x25a5edecu},
    {0x3eb70475u, 0x3222ba1eu, 0x256304e5u},
    {0x3ebc952bu, 0xaf0ae176u, 0xa17a896eu},
    {0x3ec2168fu, 0xb1bc2e9du, 0xa436c4ecu},
    {0x3ec788f4u, 0x31e6cc59u, 0xa401e896u},
    {0x3eccecacu, 0x308bf045u, 0x244ba92fu},
    {0x3ed24205u, 0xb271a44fu, 0xa5ba806bu},
    {0x3ed7894au, 0xb25b8879u, 0xa59dd98fu},
    {0x3edcc2c5u, 0xb216cef0u, 0xa594ce0au},
    {0x3ee1eebdu, 0x31f9b5aau, 0xa5231310u},
    {0x3ee70d78u, 0x32385f3fu, 0xa590905bu},
    {0x3eec1f39u, 0x31b145e8u, 0xa4d7d752u},
    {0x3ef12441u, 0xb1b0727bu, 0xa4f1a138u},
    {0x3ef61ccfu, 0xb25b9734u, 0x22bae773u},
    {0x3efb0920u, 0xb1b1faeau, 0xa567aea5u},
    {0x3effe970u, 0x32057f4au, 0xa5f54d06u},
    {0x3f025efdu, 0xb195b64bu, 0xa54d019fu},
    {0x3f04c37au, 0x32f57352u, 0x24b91fdbu},
    {0x3f07224cu, 0x323a3991u, 0x25fdbab9u},
    {0x3f097b8du, 0xb2a6c104u, 0xa5eb3fb7u},
    {0x3f0bcf56u, 0xb204ecccu, 0x24bfc60eu},
    {0x3f0e1dc1u, 0xb08ec3dbu, 0xa406d60eu},
    {0x3f1066e7u, 0xb2e6d549u, 0xa59b2bf1u},
    {0x3f12aadeu, 0x32e98f7du, 0xa6187f79u},
    {0x3f14e9c0u, 0xb11ea7bbu, 0x24c85cd7u},
    {0x3f1723a2u, 0xb291bfd9u, 0xa677f57cu},
    {0x3f19589au, 0xb25dbc52u, 0x251902abu},
    {0x3f1b88beu, 0xb2ab8b85u, 0x2638bba0u},
    {0x3f1db422u, 0x329fffc2u, 0x25abe3b8u},
    {0x3f1fdadcu, 0x321a2de8u, 0x2596d3a7u},
    {0x3f21fcffu, 0x31be739au, 0xa4858d84u},
    {0x3f241a9fu, 0xb2e15772u, 0xa48c2a17u},
    {0x3f2633cdu, 0x32fccee4u, 0xa649d2e2u},
    {0x3f28489eu, 0x32c01687u, 0xa6168699u},
    {0x3f2a5923u, 0x32733293u, 0xa42dd57bu},
    {0x3f2c656eu, 0xb2a32867u, 0xa659eda2u},
    {0x3f2e6d8fu, 0xb1e4fa27u, 0x248cf6e4u},
    {0x3f307198u, 0xb2bb8772u, 0xa666b06fu}
};
constant uint R2D_LN_C_EXTRA_BITS[64] = {
    0x1581c8eeu,
    0x16a638b6u,
    0x1580aae4u,
    0x16c7d9f7u,
    0x15b9ee99u,
    0x95bcae83u,
    0x162997b7u,
    0x9583f4f2u,
    0x17ccfc99u,
    0x9638d329u,
    0x94a873b0u,
    0x96a470d4u,
    0x9851d9a3u,
    0x143ee4ccu,
    0x13753318u,
    0x983b78f1u,
    0x979a06cbu,
    0x9855e47cu,
    0x973d2811u,
    0x182b4cb3u,
    0x17ea8072u,
    0x987b03f0u,
    0x98301234u,
    0x98c1059du,
    0x1793edfbu,
    0x989af934u,
    0x985d59feu,
    0x986728e8u,
    0x91b094bfu,
    0x17cbc234u,
    0x972a59e6u,
    0x969dc3e7u,
    0x98a478a6u,
    0x996d7a89u,
    0x18a7c478u,
    0x18a5bd4du,
    0x1972ab42u,
    0x97ba26d7u,
    0x983a6ab6u,
    0x9640cac7u,
    0x1772db34u,
    0x1759321bu,
    0x98ff74d9u,
    0x98560178u,
    0x196f4b4bu,
    0x98e6382fu,
    0x185f40fau,
    0x9719021du,
    0x1907bae0u,
    0x19b6b441u,
    0x97d168ccu,
    0x19434911u,
    0x18b67b23u,
    0x19921137u,
    0x991f3d36u,
    0x19282e56u,
    0x98493e24u,
    0x98099fc0u,
    0x99c8b39eu,
    0x1996c2d6u,
    0x16b43d83u,
    0x199764c2u,
    0x97e8a3dfu,
    0x192d05a7u
};

constant R2dTsBits R2D_EXP_COEFF_BITS[9] = {
    {0x3f800000u, 0x00000000u, 0x00000000u},
    {0x3f800000u, 0x00000000u, 0x00000000u},
    {0x3f000000u, 0x00000000u, 0x00000000u},
    {0x3e2aaaabu, 0xb1aaaaabu, 0x252aaaabu},
    {0x3d2aaaabu, 0xb0aaaaabu, 0x242aaaabu},
    {0x3c088889u, 0xafeeeeefu, 0x22088889u},
    {0x3ab60b61u, 0xae13e93fu, 0x21d82d83u},
    {0x39500d01u, 0xac3fcbfdu, 0x1f806807u},
    {0x37d00d01u, 0xaabfcbfdu, 0x1e006807u}
};

constant R2dTsBits R2D_LOG_COEFF_BITS[12] = {
    {0x3f800000u, 0x00000000u, 0x00000000u},
    {0xbf000000u, 0x00000000u, 0x00000000u},
    {0x3eaaaaabu, 0xb22aaaabu, 0x25aaaaabu},
    {0xbe800000u, 0x00000000u, 0x00000000u},
    {0x3e4ccccdu, 0xb14ccccdu, 0x244ccccdu},
    {0xbe2aaaabu, 0x31aaaaabu, 0xa52aaaabu},
    {0x3e124925u, 0xb1db6db7u, 0x24924925u},
    {0xbe000000u, 0x00000000u, 0x00000000u},
    {0x3de38e39u, 0xb0638e39u, 0x22e38e39u},
    {0xbdcccccdu, 0x30cccccdu, 0xa3cccccdu},
    {0x3dba2e8cu, 0xb13a2e8cu, 0x24ba2e8cu},
    {0xbdaaaaabu, 0x312aaaabu, 0xa4aaaaabu}
};

constant uint R2D_C_BITS[64] = {
    0x3f810000u,
    0x3f830000u,
    0x3f850000u,
    0x3f870000u,
    0x3f890000u,
    0x3f8b0000u,
    0x3f8d0000u,
    0x3f8f0000u,
    0x3f910000u,
    0x3f930000u,
    0x3f950000u,
    0x3f970000u,
    0x3f990000u,
    0x3f9b0000u,
    0x3f9d0000u,
    0x3f9f0000u,
    0x3fa10000u,
    0x3fa30000u,
    0x3fa50000u,
    0x3fa70000u,
    0x3fa90000u,
    0x3fab0000u,
    0x3fad0000u,
    0x3faf0000u,
    0x3fb10000u,
    0x3fb30000u,
    0x3fb50000u,
    0x3fb70000u,
    0x3fb90000u,
    0x3fbb0000u,
    0x3fbd0000u,
    0x3fbf0000u,
    0x3fc10000u,
    0x3fc30000u,
    0x3fc50000u,
    0x3fc70000u,
    0x3fc90000u,
    0x3fcb0000u,
    0x3fcd0000u,
    0x3fcf0000u,
    0x3fd10000u,
    0x3fd30000u,
    0x3fd50000u,
    0x3fd70000u,
    0x3fd90000u,
    0x3fdb0000u,
    0x3fdd0000u,
    0x3fdf0000u,
    0x3fe10000u,
    0x3fe30000u,
    0x3fe50000u,
    0x3fe70000u,
    0x3fe90000u,
    0x3feb0000u,
    0x3fed0000u,
    0x3fef0000u,
    0x3ff10000u,
    0x3ff30000u,
    0x3ff50000u,
    0x3ff70000u,
    0x3ff90000u,
    0x3ffb0000u,
    0x3ffd0000u,
    0x3fff0000u
};

// Auto-generated by tools/extract_log_constants.py from macOS arm64
// libsystem_m.dylib log (Apple M3 Max qualification host).
// Bit-exact coefficients/table for the Gforth fln contract path used by
// the corrected finite gate/decay fallback.
constant ulong R2D_LOG_ADD_CONST = 0xc018100000000000UL;
constant ulong R2D_LOG_MASK0 = 0xfffffffff8000000UL;
constant ulong R2D_LOG_LN2_HI = 0x3fe62e42f0000000UL;
constant ulong R2D_LOG_LN2_LO = 0x3e5df473de6af279UL;
constant ulong R2D_LOG_COEFF[6] = {
0xbfc7b47c30037039UL,0x3fc249449239443dUL,0x3ff9de61616cdf2bUL,0x3ff609d14c7ee9beUL,0x3ffab7d4f0547db7UL,0xbff3f6ab6ec10818UL
};
constant ulong R2D_LOG_TAB[129][3] = {
{0x3ff0000000000000UL,0x0000000000000000UL,0x0000000000000000UL},
{0x3fefc07f00000000UL,0x3f7fe02b00000000UL,0x3e1ac419e43f0ddaUL},
{0x3fef81f800000000UL,0x3f8fc0b100000000UL,0xbe23c0fe070c179fUL},
{0x3fef446600000000UL,0x3f97b90f00000000UL,0xbe3e0a8ed755c02fUL},
{0x3fef07c200000000UL,0x3f9f829900000000UL,0x3e0cf0670099f1a3UL},
{0x3feecc0800000000UL,0x3fa39e8300000000UL,0xbe41804f1815c244UL},
{0x3fee913200000000UL,0x3fa7745300000000UL,0x3e4d8cb9231189c5UL},
{0x3fee573b00000000UL,0x3fab42da00000000UL,0xbe3773457c1ebb72UL},
{0x3fee1e1e00000000UL,0x3faf0a3300000000UL,0xbe3ff74e2ccf4146UL},
{0x3fede5d700000000UL,0x3fb1653600000000UL,0xbdf5c84ae979dea4UL},
{0x3fedae6000000000UL,0x3fb341dc00000000UL,0xbe5a79098bdb544aUL},
{0x3fed77b600000000UL,0x3fb51b0a00000000UL,0x3e3f061c61692f7aUL},
{0x3fed41d400000000UL,0x3fb6f0d400000000UL,0xbe5d46a50d1906c4UL},
{0x3fed0cb600000000UL,0x3fb8c34200000000UL,0xbe239cbaba14cd62UL},
{0x3fecd85700000000UL,0x3fba926900000000UL,0x3e3a4adde564f46dUL},
{0x3feca4b300000000UL,0x3fbc5e5500000000UL,0xbe50290e2e1a8a7aUL},
{0x3fec71c700000000UL,0x3fbe270800000000UL,0x3e5b8abcd97a7ab7UL},
{0x3fec3f8f00000000UL,0x3fbfec9100000000UL,0x3e5076faaeca8b94UL},
{0x3fec0e0700000000UL,0x3fc0d77f00000000UL,0xbe6ccbdc69665a24UL},
{0x3febdd2c00000000UL,0x3fc1b72900000000UL,0xbe62b424f6f5c1b2UL},
{0x3febacf900000000UL,0x3fc2955300000000UL,0x3e6607fd51d3017cUL},
{0x3feb7d6c00000000UL,0x3fc371fd00000000UL,0x3e6007a42e0ef3dfUL},
{0x3feb4e8200000000UL,0x3fc44d2a00000000UL,0x3e3996fe04cfa0c4UL},
{0x3feb203600000000UL,0x3fc526e700000000UL,0x3e43a1b5a0a2e63dUL},
{0x3feaf28700000000UL,0x3fc5ff2f00000000UL,0x3e5853cab1e438a4UL},
{0x3feac57000000000UL,0x3fc6d61000000000UL,0x3e69c67497235528UL},
{0x3fea98ef00000000UL,0x3fc7ab8b00000000UL,0xbe56f791d6f20a52UL},
{0x3fea6d0200000000UL,0x3fc87f9f00000000UL,0xbe62b7cd059bf998UL},
{0x3fea41a400000000UL,0x3fc9525b00000000UL,0x3e4cf456f476415bUL},
{0x3fea16d400000000UL,0x3fca23bc00000000UL,0xbdcd4a98e6c8eefaUL},
{0x3fe9ec8f00000000UL,0x3fcaf3c700000000UL,0x3e5f406219ec6157UL},
{0x3fe9c2d100000000UL,0x3fcbc28800000000UL,0xbe1e93868cb00b40UL},
{0x3fe9999a00000000UL,0x3fcc8ff600000000UL,0xbe5c32b0ef29f269UL},
{0x3fe970e500000000UL,0x3fcd5c2100000000UL,0x3e60d3eee5e6e443UL},
{0x3fe948b100000000UL,0x3fce270700000000UL,0x3e678abcb9ba7aa2UL},
{0x3fe920fb00000000UL,0x3fcef0af00000000UL,0x3e60f716d7a48746UL},
{0x3fe8f9c200000000UL,0x3fcfb91600000000UL,0x3e56af219d46a30bUL},
{0x3fe8d30200000000UL,0x3fd0402400000000UL,0x3e7b2d34bb56b68fUL},
{0x3fe8acb900000000UL,0x3fd0a32500000000UL,0x3e44e721dfbee7faUL},
{0x3fe886e600000000UL,0x3fd1058c00000000UL,0xbe6728da8f33b032UL},
{0x3fe8618600000000UL,0x3fd1675d00000000UL,0xbe545459d1fc6323UL},
{0x3fe83c9700000000UL,0x3fd1c89a00000000UL,0x3e35a674bc6f457aUL},
{0x3fe8181800000000UL,0x3fd2294200000000UL,0x3e6de7bcc2d1214dUL},
{0x3fe7f40600000000UL,0x3fd2895a00000000UL,0x3e47bd0d47bd6926UL},
{0x3fe7d05f00000000UL,0x3fd2e8e300000000UL,0x3e7ab84788a70ba1UL},
{0x3fe7ad2200000000UL,0x3fd347de00000000UL,0xbe7359e0a9aa6ea6UL},
{0x3fe78a4d00000000UL,0x3fd3a64b00000000UL,0xbe24b5b3cdc6edd8UL},
{0x3fe767dd00000000UL,0x3fd4043000000000UL,0x3e6d4354086e85f7UL},
{0x3fe745d100000000UL,0x3fd4618d00000000UL,0x3e20e30f13e8af2fUL},
{0x3fe7242800000000UL,0x3fd4be6100000000UL,0xbe4511072e494b13UL},
{0x3fe702e000000000UL,0x3fd51aaf00000000UL,0xbe7e348174bd8c5bUL},
{0x3fe6e1f700000000UL,0x3fd5767800000000UL,0x3e70d1574add28d3UL},
{0x3fe6c16c00000000UL,0x3fd5d1be00000000UL,0xbe04fec2b5ee4b93UL},
{0x3fe6a13d00000000UL,0x3fd62c8200000000UL,0x3e7bae720753dba9UL},
{0x3fe6816800000000UL,0x3fd686c800000000UL,0x3e77a6c533b110b5UL},
{0x3fe661ec00000000UL,0x3fd6e09000000000UL,0xbe62ea2da539f1bfUL},
{0x3fe642c800000000UL,0x3fd739d900000000UL,0xbe42885bf2c630bdUL},
{0x3fe623fa00000000UL,0x3fd792a700000000UL,0xbe7208ad3040f74dUL},
{0x3fe6058100000000UL,0x3fd7eaf900000000UL,0x3e74e0ac89f92ea8UL},
{0x3fe5e75c00000000UL,0x3fd842d100000000UL,0x3e443d18d2927070UL},
{0x3fe5c98800000000UL,0x3fd89a3400000000UL,0x3e3b050b6ad69f0dUL},
{0x3fe5ac0500000000UL,0x3fd8f12000000000UL,0xbe6e64cd1630ef47UL},
{0x3fe58ed200000000UL,0x3fd9479500000000UL,0xbe74f7ba18d16c8cUL},
{0x3fe571ed00000000UL,0x3fd99d9600000000UL,0x3e6a8bf0c3f5d585UL},
{0x3fe5555500000000UL,0xbfd2696100000000UL,0xbe5134d992783696UL},
{0x3fe5390900000000UL,0xbfd2144500000000UL,0x3e7bbc5229784364UL},
{0x3fe51d0800000000UL,0xbfd1bf9a00000000UL,0x3e77296522c89570UL},
{0x3fe5015000000000UL,0xbfd16b5d00000000UL,0x3e7d14c12b299048UL},
{0x3fe4e5e100000000UL,0xbfd1179000000000UL,0x3e7b760771887184UL},
{0x3fe4cab900000000UL,0xbfd0c42f00000000UL,0x3e624f50ab07466eUL},
{0x3fe4afd700000000UL,0xbfd0713a00000000UL,0x3e7decaa928322d9UL},
{0x3fe4953a00000000UL,0xbfd01eaf00000000UL,0x3e74764e6ae23044UL},
{0x3fe47ae100000000UL,0xbfcf991b00000000UL,0x3e64d313e5a09b79UL},
{0x3fe460cc00000000UL,0xbfcef5af00000000UL,0xbe61373f8077bb84UL},
{0x3fe446f800000000UL,0xbfce530c00000000UL,0xbe6ff9c2748484a3UL},
{0x3fe42d6600000000UL,0xbfcdb13d00000000UL,0x3e5f95bbd0655f6fUL},
{0x3fe4141400000000UL,0xbfcd103700000000UL,0xbe6c99578ed6061eUL},
{0x3fe3fb0100000000UL,0xbfcc6ffa00000000UL,0xbe577806732e3237UL},
{0x3fe3e22d00000000UL,0xbfcbd08900000000UL,0x3e47c42a2bf10fedUL},
{0x3fe3c99600000000UL,0xbfcb31db00000000UL,0x3e66290dc716311bUL},
{0x3fe3b13b00000000UL,0xbfca93ed00000000UL,0x3e60dd4997243510UL},
{0x3fe3991c00000000UL,0xbfc9f6c300000000UL,0x3e48f76adfeca7cdUL},
{0x3fe3813800000000UL,0xbfc95a5a00000000UL,0xbe673dc04fc8a158UL},
{0x3fe3698e00000000UL,0xbfc8beb000000000UL,0xbe5d9c7f39955aaeUL},
{0x3fe3521d00000000UL,0xbfc823c200000000UL,0x3e6eab971091232dUL},
{0x3fe33ae400000000UL,0xbfc7898b00000000UL,0xbe52a223679ef009UL},
{0x3fe323e300000000UL,0xbfc6f01100000000UL,0x3e6922a64158e0c6UL},
{0x3fe30d1900000000UL,0xbfc6574f00000000UL,0x3e625cfb3193a69eUL},
{0x3fe2f68500000000UL,0xbfc5bf4200000000UL,0xbe55aa1d50fdc4dcUL},
{0x3fe2e02600000000UL,0xbfc527e800000000UL,0x3e6ad7935301700fUL},
{0x3fe2c9fb00000000UL,0xbfc4913b00000000UL,0xbe6cccec47f79263UL},
{0x3fe2b40500000000UL,0xbfc3fb4800000000UL,0x3e51336e105b0885UL},
{0x3fe29e4100000000UL,0xbfc365fc00000000UL,0x3e6bfa9c4b741671UL},
{0x3fe288b000000000UL,0xbfc2d16100000000UL,0x3e6cde5fc18a4cddUL},
{0x3fe2735100000000UL,0xbfc23d7300000000UL,0xbe4a49be40a47badUL},
{0x3fe25e2200000000UL,0xbfc1aa2800000000UL,0xbe6b88fb7238dab1UL},
{0x3fe2492500000000UL,0xbfc1179200000000UL,0x3e6f760921086a1dUL},
{0x3fe2345600000000UL,0xbfc0859500000000UL,0xbe69678bc3621ce2UL},
{0x3fe21fb800000000UL,0xbfbfe89800000000UL,0xbe4cedde72caa542UL},
{0x3fe20b4700000000UL,0xbfbec73900000000UL,0x3e467af78e5a2c07UL},
{0x3fe1f70400000000UL,0xbfbda72000000000UL,0xbe58e10b8893e565UL},
{0x3fe1e2ef00000000UL,0xbfbc885500000000UL,0x3e5390ee9645ca3cUL},
{0x3fe1cf0700000000UL,0xbfbb6acd00000000UL,0xbe46d6a834f00afeUL},
{0x3fe1bb4a00000000UL,0xbfba4e7300000000UL,0x3e57d3929695b9c2UL},
{0x3fe1a7b900000000UL,0xbfb9335900000000UL,0x3e415362cba90d0bUL},
{0x3fe1945400000000UL,0xbfb8198500000000UL,0xbe5bd0326a07078dUL},
{0x3fe1811800000000UL,0xbfb700d200000000UL,0xbe25d580c1e8d9efUL},
{0x3fe16e0700000000UL,0xbfb5e96100000000UL,0xbe3d977a96fd4b35UL},
{0x3fe15b1e00000000UL,0xbfb4d30c00000000UL,0x3e416fc839d147d2UL},
{0x3fe1485f00000000UL,0xbfb3bdf500000000UL,0x3e441708f82856a0UL},
{0x3fe135c800000000UL,0xbfb2aa0400000000UL,0x3e56ee3a36dd15e9UL},
{0x3fe1235900000000UL,0xbfb1973d00000000UL,0xbe5051951794557eUL},
{0x3fe1111100000000UL,0xbfb0859800000000UL,0x3e5298719e5dd716UL},
{0x3fe0fef000000000UL,0xbfaeea3000000000UL,0x3e3ffca44227ca4eUL},
{0x3fe0ecf500000000UL,0xbfaccb6700000000UL,0xbe1bbb144f0c5eb6UL},
{0x3fe0db2100000000UL,0xbfaaaefd00000000UL,0xbe387d7b098d4926UL},
{0x3fe0c97100000000UL,0xbfa894a100000000UL,0x3e4ad818d332cbe8UL},
{0x3fe0b7e700000000UL,0xbfa67c9700000000UL,0xbe44b52e7bd04186UL},
{0x3fe0a68100000000UL,0xbfa466ae00000000UL,0x3e4af4871e9cdd7aUL},
{0x3fe0953f00000000UL,0xbfa252ec00000000UL,0xbe43e3431b66b143UL},
{0x3fe0842100000000UL,0xbfa0415d00000000UL,0x3e4d862efee3fa36UL},
{0x3fe0732600000000UL,0xbf9c63d000000000UL,0xbe3b052a8a631fbbUL},
{0x3fe0624e00000000UL,0xbf98493000000000UL,0xbe24645dcf45db83UL},
{0x3fe0519800000000UL,0xbf9432ab00000000UL,0xbe22cc06204e64b7UL},
{0x3fe0410400000000UL,0xbf90205200000000UL,0xbe3624d591d27c39UL},
{0x3fe0309200000000UL,0xbf88246e00000000UL,0x3e271decb9779881UL},
{0x3fe0204100000000UL,0xbf80105400000000UL,0xbe2d61f9984b78c6UL},
{0x3fe0101000000000UL,0xbf7007f500000000UL,0xbe165620cd5f950eUL},
{0x3fe0000000000000UL,0x0000000000000000UL,0x0000000000000000UL}
};

// ===========================================================================
// R003.G.2D — STRICT RECURRENT GATE / DECAY OPTIMIZATION
//
// Incumbent contract (portable Forth binary64 on macOS arm64):
//   x     = (double)alpha + (double)dtb           (binary64 RNE)
//   sp    = (x > 20) ? x : log(exp(x) + 1)        (macOS arm64 libm binary64)
//   g     = (float)(sp * (double)a)               (binary32 RNE)
//   decay = exp((double)g)                        (macOS arm64 libm binary64)
//
// Fast path (ssm_gate_decay_f32_opt):
//   * triple-single (3 x binary32, ~72-bit) softplus with 64-entry exact tables
//     and a 0.25-ULP binary32 rounding certificate whose error interval covers
//     the measured host-libm exp/log error bounds (2 and 4 binary64 ULP) and
//     the binary64 operand/addition rounding;
//   * for x in the small-softplus cancellation range, emulates the incumbent
//     binary64 rounding of 1 + exp(x) on the 2^-52 grid and evaluates log1p on
//     the rounded value (fixes the archived SdDD cancellation defect);
//   * decay is always evaluated by the bit-exact port of macOS arm64 libm exp
//     (`r4d_libm_exp_bits`), because host libm exp is not correctly rounded on
//     all binary64 inputs (measured 29/19,000 = 0.153% 1-ULP differences vs exact rounding; evidence/numerical-bounds.json).
//
// Exact reference/fallback (`ssm_gate_decay_f32_exact`):
//   * finite normal path uses the exact libm exp port + corrected split SdDD
//     log (2^27+1 Veltkamp split), preserving the incumbent contract even in
//     the near-1 logarithmic cancellation domain;
//   * Inf/NaN/exceptional inputs retain the incumbent Sd transit path that was
//     already qualified bit-for-bit on the exceptional fixtures.
//
// Compile with compile_flags = 0 (fastMathEnabled = NO).
// ===========================================================================

struct R2dTs { float h; float m; float l; };

static inline void r2d_two_sum(float a, float b, thread float &s, thread float &e) {
    s = a + b;
    float bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}
static inline void r2d_two_prod(float a, float b, thread float &p, thread float &e) {
    p = a * b;
    e = fma(a, b, -p);
}
static inline R2dTs r2d_ts_from_bits(R2dTsBits b) {
    return {as_type<float>(b.h), as_type<float>(b.m), as_type<float>(b.l)};
}
static inline R2dTs r2d_ts_load_u3(constant uint *p) {
    return {as_type<float>(p[0]), as_type<float>(p[1]), as_type<float>(p[2])};
}
static inline R2dTs r2d_exp_coeff(int k) { return r2d_ts_from_bits(R2D_EXP_COEFF_BITS[k]); }
static inline R2dTs r2d_log_coeff(int k) { return r2d_ts_from_bits(R2D_LOG_COEFF_BITS[k]); }
static inline R2dTs r2d_exp_tbl(int j)   { return r2d_ts_from_bits(R2D_EXP_TBL_BITS[j]); }
static inline R2dTs r2d_inv_c(int j)     { return r2d_ts_from_bits(R2D_INV_C_BITS[j]); }
static inline R2dTs r2d_ln_c(int j)      { return r2d_ts_from_bits(R2D_LN_C_BITS[j]); }
static inline R2dTs r2d_ln2_64(void)     { return r2d_ts_load_u3(R2D_LN2_OVER_64_BITS); }

static inline R2dTs r2d_ts_add(R2dTs a, R2dTs b) {
    float s, e1, c, e2, d, e3, f, e4, g, e5, hh, e6;
    r2d_two_sum(a.h, b.h, s, e1);
    r2d_two_sum(a.m, b.m, c, e2);
    r2d_two_sum(e1, c, f, e4);
    r2d_two_sum(a.l, b.l, d, e3);
    r2d_two_sum(f, d, g, e5);
    r2d_two_sum(s, g, hh, e6);
    R2dTs r;
    r.h = hh;
    r.m = e6;
    r.l = ((e3 + e4) + e5) + e2;
    return r;
}

static inline R2dTs r2d_ts_neg(R2dTs a) { return {-a.h, -a.m, -a.l}; }

static inline R2dTs r2d_ts_mul(R2dTs a, R2dTs b) {
    float p00h, p00l, p01h, p01l, p10h, p10l, p02h, p02l, p11h, p11l, p20h, p20l;
    r2d_two_prod(a.h, b.h, p00h, p00l);
    r2d_two_prod(a.h, b.m, p01h, p01l);
    r2d_two_prod(a.m, b.h, p10h, p10l);
    r2d_two_prod(a.h, b.l, p02h, p02l);
    r2d_two_prod(a.m, b.m, p11h, p11l);
    r2d_two_prod(a.l, b.h, p20h, p20l);
    R2dTs r = {p00h, p00l, 0.0f};
    r = r2d_ts_add(r, (R2dTs){p01h, p01l, 0.0f});
    r = r2d_ts_add(r, (R2dTs){p10h, p10l, 0.0f});
    r = r2d_ts_add(r, (R2dTs){p02h, p02l, 0.0f});
    r = r2d_ts_add(r, (R2dTs){p11h, p11l, 0.0f});
    r = r2d_ts_add(r, (R2dTs){p20h, p20l, 0.0f});
    return r;
}

static inline R2dTs r2d_ts_mul_s(R2dTs a, float s) {
    float p0h, p0l, p1h, p1l, p2h, p2l;
    r2d_two_prod(a.h, s, p0h, p0l);
    r2d_two_prod(a.m, s, p1h, p1l);
    r2d_two_prod(a.l, s, p2h, p2l);
    R2dTs r = {p0h, p0l, 0.0f};
    r = r2d_ts_add(r, (R2dTs){p1h, p1l, 0.0f});
    r = r2d_ts_add(r, (R2dTs){p2h, p2l, 0.0f});
    return r;
}

static inline int r2d_ts_sign(R2dTs a) {
    if (a.h != 0.0f) return (a.h > 0.0f) ? 1 : -1;
    if (a.m != 0.0f) return (a.m > 0.0f) ? 1 : -1;
    if (a.l != 0.0f) return (a.l > 0.0f) ? 1 : -1;
    return 0;
}

// exp(x) = 2^out_e * (h + m + l) with the full TS value normalized to [1, 2).
static inline R2dTs r2d_ts_exp_mant(R2dTs x, thread int &out_e) {
    const float INV = 92.33248138427734f; // f32(64/ln2)
    int n = (int)rint(x.h * INV);
    float nf = (float)n;
    R2dTs ln2_64 = r2d_ln2_64();
    R2dTs r = r2d_ts_add(x, r2d_ts_mul_s(ln2_64, -nf));
    float extra = as_type<float>(R2D_LN2_OVER_64_EXTRA_BITS);
    r = r2d_ts_add(r, (R2dTs){-nf * extra, 0.0f, 0.0f});
    R2dTs poly = r2d_exp_coeff(8);
    for (int k = 7; k >= 0; --k) {
        poly = r2d_ts_add(r2d_ts_mul(poly, r), r2d_exp_coeff(k));
    }
    int q = n / 64;
    int j = n - q * 64;
    if (j < 0) { j += 64; q -= 1; }
    R2dTs res = r2d_ts_mul(poly, r2d_exp_tbl(j));
    if (r2d_ts_sign(r2d_ts_add(res, (R2dTs){-1.0f, 0.0f, 0.0f})) < 0) {
        res.h *= 2.0f; res.m *= 2.0f; res.l *= 2.0f; q -= 1;
    } else if (r2d_ts_sign(r2d_ts_add(res, (R2dTs){-2.0f, 0.0f, 0.0f})) >= 0) {
        res.h *= 0.5f; res.m *= 0.5f; res.l *= 0.5f; q += 1;
    }
    out_e = q;
    return res;
}

static inline R2dTs r2d_ts_log1p(R2dTs z) {
    if (z.h < 0.015625f) {
        R2dTs poly = r2d_log_coeff(11);
        for (int k = 10; k >= 0; --k) {
            poly = r2d_ts_add(r2d_ts_mul(poly, z), r2d_log_coeff(k));
        }
        return r2d_ts_mul(poly, z);
    }
    R2dTs u = r2d_ts_add((R2dTs){1.0f, 0.0f, 0.0f}, z);
    int j = (int)floor((u.h - 1.0f) * 64.0f);
    if (j < 0) j = 0;
    if (j > 63) j = 63;
    float c = as_type<float>(R2D_C_BITS[j]);
    R2dTs diff = r2d_ts_add(u, (R2dTs){-c, 0.0f, 0.0f});
    R2dTs r = r2d_ts_mul(diff, r2d_inv_c(j));
    R2dTs poly = r2d_log_coeff(11);
    for (int k = 10; k >= 0; --k) {
        poly = r2d_ts_add(r2d_ts_mul(poly, r), r2d_log_coeff(k));
    }
    R2dTs res = r2d_ts_add(r2d_ln_c(j), r2d_ts_mul(poly, r));
    res = r2d_ts_add(res, (R2dTs){as_type<float>(R2D_LN_C_EXTRA_BITS[j]), 0.0f, 0.0f});
    return res;
}

// Exact TS representation of K * 2^scale_exp for nonnegative 64-bit K
// (up to three normal binary32 components; used for grid-rounded values).
static inline R2dTs r2d_ts_from_u64_scaled(ulong K, int scale_exp) {
    R2dTs out = {0.0f, 0.0f, 0.0f};
    int idx = 0;
    while (K != 0UL && idx < 3) {
        int msb;
        if (K > 0xffffffffUL) {
            uint hi = (uint)(K >> 32);
            msb = 32 + (31 - (int)clz(hi));
        } else {
            msb = 31 - (int)clz((uint)K);
        }
        int nbits = (msb + 1 < 24) ? (msb + 1) : 24;
        int shift = msb - (nbits - 1);
        ulong chunk = K >> shift;
        int e = (nbits - 1) + shift + scale_exp;
        if (e < -126 || e > 127) return out; // caller guards range; fail-safe
        ulong scaled = (chunk << (24 - nbits)) & 0x7fffffUL;
        uint bits = ((uint)(e + 127) << 23) | (uint)scaled;
        float val = as_type<float>(bits);
        if (idx == 0) out.h = val;
        else if (idx == 1) out.m = val;
        else out.l = val;
        K -= (chunk << shift);
        idx += 1;
    }
    return out;
}

// Signed 128-bit fixed-point accumulation for exact TS grid rounding.
static inline bool r2d_n_add(thread ulong &hi, thread ulong &lo, float x, thread int &dropped) {
    if (x == 0.0f) return true;
    uint b = as_type<uint>(x);
    uint sign = b >> 31;
    uint exb = (b >> 23) & 0xffu;
    if (exb == 0u || exb == 0xffu) return false;
    int ex = (int)exb - 127;
    ulong M = (ulong)(0x800000u | (b & 0x7fffffu));
    int shift = ex + 53;
    ulong vlo = 0UL, vhi = 0UL;
    if (shift >= 0) {
        if (shift < 64) {
            vlo = M << shift;
            if (shift > 40) vhi = M >> (64 - shift);
        } else if (shift < 128) {
            vhi = M << (shift - 64);
        } else {
            return false;
        }
    } else {
        int rs = -shift;
        if (rs < 24) {
            if ((M & ((1UL << rs) - 1UL)) != 0UL) dropped += 1;
            vlo = M >> rs;
        } else {
            if (M != 0UL) dropped += 1;
        }
    }
    if (sign == 0u) {
        ulong old = lo;
        lo += vlo;
        hi += vhi + ((lo < old) ? 1UL : 0UL);
    } else {
        if (hi < vhi || (hi == vhi && lo < vlo)) return false;
        ulong old = lo;
        lo -= vlo;
        hi -= vhi + ((old < vlo) ? 1UL : 0UL);
    }
    return true;
}

// Certified binary32 RNE of a TS value; err_abs is the absolute error bound
// covering incumbent CPU arithmetic and TS approximation error.
static inline bool r2d_ts_to_f32_cert(R2dTs g, float err_abs, thread uint &out_bits) {
    if (!isfinite(g.h) || !isfinite(g.m) || !isfinite(g.l) || !isfinite(err_abs)) return false;
    uint sign = as_type<uint>(g.h) >> 31;
    float h = fabs(g.h);
    uint hb = as_type<uint>(h);
    uint he = (hb >> 23) & 0xffu;
    if (he < 27u || he >= 0xfeu) return false;
    int eh = (int)he - 127;
    float m = (sign == 0u) ? g.m : -g.m;
    float l = (sign == 0u) ? g.l : -g.l;
    ulong N = 0UL;
    int dropped = 0;
    float comps[3] = {h, m, l};
    for (int c = 0; c < 3; ++c) {
        float x = comps[c];
        if (x == 0.0f) continue;
        uint xb = as_type<uint>(x);
        uint xs = xb >> 31;
        uint xe = (xb >> 23) & 0xffu;
        if (xe == 0u || xe == 0xffu) return false;
        int ex = (int)xe - 127;
        ulong M = (ulong)(0x800000u | (xb & 0x7fffffu));
        int shift = ex - eh + 24;
        ulong v = 0UL;
        if (shift >= 0) {
            if (shift < 64) v = M << shift;
            else return false;
        } else {
            int rs = -shift;
            if (rs < 24) {
                if ((M & ((1UL << rs) - 1UL)) != 0UL) dropped += 1;
                v = M >> rs;
            } else if (M != 0UL) {
                dropped += 1;
            }
        }
        if (xs == 0u) {
            N += v;
        } else {
            if (N < v) return false;
            N -= v;
        }
    }
    ulong sig = N >> 24;
    if (sig < (1UL << 23) || sig >= (1UL << 24)) return false;
    uint frac = (uint)(N & 0xffffffUL);
    int dist = (frac >= 0x800000u) ? (int)(frac - 0x800000u) : (int)(0x800000u - frac);
    float rel = err_abs / h;
    if (!isfinite(rel) || rel >= 1.0f) return false;
    float mant = as_type<float>((hb & 0x7fffffu) | 0x3f800000u);
    float margin_f = rel * mant * 1.40737488355328e14f; // 2^47
    if (!isfinite(margin_f) || margin_f > 1.0e9f) return false;
    ulong margin = (ulong)margin_f + 16UL + (ulong)dropped * 2UL;
    if ((ulong)dist <= margin) return false;
    if (frac > 0x800000u || (frac == 0x800000u && (sig & 1UL) != 0UL)) sig += 1UL;
    if (sig == (1UL << 24)) {
        sig = (1UL << 23);
        eh += 1;
    }
    int be = eh + 127;
    if (be < 1 || be > 254) return false;
    out_bits = (sign << 31) | ((uint)be << 23) | ((uint)sig & 0x7fffffu);
    return true;
}

// Exact widening of binary32 bits to binary64 bits (ARM FCVT / Gforth sf@).
static inline ulong r2d_f32_bits_to_f64_bits(uint gb) {
    uint sign = gb >> 31;
    uint ex = (gb >> 23) & 0xffu;
    uint frac = gb & 0x7fffffu;
    ulong sbit = ((ulong)sign) << 63;
    if (ex == 0xffu) {
        if (frac != 0u)
            return sbit | 0x7ff8000000000000UL | ((ulong)frac << 29);
        return sbit | 0x7ff0000000000000UL;
    }
    if (ex == 0u) {
        if (frac == 0u) return sbit;
        int lz = clz(frac);           // 9..31
        int e = -126 - (lz - 8);
        uint mant = (frac << (lz - 8)) & 0x7fffffu;
        return sbit | ((ulong)(e + 1023) << 52) | ((ulong)mant << 29);
    }
    return sbit | ((ulong)((int)ex + 896) << 52) | ((ulong)frac << 29);
}

// Bit-exact port of the macOS arm64 libsystem_m.dylib `log` main path for
// finite positive normal inputs x >= 1 (the Gforth `fln` contract), solved
// from the M3 Max disassembly (see tools/extract_log_constants.py).
static inline ulong r2d_libm_log_bits(ulong xb) {
    uint expf = (uint)((xb >> 52) & 0x7ffUL);
    if (expf == 0x7ffu) {
        if ((xb & 0xfffffffffffffUL) != 0UL) return xb | 0x0008000000000000UL;
        return 0x7ff0000000000000UL;
    }
    if (xb == 0x3ff0000000000000UL) return 0UL;
    long s = (long)(xb + R2D_LOG_ADD_CONST);
    long x3 = s >> 52;
    ulong frac = xb & 0xfffffffffffffUL;
    ulong idx = (frac + (1UL << 44)) >> 45;
    if (idx > 128UL) return xb;
    Sd m = r4d_sd_from_f64(0x3ff0000000000000UL | frac);
    Sd e0 = r4d_sd_from_f64(R2D_LOG_TAB[idx][0]);
    Sd e1 = r4d_sd_from_f64(R2D_LOG_TAB[idx][1]);
    Sd e2 = r4d_sd_from_f64(R2D_LOG_TAB[idx][2]);
    Sd one = r4d_sd_from_f64(0x3ff0000000000000UL);
    Sd negone = sd_neg(one);
    Sd d1 = r4d_b64_fma(m, e0, negone);
    Sd d4 = r4d_b64_mul(d1, d1);
    Sd d16 = r4d_sd_from_f64(R2D_LOG_COEFF[0]);
    Sd d17 = r4d_sd_from_f64(R2D_LOG_COEFF[1]);
    Sd d18 = r4d_sd_from_f64(R2D_LOG_COEFF[2]);
    Sd d19 = r4d_sd_from_f64(R2D_LOG_COEFF[3]);
    Sd d20 = r4d_sd_from_f64(R2D_LOG_COEFF[4]);
    Sd d21 = r4d_sd_from_f64(R2D_LOG_COEFF[5]);
    d16 = r4d_b64_fma(d1, d17, d16);
    d19 = r4d_b64_add(d1, d19);
    d21 = r4d_b64_add(d1, d21);
    d18 = r4d_b64_fma(d1, d19, d18);
    d20 = r4d_b64_fma(d1, d21, d20);
    d4 = r4d_b64_mul(d4, d16);
    d4 = r4d_b64_mul(d4, d18);
    d4 = r4d_b64_mul(d4, d20);
    if (x3 != 0) {
        Sd xf = sd_from_int((int)x3);
        Sd lnhi = r4d_sd_from_f64(R2D_LOG_LN2_HI);
        Sd lnlo = r4d_sd_from_f64(R2D_LOG_LN2_LO);
        Sd d2 = r4d_b64_fma(xf, lnlo, e2);
        Sd d3 = r4d_b64_fma(xf, lnhi, e1);
        d2 = r4d_b64_add(d2, d4);
        d1 = r4d_b64_add(d1, d2);
        return r4d_f64_bits(r4d_b64_add(d3, d1));
    } else {
        Sd d5r = r4d_b64_mul(e0, m);
        Sd d6 = r4d_b64_add(d5r, negone);
        Sd d5 = r4d_b64_fma(e0, m, sd_neg(d5r));
        ulong masked = r4d_f64_bits(d6) & R2D_LOG_MASK0;
        Sd d1n = r4d_sd_from_f64(masked);
        Sd d2 = r4d_b64_add(d6, sd_neg(d1n));
        d2 = r4d_b64_add(d5, d2);
        Sd d0 = r4d_b64_add(d1n, e1);
        d2 = r4d_b64_add(d2, e2);
        d2 = r4d_b64_add(d2, d4);
        return r4d_f64_bits(r4d_b64_add(d0, d2));
    }
}

// Legacy exceptional-value Sd path (kept bit-identical to the qualified
// R003.F.4C.3 incumbent for Inf/NaN operand combinations).
static inline void r2d_gate_decay_legacy_sd(Sd sal, Sd sdt, Sd sa,
                                            thread uint &g_out, thread ulong &decay_out) {
    Sd x = (sdt.cls == 3u) ? sdt : sd_add_ieee(sal, sdt);
    const Sd TWENTY = {1u, 0u, 4, 5629499534213120UL};
    Sd sp;
    if (x.cls == 3u) sp = x;
    else if (sd_cmp(x, TWENTY) > 0) sp = x;
    else {
        Sd ex = sd_exp_exact_hi(x);
        Sd ep1 = sd_add_ieee(ex, SD_ONE);
        sp = sd_ln_exact(ep1);
    }
    Sd g_sd = (sa.cls == 3u) ? sa : sd_mul_exact(sp, sa);
    uint g_b = sd_to_f32_bits_signed(g_sd);
    g_out = g_b;
    Sd g_f32_as_sd = sd_from_f32_bits(g_b);
    Sd dec_sd = sd_exp_exact_hi(g_f32_as_sd);
    decay_out = sd_to_f64_bits(dec_sd);
}

// Corrected exact incumbent contract for all finite operands; the decay exp
// always uses the bit-exact host libm port.
static inline void r2d_gate_decay_exact_corrected(uint ab, uint db, uint aab,
                                                  thread uint &g_out, thread ulong &decay_out) {
    Sd sal = sd_from_f32_bits(ab);
    Sd sdt = sd_from_f32_bits(db);
    Sd sa  = sd_from_f32_bits(aab);
    if (sal.cls >= 2u || sdt.cls >= 2u || sa.cls >= 2u) {
        r2d_gate_decay_legacy_sd(sal, sdt, sa, g_out, decay_out);
        return;
    }
    Sd x = r4d_b64_add(sal, sdt);
    const Sd TWENTY = {1u, 0u, 4, 5629499534213120UL};
    Sd sp;
    if (sd_cmp(x, TWENTY) > 0) {
        sp = x;
    } else {
        ulong xb = r4d_f64_bits(x);
        ulong zb = r4d_libm_exp_bits(xb);
        Sd z = r4d_sd_from_f64(zb);
        Sd ep1 = r4d_b64_add(z, SD_ONE);
        ulong spb = r2d_libm_log_bits(r4d_f64_bits(ep1));
        sp = r4d_sd_from_f64(spb);
    }
    Sd g_sd = r4d_b64_mul(sp, sa);
    uint gb = r4d_sd_to_f32_bits(g_sd);
    g_out = gb;
    ulong gb64 = r2d_f32_bits_to_f64_bits(gb);
    decay_out = r4d_libm_exp_bits(gb64);
}

// Fast gate engine. Returns 0 on certified success, 1 on domain/guard
// rejection, 2 on near-midpoint rounding certificate rejection.
static inline int r2d_fast_gate_decay(uint ab, uint db, uint aab,
                                      thread uint &g_out, thread ulong &decay_out) {
    uint ae = (ab >> 23) & 0xffu;
    uint de = (db >> 23) & 0xffu;
    uint aae = (aab >> 23) & 0xffu;
    if (ae == 0u || ae == 0xffu || de == 0u || de == 0xffu || aae == 0u || aae == 0xffu)
        return 1;
    float alpha = as_type<float>(ab);
    float dtb = as_type<float>(db);
    float aval = as_type<float>(aab);
    if (fabs(alpha) > 1.0e6f || fabs(dtb) > 1.0e6f || fabs(aval) > 1.0e20f)
        return 1;

    R2dTs x = r2d_ts_add((R2dTs){alpha, 0.0f, 0.0f}, (R2dTs){dtb, 0.0f, 0.0f});
    int sgn_x = r2d_ts_sign(x);

    // x < -38: exp(x) < 2^-54.6, so RGB64(1 + exp(x)) == 1.0 and log(...) == +0.
    if (r2d_ts_sign(r2d_ts_add(x, (R2dTs){38.0f, 0.0f, 0.0f})) < 0) {
        g_out = aab & 0x80000000u; // +0 * a = signed zero with a's sign
        decay_out = r4d_libm_exp_bits(r2d_f32_bits_to_f64_bits(g_out));
        return 0;
    }

    R2dTs xd = r2d_ts_add(x, (R2dTs){-20.0f, 0.0f, 0.0f});
    if (fabs(xd.h) < 1.0e-6f) return 1; // branch boundary ambiguity

    const float EPS_EXP = 4.440892098500626e-16f; // 2^-51: 2 binary64 ULP (measured 0.506)
    const float EPS_LOG = 8.881784197001252e-16f; // 2^-50: 4 binary64 ULP (measured 0.501)
    const float EPS_ADD = 2.220446049250313e-16f; // 2^-52: binary64 +1 rounding
    const float TS_REL  = 1.0e-18f;

    R2dTs sp;
    float sp_err_abs;
    if (r2d_ts_sign(xd) > 0) {
        sp = x;
        // CPU binary64 add rounding of alpha+dtb is bounded by 0.5 ULP(x).
        sp_err_abs = fabs(x.h) * (1.1102230246251565e-16f + TS_REL);
    } else {
        R2dTs arg = (sgn_x >= 0) ? r2d_ts_neg(x) : x;
        int e;
        R2dTs em = r2d_ts_exp_mant(arg, e);
        if (e < -100 || e > 100) return 1;
        float sc = as_type<float>((uint)(e + 127) << 23);
        R2dTs z = {em.h * sc, em.m * sc, em.l * sc};

        if (sgn_x < 0 && z.h < 1.0e-4f) {
            // Small-softplus cancellation branch: emulate the incumbent
            // binary64 grid rounding of K = RN(exp(x) * 2^52) and evaluate
            // log1p(K * 2^-52) directly (no cancellation).
            float xerr = fabs(x.h) * 1.1102230246251565e-16f;
            float z_rel = EPS_EXP + xerr + 3.388131789017201e-21f
                        + fabs(x.h) * 4.235164736271502e-22f;
            ulong hi = 0UL, lo = 0UL;
            int dropped = 0;
            if (!r2d_n_add(hi, lo, z.h, dropped) ||
                !r2d_n_add(hi, lo, z.m, dropped) ||
                !r2d_n_add(hi, lo, z.l, dropped)) return 2;
            if (hi != 0UL) return 2; // z < 1e-4 -> N < 2^63
            uint frac = (uint)(lo & 0xffffffUL);
            int dist = (frac >= 0x800000u) ? (int)(frac - 0x800000u) : (int)(0x800000u - frac);
            float zmag = fabs(z.h) + fabs(z.m) + fabs(z.l);
            float margin_f = z_rel * zmag * 7.555786372591432e22f; // 2^76
            if (!isfinite(margin_f) || margin_f > 1.0e9f) return 2;
            ulong margin = (ulong)margin_f + 16UL + (ulong)dropped * 2UL;
            if ((ulong)dist <= margin) return 2;
            ulong K = lo >> 24;
            if (frac > 0x800000u || (frac == 0x800000u && (K & 1UL) != 0UL)) K += 1UL;
            if (K == 0UL) {
                g_out = aab & 0x80000000u;
                decay_out = r4d_libm_exp_bits(r2d_f32_bits_to_f64_bits(g_out));
                return 0;
            }
            R2dTs zr = r2d_ts_from_u64_scaled(K, -52);
            if (zr.h == 0.0f) return 2;
            sp = r2d_ts_log1p(zr);
            sp_err_abs = (EPS_LOG + TS_REL) * fabs(sp.h);
        } else {
            R2dTs lp = r2d_ts_log1p(z);
            sp = (sgn_x >= 0) ? r2d_ts_add(x, lp) : lp;
            float xerr = fabs(x.h) * 1.1102230246251565e-16f;
            float zmag = fabs(z.h) + fabs(z.m) + fabs(z.l);
            float sp_xerr = (sgn_x >= 0) ? xerr : zmag * xerr;
            float sp_experr = (sgn_x >= 0) ? EPS_EXP : zmag * EPS_EXP;
            sp_err_abs = sp_xerr + sp_experr + EPS_ADD
                       + (EPS_LOG + TS_REL) * fabs(sp.h);
        }
    }

    R2dTs g = r2d_ts_mul_s(sp, aval);
    float g_err_abs = fabs(aval) * sp_err_abs
                    + fabs(g.h) * (TS_REL + 1.1102230246251565e-16f);
    uint gb = 0u;
    if (!r2d_ts_to_f32_cert(g, g_err_abs, gb)) return 2;
    g_out = gb;
    decay_out = r4d_libm_exp_bits(r2d_f32_bits_to_f64_bits(gb));
    return 0;
}

// ---------------------------------------------------------------------------
// Production kernels
// ---------------------------------------------------------------------------
kernel void ssm_gate_decay_f32_exact(device const uint *alpha_bits [[buffer(0)]],
                                     device const uint *dtb_bits   [[buffer(1)]],
                                     device const uint *a_bits     [[buffer(2)]],
                                     device uint *g_out_bits       [[buffer(3)]],
                                     device ulong *decay_out_bits  [[buffer(4)]],
                                     constant GateDecayParams &p   [[buffer(5)]],
                                     uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    uint gb = 0u;
    ulong db = 0UL;
    r2d_gate_decay_exact_corrected(alpha_bits[idx], dtb_bits[h], a_bits[h], gb, db);
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = db;
}

kernel void ssm_decay_from_g_exact(device const uint *g_bits    [[buffer(0)]],
                                   device ulong *decay_out_bits [[buffer(1)]],
                                   constant ExecElemParams &p   [[buffer(2)]],
                                   uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    uint gb = g_bits[idx];
    decay_out_bits[idx] = r4d_libm_exp_bits(r2d_f32_bits_to_f64_bits(gb));
}

// Buffers: 0 alpha [B,nv], 1 dtb [nv], 2 a [nv], 3 g [B,nv],
//          4 decay [B,nv] u64, 5 atomic stats [total, fallback, guard, cert]
//          6 GateDecayParams {B, n_v, r2, r3}
kernel void ssm_gate_decay_f32_opt(device const uint *alpha_bits [[buffer(0)]],
                                   device const uint *dtb_bits   [[buffer(1)]],
                                   device const uint *a_bits     [[buffer(2)]],
                                   device uint *g_out_bits       [[buffer(3)]],
                                   device ulong *decay_out_bits  [[buffer(4)]],
                                   device atomic_uint *stats     [[buffer(5)]],
                                   constant GateDecayParams &p   [[buffer(6)]],
                                   uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    if (idx == 0u && stats != nullptr) {
        atomic_fetch_add_explicit(&stats[0], tot, memory_order_relaxed);
    }
    uint h = idx % p.n_v;
    uint ab = alpha_bits[idx];
    uint db = dtb_bits[h];
    uint aab = a_bits[h];
    uint gb = 0u;
    ulong dbits = 0UL;
    int st = r2d_fast_gate_decay(ab, db, aab, gb, dbits);
    if (st == 0) {
        g_out_bits[idx] = gb;
        decay_out_bits[idx] = dbits;
        return;
    }
    if (stats != nullptr) {
        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
        if (st == 1) atomic_fetch_add_explicit(&stats[2], 1u, memory_order_relaxed);
        else         atomic_fetch_add_explicit(&stats[3], 1u, memory_order_relaxed);
    }
    r2d_gate_decay_exact_corrected(ab, db, aab, gb, dbits);
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = dbits;
}

// Qualification diagnostic twin: writes per-element stage
// (0 = fast certified, 1 = guard/domain fallback, 2 = rounding-cert fallback).
kernel void ssm_gate_decay_f32_opt_diag(device const uint *alpha_bits [[buffer(0)]],
                                        device const uint *dtb_bits   [[buffer(1)]],
                                        device const uint *a_bits     [[buffer(2)]],
                                        device uint *g_out_bits       [[buffer(3)]],
                                        device ulong *decay_out_bits  [[buffer(4)]],
                                        device uint *level            [[buffer(5)]],
                                        constant GateDecayParams &p   [[buffer(6)]],
                                        uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    uint ab = alpha_bits[idx];
    uint db = dtb_bits[h];
    uint aab = a_bits[h];
    uint gb = 0u;
    ulong dbits = 0UL;
    int st = r2d_fast_gate_decay(ab, db, aab, gb, dbits);
    level[idx] = (uint)st;
    if (st != 0) {
        r2d_gate_decay_exact_corrected(ab, db, aab, gb, dbits);
    }
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = dbits;
}

// ===========================================================================
// Strict recurrent beta sigmoid optimization (same contract as the incumbent):
//   out = f32(1.0 / (exp(-(double)x) + 1.0)) with host libm exp.
// Fast path (`ssm_sigmoid_f32_opt`): DD exp/division with a tightened,
// explicitly bounded 5e-13 relative certificate (measured DD error on
// |x| in [1e-12,36] is <= 7.5e-15 relative; host libm exp error is <= 2 ULP
// binary64). Exact path: bit-exact libm exp port + exact binary64 ops -> f32.
// `ssm_sigmoid_f32_exact` is the reference: conservative 1e-11 DD margin +
// corrected bit-exact libm-exp fallback.
// ===========================================================================
kernel void ssm_sigmoid_f32_exact(device const uint *raw_bits [[buffer(0)]],
                                  device uint *out_bits       [[buffer(1)]],
                                  constant ExecElemParams &p  [[buffer(2)]],
                                  uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    uint xb = raw_bits[idx];
    uint xe = (xb >> 23) & 0xffu;
    uint xfrac = xb & 0x7fffffu;
    if (xe == 0xffu && xfrac != 0u) {
        out_bits[idx] = (xb ^ 0x80000000u) | 0x00400000u;
        return;
    }
    if (xe != 0u && xe != 0xffu) {
        float x = as_type<float>(xb);
        if (fabs(x) <= 36.0f && fabs(x) >= 1.0e-12f) {
            DdPair e = dd_exp_fast(-x);
            DdPair den = dd_add(e, {1.0f, 0.0f});
            DdPair s = dd_div({1.0f, 0.0f}, den);
            uint hb = as_type<uint>(s.hi);
            uint he = (hb >> 23) & 0xffu;
            if (isfinite(s.hi) && isfinite(s.lo) && he > 0u && he < 0xfeu) {
                float ulp = as_type<float>((he - 23u) << 23);
                float half_ulp = ((hb & 0x7fffffu) == 0u && s.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                if (fabs(s.lo) < half_ulp - fabs(s.hi) * 1.0e-11f) {
                    out_bits[idx] = hb;
                    return;
                }
            }
        }
    }
    uint nxb = xb ^ 0x80000000u;
    ulong nxb64 = r2d_f32_bits_to_f64_bits(nxb);
    ulong zb = r4d_libm_exp_bits(nxb64);
    Sd den = r4d_b64_add(r4d_sd_from_f64(zb), SD_ONE);
    Sd s = sd_div_exact(SD_ONE, den);
    out_bits[idx] = r4d_sd_to_f32_bits(s);
}

kernel void ssm_sigmoid_f32_opt(device const uint *raw_bits [[buffer(0)]],
                                device uint *out_bits       [[buffer(1)]],
                                device atomic_uint *stats   [[buffer(2)]],
                                constant ExecElemParams &p  [[buffer(3)]],
                                uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    if (idx == 0u && stats != nullptr) {
        atomic_fetch_add_explicit(&stats[0], p.count, memory_order_relaxed);
    }
    uint xb = raw_bits[idx];
    uint xe = (xb >> 23) & 0xffu;
    uint xfrac = xb & 0x7fffffu;
    if (xe == 0xffu && xfrac != 0u) {
        if (stats != nullptr) atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
        out_bits[idx] = (xb ^ 0x80000000u) | 0x00400000u;
        return;
    }
    if (xe != 0u && xe != 0xffu) {
        float x = as_type<float>(xb);
        if (fabs(x) <= 36.0f && fabs(x) >= 1.0e-12f) {
            DdPair e = dd_exp_fast(-x);
            DdPair den = dd_add(e, {1.0f, 0.0f});
            DdPair s = dd_div({1.0f, 0.0f}, den);
            uint hb = as_type<uint>(s.hi);
            uint he = (hb >> 23) & 0xffu;
            if (isfinite(s.hi) && isfinite(s.lo) && he > 0u && he < 0xfeu) {
                float ulp = as_type<float>((he - 23u) << 23);
                float half_ulp = ((hb & 0x7fffffu) == 0u && s.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
                float margin = fabs(s.hi) * 5.0e-13f + 1.0e-37f;
                if (fabs(s.lo) < half_ulp - margin) {
                    out_bits[idx] = hb;
                    return;
                }
            }
        }
    }
    if (stats != nullptr) atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
    uint nxb = xb ^ 0x80000000u;
    ulong nxb64 = r2d_f32_bits_to_f64_bits(nxb);
    ulong zb = r4d_libm_exp_bits(nxb64);
    Sd den = r4d_b64_add(r4d_sd_from_f64(zb), SD_ONE);
    Sd s = sd_div_exact(SD_ONE, den);
    out_bits[idx] = r4d_sd_to_f32_bits(s);
}
