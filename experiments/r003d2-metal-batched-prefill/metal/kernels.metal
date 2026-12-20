// R003.A experimental binary32 Metal kernels.
// Forth supplies identical input bytes to these kernels and the CPU reference.
// None of these shaders is a strict binary64/strict-parity implementation.

#include <metal_stdlib>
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

// One 256-thread workgroup.  Each thread walks a strided partition, followed
// by a deterministic tree reduction.  The partition/order differs from the
// sequential binary64 CPU reference and is intentionally reported as such.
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

// Shared row-major A[M,K] times independent row-major X[B,K,N].
// C is row-major B,M,N.  Batch selection and dispatch geometry come from Forth.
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

// GGUF-compatible block_q8_0: 34 bytes = little-endian binary16 scale and
// 32 signed int8 values.  Forth validates that cols is a multiple of 32.
// Output is token-major [B,M], exactly matching matmul-q8_0-q8_0-scalar.
// Scale products and accumulation are experimental binary32, not the
// portable reference's binary64 accumulation contract.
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

// R003.B/C: one SIMD group per (row, token). Each lane owns whole Q8_0
// blocks, so its integer dot is exact and coalesced 32-byte payloads are read
// without a threadgroup staging copy. Partial binary32 block sums are reduced
// with simd_sum; this is a different reduction tree from every CPU kernel.
// Forth dispatches rows*32 by batch threads in 32-thread groups.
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

// Native-fused2-order candidate. Each of four float lanes reproduces the
// integer sums formed by the two ARM64 SDOT instructions. Even/odd Q8_0
// blocks have independent binary32 FMA accumulators, followed by the same
// pairwise reduction. Odd-M rowloop tail ordering is not claimed here; the
// supported Qwen3.5-0.8B Q8 projection matrices have even M.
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

// R003.D.2: weight-reusing B=4 tiled fused2 Q8_0 projection.
// Each thread computes up to 4 consecutive prompt tokens for one output row,
// loading each 34-byte weight block once into registers and accumulating each
// token with the exact q8_0_projection_fused2 lane, even/odd FMA, and pairwise
// reduction order.  Output is token-major [B, M], bit-identical to running
// q8_0_projection_fused2 per (row, batch).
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
