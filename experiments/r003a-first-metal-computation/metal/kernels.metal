// R003.A experimental binary32 Metal kernels.
// Forth supplies identical input bytes to these kernels and the CPU reference.
// None of these shaders is a strict binary64/strict-parity implementation.

#include <metal_stdlib>
using namespace metal;

struct VectorParams { uint count; };
struct GemvParams { uint rows; uint cols; };
struct GemmParams { uint batch; uint rows; uint cols; uint inner; };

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
