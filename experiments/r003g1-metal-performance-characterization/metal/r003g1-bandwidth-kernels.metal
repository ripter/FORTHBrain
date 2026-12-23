// R003.G.1 — Non-production diagnostic streaming bandwidth kernels.
// Used only to measure practical device streaming throughput under this host
// and compare it with logical tensor traffic derived from production kernels.
#include <metal_stdlib>
using namespace metal;

struct BwReadParams { uint n4; uint reps; };

kernel void diag_stream_read(device const float4 *buf [[buffer(0)]],
                             device float *out [[buffer(1)]],
                             constant BwReadParams &p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint grid [[threads_per_grid]]) {
    float acc = 0.0f;
    for (uint r = 0u; r < p.reps; ++r) {
        for (uint i = gid; i < p.n4; i += grid) {
            float4 v = buf[i];
            acc += v.x + v.y + v.z + v.w;
        }
    }
    if (acc == -1234567.0f) out[0] = acc;
}

kernel void diag_stream_copy(device const float4 *src [[buffer(0)]],
                             device float4 *dst [[buffer(1)]],
                             constant uint &n4 [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < n4; i += grid) {
        dst[i] = src[i];
    }
}

kernel void diag_stream_write(device float4 *dst [[buffer(0)]],
                              constant uint &n4 [[buffer(1)]],
                              uint gid [[thread_position_in_grid]],
                              uint grid [[threads_per_grid]]) {
    float4 v = float4(1.0f, 2.0f, 3.0f, 4.0f);
    for (uint i = gid; i < n4; i += grid) {
        dst[i] = v;
    }
}
