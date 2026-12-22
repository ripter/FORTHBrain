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
