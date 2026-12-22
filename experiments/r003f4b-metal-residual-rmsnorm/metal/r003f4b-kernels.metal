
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
