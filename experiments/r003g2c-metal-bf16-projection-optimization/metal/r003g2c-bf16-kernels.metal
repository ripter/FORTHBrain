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
