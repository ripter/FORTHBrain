// ===========================================================================
// R003.G.2D — STRICT RECURRENT GATE / DECAY OPTIMIZATION CANDIDATE
//
// Contract: bit-identical to the incumbent portable binary64 Forth path:
//   x     = (double)alpha + (double)dtb           (binary64 RNE)
//   sp    = (x > 20) ? x : log(exp(x) + 1)        (macOS ARM64 libm binary64)
//   g     = (float)(sp * (double)a)               (binary32 RNE)
//   decay = exp((double)g)                        (binary64 RNE, stored as u64)
//
// Fast path: triple-single (3 x binary32, ~72-bit) arithmetic with exact
// 64-entry tables (64-bit range reduction); every result is certified against
// the incumbent binary64 reference and falls back to the existing exact Sd
// arithmetic for: exceptional/out-of-domain values, near-midpoint rounding
// certificates, or any non-finite input.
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

// exp(x) = 2^out_e * (h + m + l), h in [1, 2), for |x| <= ~700.
// x may carry up to 48 bits (alpha + dtb); range-reduction constant carries a
// 4th residual scalar to avoid cancellation loss at large |x|.
static inline R2dTs r2d_ts_exp_mant(R2dTs x, thread int &out_e) {
    const float INV = 92.33248138427734f; // f32(64/ln2) = 0x42b8b2af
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
    // Normalize the full TS value (not just h) into [1, 2): a value just
    // below 1 can have h == 1.0f with negative residual (e.g. exp(-1e-9)).
    if (r2d_ts_sign(r2d_ts_add(res, (R2dTs){-1.0f, 0.0f, 0.0f})) < 0) {
        res.h *= 2.0f; res.m *= 2.0f; res.l *= 2.0f; q -= 1;
    } else if (r2d_ts_sign(r2d_ts_add(res, (R2dTs){-2.0f, 0.0f, 0.0f})) >= 0) {
        res.h *= 0.5f; res.m *= 0.5f; res.l *= 0.5f; q += 1;
    }
    out_e = q;
    return res;
}

// log1p(z) for z in (0, 1]. Small-z branch is a direct Taylor series (no
// cancellation); the table branch uses c_j = 1 + (j + 0.5)/64 and |r| <= 1/128.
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

// Signed 128-bit fixed-point accumulation for exact TS -> binary64 rounding.
// Scale: value * 2^76, with 24 guard bits below the 53-bit binary64 ULP.
static inline bool r2d_n_add(thread ulong &hi, thread ulong &lo, float x, thread int &dropped) {
    if (x == 0.0f) return true;
    uint b = as_type<uint>(x);
    uint sign = b >> 31;
    uint exb = (b >> 23) & 0xffu;
    if (exb == 0u) return false; // subnormal TS component -> exact fallback
    if (exb == 0xffu) return false;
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
            ulong mask = (1UL << rs) - 1UL;
            if ((M & mask) != 0UL) dropped += 1;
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

// Certify RN64(2^e * (v.h + v.m + v.l)) == out_bits. v.h must be in [1, 2);
// rel_err bounds the relative error of the TS approximation itself.
static inline bool r2d_ts_to_f64_bits(R2dTs v, int e, float rel_err, thread ulong &out_bits) {
    uint hb = as_type<uint>(v.h);
    uint hv_exp = (hb >> 23) & 0xffu;
    // [1,2) normally; h may round to exactly 2.0f with a negative TS residual
    // for a value just below 2 (e.g. exp(-1e-9) normalized to exponent -1).
    if (hv_exp != 127u && hv_exp != 128u) return false;
    if (!isfinite(v.h) || !isfinite(v.m) || !isfinite(v.l)) return false;
    ulong hi = 0UL, lo = 0UL;
    int dropped = 0;
    if (!r2d_n_add(hi, lo, v.h, dropped)) return false;
    if (!r2d_n_add(hi, lo, v.m, dropped)) return false;
    if (!r2d_n_add(hi, lo, v.l, dropped)) return false;
    ulong sig = (hi << 40) | (lo >> 24);
    if (sig < (1UL << 52) || sig >= (1UL << 53)) return false;
    uint frac = (uint)(lo & 0xffffffUL);
    int dist = (frac >= 0x800000u) ? (int)(frac - 0x800000u) : (int)(0x800000u - frac);
    const float S76 = 7.555786372591432e22f; // 2^76
    float vmag = fabs(v.h) + fabs(v.m) + fabs(v.l);
    ulong margin = (ulong)(rel_err * vmag * S76) + 16UL + (ulong)dropped * 2UL;
    if ((ulong)dist <= margin) return false;
    if (frac > 0x800000u || (frac == 0x800000u && (sig & 1UL) != 0UL)) sig += 1UL;
    if (sig == (1UL << 53)) {
        sig = (1UL << 52);
        e += 1;
    }
    if (e < -1022 || e > 1023) return false;
    out_bits = ((ulong)(e + 1023) << 52) | (sig & 0xfffffffffffffUL);
    return true;
}

// Certify RN32 of a TS value (leading component h, residual m+l) against an
// absolute error bound covering the incumbent CPU arithmetic (not just the TS
// approximation). Exact 64-bit fixed-point rounding with 24 guard bits below
// the binary32 ULP (24-bit significand); requires the distance to the nearest
// binary32 rounding midpoint to exceed the certified error bound.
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
    // value * 2^(47 - eh); leading significand occupies bits 24..47.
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
            } else {
                if (M != 0UL) dropped += 1;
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

// Returns 0 on certified fast success, 1 on g-stage guard/certificate failure,
// 2 on decay-stage certificate failure (with g_out already certified).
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
    R2dTs xd = r2d_ts_add(x, (R2dTs){-20.0f, 0.0f, 0.0f});
    if (fabs(xd.h) < 1.0e-8f) return 1; // branch boundary ambiguity
    int sgn_x = r2d_ts_sign(x);
    if (sgn_x < 0 && -x.h > 24.0f) return 1;

    R2dTs sp;
    float sp_err_abs;
    if (r2d_ts_sign(xd) > 0) {
        sp = x;
        sp_err_abs = fabs(x.h) * (1.1102230246251565e-16f + 1.0e-18f);
    } else {
        R2dTs arg = (sgn_x >= 0) ? r2d_ts_neg(x) : x;
        int e;
        R2dTs em = r2d_ts_exp_mant(arg, e);
        if (e < -100 || e > 100) return 1;
        float sc = as_type<float>((uint)(e + 127) << 23);
        R2dTs z = {em.h * sc, em.m * sc, em.l * sc};
        R2dTs lp = r2d_ts_log1p(z);
        sp = (sgn_x >= 0) ? r2d_ts_add(x, lp) : lp;
        const float eps_exp = 4.440892098500626e-16f; // 2^-51 (2 ULP exp)
        const float eps_log = 8.881784197001252e-16f; // 2^-50 (4 ULP log)
        float zterm = (sgn_x >= 0) ? 1.0f : z.h;
        sp_err_abs = zterm * eps_exp + 2.220446049250313e-16f
                   + eps_log * fabs(sp.h) + 1.0e-18f * fabs(sp.h);
    }

    R2dTs g = r2d_ts_mul_s(sp, aval);
    float g_err_abs = fabs(aval) * sp_err_abs
                    + fabs(g.h) * (1.0e-18f + 1.1102230246251565e-16f);
    uint gb = 0u;
    if (!r2d_ts_to_f32_cert(g, g_err_abs, gb)) return 1;
    g_out = gb;

    float gv = as_type<float>(gb);
    if (!isfinite(gv) || fabs(gv) > 700.0f) return 2;
    int dexp;
    R2dTs dm = r2d_ts_exp_mant((R2dTs){gv, 0.0f, 0.0f}, dexp);
    float err_rel = 3.388131789017201e-21f + fabs(gv) * 4.235164736271502e-22f;
    ulong dbits = 0UL;
    if (!r2d_ts_to_f64_bits(dm, dexp, err_rel, dbits)) return 2;
    decay_out = dbits;
    return 0;
}

// Exact incumbent implementation (preserved as the safe fallback and
// selectable reference kernel `ssm_gate_decay_f32_exact`).
static inline void r2d_gate_decay_exact(uint ab, uint db, uint aab,
                                        thread uint &g_out, thread ulong &decay_out) {
    Sd sal = sd_from_f32_bits(ab);
    Sd sdt = sd_from_f32_bits(db);
    Sd sa  = sd_from_f32_bits(aab);
    Sd x = (sdt.cls == 3u) ? sdt : sd_add_ieee(sal, sdt);
    const Sd TWENTY = {1u, 0u, 4, 5629499534213120UL};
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
    g_out = g_b;
    Sd g_f32_as_sd = sd_from_f32_bits(g_b);
    Sd dec_sd = sd_exp_exact_hi(g_f32_as_sd);
    decay_out = sd_to_f64_bits(dec_sd);
}

// Fast-path production candidate. Buffers:
//  0 alpha_bits [B,n_v]  1 dtb_bits [n_v]  2 a_bits [n_v]
//  3 g_out_bits [B,n_v]  4 decay_out_bits [B,n_v] u64
//  5 stats [total_elements, fallback_elements, g_fail, decay_fail]
//  6 GateDecayParams {B, n_v, r2, r3}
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
    if (st == 2) {
        // g is already certified; only the binary64 decay needs exact exp.
        Sd g_sd = sd_from_f32_bits(gb);
        decay_out_bits[idx] = sd_to_f64_bits(sd_exp_exact_hi(g_sd));
        g_out_bits[idx] = gb;
        return;
    }
    r2d_gate_decay_exact(ab, db, aab, gb, dbits);
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = dbits;
}

// Fast decay-from-g candidate (tap intervention path), same buffers as the
// incumbent plus device counters:
//  0 g_bits [count] 1 decay_bits [count] u64 2 stats 3 ExecElemParams
kernel void ssm_decay_from_g_f32_opt(device const uint *g_bits       [[buffer(0)]],
                                     device ulong *decay_out_bits    [[buffer(1)]],
                                     device atomic_uint *stats       [[buffer(2)]],
                                     constant ExecElemParams &p      [[buffer(3)]],
                                     uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    if (idx == 0u && stats != nullptr) {
        atomic_fetch_add_explicit(&stats[0], p.count, memory_order_relaxed);
    }
    uint gb = g_bits[idx];
    uint ge = (gb >> 23) & 0xffu;
    float gv = as_type<float>(gb);
    if (ge != 0u && ge != 0xffu && isfinite(gv) && fabs(gv) <= 700.0f) {
        int dexp;
        R2dTs dm = r2d_ts_exp_mant((R2dTs){gv, 0.0f, 0.0f}, dexp);
        float err_rel = 3.388131789017201e-21f + fabs(gv) * 4.235164736271502e-22f;
        ulong dbits = 0UL;
        if (r2d_ts_to_f64_bits(dm, dexp, err_rel, dbits)) {
            decay_out_bits[idx] = dbits;
            return;
        }
    }
    if (stats != nullptr) {
        atomic_fetch_add_explicit(&stats[1], 1u, memory_order_relaxed);
    }
    Sd g_sd = sd_from_f32_bits(gb);
    decay_out_bits[idx] = sd_to_f64_bits(sd_exp_exact_hi(g_sd));
}

// Qualification diagnostic twin: same arithmetic, writes the per-element
// stage (0 = L1 TS certified, 1 = g-stage failure -> full exact,
// 2 = decay-stage failure -> exact exp only).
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
    if (st == 0) {
        g_out_bits[idx] = gb;
        decay_out_bits[idx] = dbits;
        return;
    }
    if (st == 2) {
        Sd g_sd = sd_from_f32_bits(gb);
        decay_out_bits[idx] = sd_to_f64_bits(sd_exp_exact_hi(g_sd));
        g_out_bits[idx] = gb;
        return;
    }
    r2d_gate_decay_exact(ab, db, aab, gb, dbits);
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = dbits;
}
