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
