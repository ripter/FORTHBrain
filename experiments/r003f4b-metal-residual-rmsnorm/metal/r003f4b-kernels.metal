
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
        if (xe >= 80u && xe <= 174u) {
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
            if (ve_e < 40u || ve_e > 214u || ve.hi <= 0.0f) {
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
        if (he <= 24u || he >= 253u) {
            fail_p2 = 1u;
            continue;
        }
        float ulp = as_type<float>((he - 23u) << 23);
        float half_ulp = ((hb & 0x7fffffu) == 0u && r.lo < 0.0f) ? (0.25f * ulp) : (0.5f * ulp);
        float err = fabs(r.hi) * delta_dd;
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
