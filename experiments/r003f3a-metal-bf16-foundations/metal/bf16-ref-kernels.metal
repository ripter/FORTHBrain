// R003.F.3A — Experimental BF16 Metal projection reference kernels.
//
// Scope: correctness and inspectability, NOT production activation/performance.
// All kernels read BF16 weights in the on-disk GGUF layout (row-major [M,K]
// uint16 bits) and contiguous F32 activations ([B,K]) and write F32 outputs
// ([B, ldy]).  Fast math is OFF (compile_flags = 0 in the Forth module).
//
// Reference variants:
//   1. bf16_projection_f32_seq_ref
//        Straightforward sequential FP32 FMA accumulation (1 thread/output).
//        Approximate research result; not equivalent to the CPU binary64 tree.
//   2. bf16_projection_f32_tree_ref
//        Mirrors the production CPU fused2/fused2-trailing-odd accumulation
//        tree layout in FP32 (explicit fma, no reassociation).  Isolates
//        reduction order from precision.  Still FP32/FTZ, not strict parity.
//   3. bf16_projection_binary64_emu_ref
//        Integer-only software binary64 FMA/add emulation of the exact CPU
//        fused2 tree (paired rows + trailing odd row / M=1 path), including
//        subnormal BF16/F32 inputs and final binary64->binary32 RNE conversion.
//        It performs no floating-point arithmetic on the GPU, so it is immune
//        to the M3 Max Metal FP32 flush-to-zero behavior.  Slow reference only.
//
// Target CPU arithmetic characterized in experiments/r003f3a-metal-bf16-foundations/
// NUMERICAL-FEASIBILITY.md:
//   BF16 word bits w -> exact binary32 as ((uint)w << 16) -> exact binary64.
//   F32 activation -> exact binary64.
//   Products and sums use binary64 fmla.2d (products are exact in binary64:
//   <= 8 + 24 = 32 significant bits) with four 2-lane accumulators (8 lanes),
//   tree ((a0+a1)+(a2+a3)) per lane, then horizontal lane add, then scalar
//   tail.  Trailing odd rows (including M=1) use the single-row path: 16-wide
//   four-accumulator main loop, tree reduction, then an 8-wide tail folded
//   sequentially into v0 lanes, horizontal add, then scalar tail.

#include <metal_stdlib>
using namespace metal;

struct Bf16RefParams {
    uint batch;
    uint rows;
    uint cols;
    uint ldy;
};

static inline float bf16_bits_to_f32(uint bits) {
    // Exact BF16 -> binary32 widening (lower 16 bits zero); preserves
    // +/-0, subnormals, infinities and NaN payload bits in the bit pattern.
    return as_type<float>(bits << 16);
}

struct Sd {
    uint cls;   // 0 = zero, 1 = finite normal, 2 = inf, 3 = nan
    uint sign;  // 0 = positive, 1 = negative
    int exp;    // unbiased exponent of the MSB (finite normal only)
    ulong sig;  // 53-bit normalized significand, bit 52 set (finite only)
};

static inline Sd sd_zero(uint sign) {
    Sd r;
    r.cls = 0u; r.sign = sign; r.exp = 0; r.sig = 0UL;
    return r;
}

static inline Sd sd_nan_bits(uint bits) {
    Sd r;
    r.cls = 3u; r.sign = 0u; r.exp = 0; r.sig = (ulong)bits;
    return r;
}

static inline Sd sd_nan(void) {
    return sd_nan_bits(0x7fc00000u); // ARM default quiet NaN
}

static inline Sd sd_inf(uint sign) {
    Sd r;
    r.cls = 2u; r.sign = sign; r.exp = 0; r.sig = 0UL;
    return r;
}

static inline Sd sd_finite(uint sign, int exp, ulong sig) {
    Sd r;
    r.cls = 1u; r.sign = sign; r.exp = exp; r.sig = sig;
    return r;
}

// Position (0..63) of the most significant set bit; x must be non-zero.
static inline uint sd_msb64(ulong x) {
    uint n = 0u;
    if ((x >> 32) != 0UL) { x >>= 32; n += 32u; }
    if ((x >> 16) != 0UL) { x >>= 16; n += 16u; }
    if ((x >> 8) != 0UL)  { x >>= 8;  n += 8u;  }
    if ((x >> 4) != 0UL)  { x >>= 4;  n += 4u;  }
    if ((x >> 2) != 0UL)  { x >>= 2;  n += 2u;  }
    if ((x >> 1) != 0UL)  { n += 1u; }
    return n;
}

// Right shift with sticky capture into a separate flag.
static inline ulong sd_shr_sticky(ulong x, int d, thread uint &sticky) {
    if (d <= 0) return x;
    if (d >= 64) { if (x != 0UL) sticky = 1u; return 0UL; }
    ulong mask = (1UL << d) - 1UL;
    if ((x & mask) != 0UL) sticky = 1u;
    return x >> d;
}

// Round a fixed-point magnitude to 53-bit binary64.
// Value magnitude = (sum + extra_frac) * 2^(E-62), 0 < extra_frac < 1 if
// extra_sticky != 0.  This is used only when the extra fraction sits far
// below the rounding guard position (exponent-separated terms).
static inline Sd sd_round_pack(uint sign, ulong sum, int E, uint extra_sticky) {
    if (sum == 0UL) {
        if (extra_sticky != 0u) {
            // Tiny positive residual below grid resolution; in the application
            // domain (all finite terms have magnitude >= 2^-334) this cannot
            // occur for cancellation cases, but keep a safe non-zero fallback.
            // Represent the smallest normal binary64 here (should be unused).
            return sd_finite(sign, -1022, 1UL << 52);
        }
        return sd_zero(1u); // round-to-nearest exact cancellation => +0
    }
    uint h = sd_msb64(sum);
    int e = E - 62 + (int)h;
    ulong sig;
    if (h <= 52u) {
        sig = sum << (52u - h);
        // Extra sticky cannot coincide with this branch in our exponent range.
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
            if (sig == (1UL << 53)) {
                sig >>= 1;
                e += 1;
            }
        }
    }
    return sd_finite(sign, e, sig);
}

// Exact binary64 addition of two finite-normal Sd values (or zero/special).
static inline Sd sd_add(Sd a, Sd b) {
    // ARM64 NaN propagation order observed on the target CPU: the first NaN
    // operand (left operand, then right) is preserved with the quiet bit set.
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

    ulong sum;
    uint sign;
    uint extra = 0u;
    if (a.sign == b.sign) {
        sum = va + vb;
        sign = a.sign;
        extra = (lost_a | lost_b) ? 1u : 0u;
    } else {
        // Determine larger magnitude.
        int cmp;
        if (a.exp != b.exp) {
            cmp = (a.exp > b.exp) ? 1 : -1;
        } else {
            cmp = (a.sig > b.sig) ? 1 : ((a.sig < b.sig) ? -1 : 0);
        }
        if (cmp == 0) return sd_zero(1u);
        ulong big, small;
        uint lost_small;
        if (cmp > 0) {
            big = va; small = vb; lost_small = lost_b; sign = a.sign;
        } else {
            big = vb; small = va; lost_small = lost_a; sign = b.sign;
        }
        ulong d = big - small;
        if (lost_small != 0u) {
            // Exact = d - eps (0 < eps < 1 grid unit). Represent as
            // (d - 1) + (1 - eps): integer floor d-1 plus sticky fraction.
            sum = d - 1UL;
            extra = 1u;
        } else {
            sum = d;
            extra = 0u;
        }
    }
    return sd_round_pack(sign, sum, E, extra);
}

// Decode and multiply one BF16 word by one F32 activation as an exact binary64
// product (normalized to 53 bits with trailing zeros), returning specials too.
static inline Sd sd_product(uint wbits, uint xbits) {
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

    ulong prod = (ulong)mw_m * (ulong)mx_m;
    uint p = sd_msb64(prod); // 0..31
    int e = base_w + base_x + (int)p;
    ulong sig = prod << (52u - p);
    return sd_finite(sign, e, sig);
}

// Exact emulation of binary64 fma(w_d, x_d, acc).
static inline Sd sd_fma_bf16_f32(uint wbits, uint xbits, Sd acc) {
    if (acc.cls == 3u) return acc;
    Sd p = sd_product(wbits, xbits);
    if (p.cls == 3u) return p;
    if (p.cls == 2u) {
        if (acc.cls == 2u && acc.sign != p.sign) return sd_nan();
        if (acc.cls == 0u) return p;
        if (acc.cls == 1u) return p;
        return p;
    }
    if (acc.cls == 3u) return sd_nan();
    if (acc.cls == 2u) return acc;
    if (p.cls == 0u) {
        // fma(0, ..., acc): signed-zero rules in round-to-nearest yield +0
        // when acc is +0; otherwise acc is unchanged.
        if (acc.cls == 0u) return sd_zero(1u);
        return acc;
    }
    if (acc.cls == 0u) {
        // Initial accumulator is +0; adding exact product yields the product.
        return p;
    }
    return sd_add(acc, p);
}

// Exact binary64 value -> IEEE binary32 RNE bits (including f32 subnormals and
// overflow to infinity).  Integer-only; no FP32 arithmetic is performed.
static inline uint sd_to_f32_bits(Sd a) {
    uint signbit = (a.sign & 1u) << 31;
    if (a.cls == 0u) return 0u; // CPU fused2 zero results are observed +0.0
    if (a.cls == 2u) return signbit | 0x7f800000u;
    if (a.cls == 3u) return (uint)(a.sig & 0xffffffffUL);

    int e = a.exp;
    ulong sig = a.sig; // bit 52 set
    if (e > 127) {
        return signbit | 0x7f800000u;
    }
    if (e >= -126) {
        ulong q = sig >> 29; // 24 bits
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
        uint expfield = (uint)(e + 127);
        uint frac = (uint)(q & 0x7fffffUL);
        return signbit | (expfield << 23) | frac;
    }
    // Binary32 subnormal or underflow to signed zero.
    int k = -e - 97; // value / 2^-149 = sig * 2^-k; k >= 30 here
    uint raw;
    if (k >= 54) {
        raw = 0u;
    } else if (k == 53) {
        // sig * 2^-53 in [0.5, 1); rounds to 1 iff strictly > 0.5.
        ulong low = sig & ((1UL << 52) - 1UL);
        raw = (low != 0UL) ? 1u : 0u;
    } else {
        // k in [30, 52]
        ulong q = sig >> k;
        ulong rem = sig & ((1UL << k) - 1UL);
        uint guard = (uint)((sig >> (k - 1)) & 1UL);
        uint sticky = ((rem & ((1UL << (k - 1)) - 1UL)) != 0UL) ? 1u : 0u;
        if (guard != 0u && (sticky != 0u || ((q & 1UL) != 0UL))) q += 1UL;
        // q <= 0x800000; the bit pattern equals normal-min exponent/frac.
        raw = (uint)q;
    }
    return signbit | raw;
}

// ---------------------------------------------------------------------------
// Reference variant 1: straightforward sequential FP32 FMA (approximate).
// ---------------------------------------------------------------------------
static inline float bf16_dot_f32_seq(device const ushort *wrow,
                                     device const float *xrow,
                                     uint K) {
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        acc = fma(bf16_bits_to_f32((uint)wrow[k]), xrow[k], acc);
    }
    return acc;
}

kernel void bf16_projection_f32_seq_ref(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16RefParams &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x;
    const uint b = gid.y;
    if (row >= p.rows || b >= p.batch) return;
    const ulong wbase = (ulong)row * p.cols;
    const ulong xbase = (ulong)b * p.cols;
    output[(ulong)b * p.ldy + row] =
        bf16_dot_f32_seq(weights + wbase, input + xbase, p.cols);
}

// ---------------------------------------------------------------------------
// Reference variant 2: CPU fused2 tree order in FP32 (order-matched only).
// ---------------------------------------------------------------------------
static inline float bf16_dot_f32_tree(device const ushort *w,
                                      device const float *x,
                                      uint K, uint single_row) {
    if (single_row == 0u) {
        float a00 = 0.0f, a01 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f;
        float a20 = 0.0f, a21 = 0.0f;
        float a30 = 0.0f, a31 = 0.0f;
        uint k = 0u;
        for (; k + 16u <= K; k += 16u) {
            for (uint h = 0u; h < 2u; ++h) {
                const uint off = k + 8u * h;
                a00 = fma(bf16_bits_to_f32((uint)w[off + 0u]), x[off + 0u], a00);
                a01 = fma(bf16_bits_to_f32((uint)w[off + 1u]), x[off + 1u], a01);
                a10 = fma(bf16_bits_to_f32((uint)w[off + 2u]), x[off + 2u], a10);
                a11 = fma(bf16_bits_to_f32((uint)w[off + 3u]), x[off + 3u], a11);
                a20 = fma(bf16_bits_to_f32((uint)w[off + 4u]), x[off + 4u], a20);
                a21 = fma(bf16_bits_to_f32((uint)w[off + 5u]), x[off + 5u], a21);
                a30 = fma(bf16_bits_to_f32((uint)w[off + 6u]), x[off + 6u], a30);
                a31 = fma(bf16_bits_to_f32((uint)w[off + 7u]), x[off + 7u], a31);
            }
        }
        if (k + 8u <= K) {
            const uint off = k;
            a00 = fma(bf16_bits_to_f32((uint)w[off + 0u]), x[off + 0u], a00);
            a01 = fma(bf16_bits_to_f32((uint)w[off + 1u]), x[off + 1u], a01);
            a10 = fma(bf16_bits_to_f32((uint)w[off + 2u]), x[off + 2u], a10);
            a11 = fma(bf16_bits_to_f32((uint)w[off + 3u]), x[off + 3u], a11);
            a20 = fma(bf16_bits_to_f32((uint)w[off + 4u]), x[off + 4u], a20);
            a21 = fma(bf16_bits_to_f32((uint)w[off + 5u]), x[off + 5u], a21);
            a30 = fma(bf16_bits_to_f32((uint)w[off + 6u]), x[off + 6u], a30);
            a31 = fma(bf16_bits_to_f32((uint)w[off + 7u]), x[off + 7u], a31);
            k += 8u;
        }
        const float r00 = a00 + a10;
        const float r01 = a01 + a11;
        const float r20 = a20 + a30;
        const float r21 = a21 + a31;
        const float s00 = r00 + r20;
        const float s01 = r01 + r21;
        float sum = s00 + s01;
        for (; k < K; ++k) {
            sum = fma(bf16_bits_to_f32((uint)w[k]), x[k], sum);
        }
        return sum;
    } else {
        float a00 = 0.0f, a01 = 0.0f;
        uint k = 0u;
        if (K >= 16u) {
            float a10 = 0.0f, a11 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f;
            float a30 = 0.0f, a31 = 0.0f;
            for (; k + 16u <= K; k += 16u) {
                for (uint h = 0u; h < 2u; ++h) {
                    const uint off = k + 8u * h;
                    a00 = fma(bf16_bits_to_f32((uint)w[off + 0u]), x[off + 0u], a00);
                    a01 = fma(bf16_bits_to_f32((uint)w[off + 1u]), x[off + 1u], a01);
                    a10 = fma(bf16_bits_to_f32((uint)w[off + 2u]), x[off + 2u], a10);
                    a11 = fma(bf16_bits_to_f32((uint)w[off + 3u]), x[off + 3u], a11);
                    a20 = fma(bf16_bits_to_f32((uint)w[off + 4u]), x[off + 4u], a20);
                    a21 = fma(bf16_bits_to_f32((uint)w[off + 5u]), x[off + 5u], a21);
                    a30 = fma(bf16_bits_to_f32((uint)w[off + 6u]), x[off + 6u], a30);
                    a31 = fma(bf16_bits_to_f32((uint)w[off + 7u]), x[off + 7u], a31);
                }
            }
            const float r00 = a00 + a10;
            const float r01 = a01 + a11;
            const float r20 = a20 + a30;
            const float r21 = a21 + a31;
            a00 = r00 + r20;
            a01 = r01 + r21;
        }
        if (k + 8u <= K) {
            const uint off = k;
            a00 = fma(bf16_bits_to_f32((uint)w[off + 0u]), x[off + 0u], a00);
            a01 = fma(bf16_bits_to_f32((uint)w[off + 1u]), x[off + 1u], a01);
            a00 = fma(bf16_bits_to_f32((uint)w[off + 2u]), x[off + 2u], a00);
            a01 = fma(bf16_bits_to_f32((uint)w[off + 3u]), x[off + 3u], a01);
            a00 = fma(bf16_bits_to_f32((uint)w[off + 4u]), x[off + 4u], a00);
            a01 = fma(bf16_bits_to_f32((uint)w[off + 5u]), x[off + 5u], a01);
            a00 = fma(bf16_bits_to_f32((uint)w[off + 6u]), x[off + 6u], a00);
            a01 = fma(bf16_bits_to_f32((uint)w[off + 7u]), x[off + 7u], a01);
            k += 8u;
        }
        float sum = a00 + a01;
        for (; k < K; ++k) {
            sum = fma(bf16_bits_to_f32((uint)w[k]), x[k], sum);
        }
        return sum;
    }
}

kernel void bf16_projection_f32_tree_ref(
        device const ushort *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant Bf16RefParams &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x;
    const uint b = gid.y;
    if (row >= p.rows || b >= p.batch) return;
    const ulong wbase = (ulong)row * p.cols;
    const ulong xbase = (ulong)b * p.cols;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    output[(ulong)b * p.ldy + row] =
        bf16_dot_f32_tree(weights + wbase, input + xbase, p.cols, single_row);
}

// ---------------------------------------------------------------------------
// Reference variant 3: integer-only exact binary64 emulation of the CPU tree.
// ---------------------------------------------------------------------------
static inline Sd soft_dot_binary64_tree(device const ushort *w,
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
                a00 = sd_fma_bf16_f32((uint)w[off + 0u], xbits[off + 0u], a00);
                a01 = sd_fma_bf16_f32((uint)w[off + 1u], xbits[off + 1u], a01);
                a10 = sd_fma_bf16_f32((uint)w[off + 2u], xbits[off + 2u], a10);
                a11 = sd_fma_bf16_f32((uint)w[off + 3u], xbits[off + 3u], a11);
                a20 = sd_fma_bf16_f32((uint)w[off + 4u], xbits[off + 4u], a20);
                a21 = sd_fma_bf16_f32((uint)w[off + 5u], xbits[off + 5u], a21);
                a30 = sd_fma_bf16_f32((uint)w[off + 6u], xbits[off + 6u], a30);
                a31 = sd_fma_bf16_f32((uint)w[off + 7u], xbits[off + 7u], a31);
            }
        }
        if (k + 8u <= K) {
            const uint off = k;
            a00 = sd_fma_bf16_f32((uint)w[off + 0u], xbits[off + 0u], a00);
            a01 = sd_fma_bf16_f32((uint)w[off + 1u], xbits[off + 1u], a01);
            a10 = sd_fma_bf16_f32((uint)w[off + 2u], xbits[off + 2u], a10);
            a11 = sd_fma_bf16_f32((uint)w[off + 3u], xbits[off + 3u], a11);
            a20 = sd_fma_bf16_f32((uint)w[off + 4u], xbits[off + 4u], a20);
            a21 = sd_fma_bf16_f32((uint)w[off + 5u], xbits[off + 5u], a21);
            a30 = sd_fma_bf16_f32((uint)w[off + 6u], xbits[off + 6u], a30);
            a31 = sd_fma_bf16_f32((uint)w[off + 7u], xbits[off + 7u], a31);
            k += 8u;
        }
        const Sd r00 = sd_add(a00, a10);
        const Sd r01 = sd_add(a01, a11);
        const Sd r20 = sd_add(a20, a30);
        const Sd r21 = sd_add(a21, a31);
        const Sd s00 = sd_add(r00, r20);
        const Sd s01 = sd_add(r01, r21);
        Sd sum = sd_add(s00, s01);
        for (; k < K; ++k) {
            sum = sd_fma_bf16_f32((uint)w[k], xbits[k], sum);
        }
        return sum;
    } else {
        if (K >= 16u) {
            for (; k + 16u <= K; k += 16u) {
                for (uint h = 0u; h < 2u; ++h) {
                    const uint off = k + 8u * h;
                    a00 = sd_fma_bf16_f32((uint)w[off + 0u], xbits[off + 0u], a00);
                    a01 = sd_fma_bf16_f32((uint)w[off + 1u], xbits[off + 1u], a01);
                    a10 = sd_fma_bf16_f32((uint)w[off + 2u], xbits[off + 2u], a10);
                    a11 = sd_fma_bf16_f32((uint)w[off + 3u], xbits[off + 3u], a11);
                    a20 = sd_fma_bf16_f32((uint)w[off + 4u], xbits[off + 4u], a20);
                    a21 = sd_fma_bf16_f32((uint)w[off + 5u], xbits[off + 5u], a21);
                    a30 = sd_fma_bf16_f32((uint)w[off + 6u], xbits[off + 6u], a30);
                    a31 = sd_fma_bf16_f32((uint)w[off + 7u], xbits[off + 7u], a31);
                }
            }
            const Sd r00 = sd_add(a00, a10);
            const Sd r01 = sd_add(a01, a11);
            const Sd r20 = sd_add(a20, a30);
            const Sd r21 = sd_add(a21, a31);
            a00 = sd_add(r00, r20);
            a01 = sd_add(r01, r21);
        }
        if (k + 8u <= K) {
            const uint off = k;
            a00 = sd_fma_bf16_f32((uint)w[off + 0u], xbits[off + 0u], a00);
            a01 = sd_fma_bf16_f32((uint)w[off + 1u], xbits[off + 1u], a01);
            a00 = sd_fma_bf16_f32((uint)w[off + 2u], xbits[off + 2u], a00);
            a01 = sd_fma_bf16_f32((uint)w[off + 3u], xbits[off + 3u], a01);
            a00 = sd_fma_bf16_f32((uint)w[off + 4u], xbits[off + 4u], a00);
            a01 = sd_fma_bf16_f32((uint)w[off + 5u], xbits[off + 5u], a01);
            a00 = sd_fma_bf16_f32((uint)w[off + 6u], xbits[off + 6u], a00);
            a01 = sd_fma_bf16_f32((uint)w[off + 7u], xbits[off + 7u], a01);
            k += 8u;
        }
        Sd sum = sd_add(a00, a01);
        for (; k < K; ++k) {
            sum = sd_fma_bf16_f32((uint)w[k], xbits[k], sum);
        }
        return sum;
    }
}

kernel void bf16_projection_binary64_emu_ref(
        device const ushort *weights [[buffer(0)]],
        device const uint *input_bits [[buffer(1)]],
        device uint *output_bits [[buffer(2)]],
        constant Bf16RefParams &p [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint row = gid.x;
    const uint b = gid.y;
    if (row >= p.rows || b >= p.batch) return;
    const ulong wbase = (ulong)row * p.cols;
    const ulong xbase = (ulong)b * p.cols;
    const uint single_row = (((p.rows & 1u) != 0u) && (row + 1u == p.rows)) ? 1u : 0u;
    Sd s = soft_dot_binary64_tree(weights + wbase, input_bits + xbase,
                                  p.cols, single_row);
    output_bits[(ulong)b * p.ldy + row] = sd_to_f32_bits(s);
}
