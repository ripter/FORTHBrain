// R003.G.2D qualification-only negative-control kernels (never production).
// Each deliberately violates one certified contract property so the
// qualification harness demonstrates that it detects the defect class.

// 1. Unsound fast-path certification: returns the leading TS component without
// exact rounding/certificate and without fallback.
kernel void r2d_nc_unsound_cert(device const uint *alpha_bits [[buffer(0)]],
                                device const uint *dtb_bits   [[buffer(1)]],
                                device const uint *a_bits     [[buffer(2)]],
                                device uint *g_out_bits       [[buffer(3)]],
                                device ulong *decay_out_bits  [[buffer(4)]],
                                constant GateDecayParams &p   [[buffer(5)]],
                                uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    float al = as_type<float>(alpha_bits[idx]);
    float dt = as_type<float>(dtb_bits[h]);
    float av = as_type<float>(a_bits[h]);
    R2dTs x = r2d_ts_add((R2dTs){al, 0.0f, 0.0f}, (R2dTs){dt, 0.0f, 0.0f});
    int e;
    R2dTs z = r2d_ts_exp_mant(r2d_ts_neg(x), e);
    float sc = as_type<float>((uint)(e + 127) << 23);
    z.h *= sc; z.m *= sc; z.l *= sc;
    R2dTs lp = r2d_ts_log1p(z);
    R2dTs sp = r2d_ts_add(x, lp);
    R2dTs g = r2d_ts_mul_s(sp, av);
    uint gb = as_type<uint>(g.h); // no rounding tie / error certificate
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = r4d_libm_exp_bits(r2d_f32_bits_to_f64_bits(gb));
}

// 2. Incorrect exponential rounding (flip one binary64 ULP).
kernel void r2d_nc_wrong_exp(device const uint *alpha_bits [[buffer(0)]],
                             device const uint *dtb_bits   [[buffer(1)]],
                             device const uint *a_bits     [[buffer(2)]],
                             device uint *g_out_bits       [[buffer(3)]],
                             device ulong *decay_out_bits  [[buffer(4)]],
                             constant GateDecayParams &p   [[buffer(5)]],
                             uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    uint gb = 0u; ulong db = 0UL;
    r2d_gate_decay_exact_corrected(alpha_bits[idx], dtb_bits[h], a_bits[h], gb, db);
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = db ^ 1UL;
}

// 3. Lost subnormal contributions (flush subnormal binary64 decay to zero).
kernel void r2d_nc_lost_subnormal(device const uint *alpha_bits [[buffer(0)]],
                                  device const uint *dtb_bits   [[buffer(1)]],
                                  device const uint *a_bits     [[buffer(2)]],
                                  device uint *g_out_bits       [[buffer(3)]],
                                  device ulong *decay_out_bits  [[buffer(4)]],
                                  constant GateDecayParams &p   [[buffer(5)]],
                                  uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    uint gb = 0u; ulong db = 0UL;
    r2d_gate_decay_exact_corrected(alpha_bits[idx], dtb_bits[h], a_bits[h], gb, db);
    uint expf = (uint)((db >> 52) & 0x7ffUL);
    if (expf == 0u && (db & 0xfffffffffffffUL) != 0UL) db = 0UL;
    if (expf == 0u) { // also mimic DAZ on a zero-subnormal g input result
        g_out_bits[idx] = gb & 0x80000000u;
    } else {
        g_out_bits[idx] = gb;
    }
    decay_out_bits[idx] = db;
}

// 4. Incorrect saturation behavior: clamps the x > 20 branch to sp = 20.
kernel void r2d_nc_wrong_saturation(device const uint *alpha_bits [[buffer(0)]],
                                    device const uint *dtb_bits   [[buffer(1)]],
                                    device const uint *a_bits     [[buffer(2)]],
                                    device uint *g_out_bits       [[buffer(3)]],
                                    device ulong *decay_out_bits  [[buffer(4)]],
                                    constant GateDecayParams &p   [[buffer(5)]],
                                    uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    uint ab = alpha_bits[idx], db = dtb_bits[h], aab = a_bits[h];
    float al = as_type<float>(ab), dt = as_type<float>(db), av = as_type<float>(aab);
    uint gb = 0u; ulong dec = 0UL;
    if (al + dt > 20.0f) {
        float gc = 20.0f * av;
        gb = as_type<uint>(gc);
        dec = r4d_libm_exp_bits(r2d_f32_bits_to_f64_bits(gb));
    } else {
        r2d_gate_decay_exact_corrected(ab, db, aab, gb, dec);
    }
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = dec;
}

// 5. Incorrect signed zeros: drops the sign of a zero g output.
kernel void r2d_nc_signed_zero(device const uint *alpha_bits [[buffer(0)]],
                               device const uint *dtb_bits   [[buffer(1)]],
                               device const uint *a_bits     [[buffer(2)]],
                               device uint *g_out_bits       [[buffer(3)]],
                               device ulong *decay_out_bits  [[buffer(4)]],
                               constant GateDecayParams &p   [[buffer(5)]],
                               uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    uint gb = 0u; ulong db = 0UL;
    r2d_gate_decay_exact_corrected(alpha_bits[idx], dtb_bits[h], a_bits[h], gb, db);
    if ((gb & 0x7fffffffu) == 0u) gb = 0u;
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = db;
}

// 6. Wrong output indexing: reads the next head's dtb/a.
kernel void r2d_nc_wrong_index(device const uint *alpha_bits [[buffer(0)]],
                               device const uint *dtb_bits   [[buffer(1)]],
                               device const uint *a_bits     [[buffer(2)]],
                               device uint *g_out_bits       [[buffer(3)]],
                               device ulong *decay_out_bits  [[buffer(4)]],
                               constant GateDecayParams &p   [[buffer(5)]],
                               uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = (idx % p.n_v + 1u) % p.n_v;
    uint gb = 0u; ulong db = 0UL;
    r2d_gate_decay_exact_corrected(alpha_bits[idx], dtb_bits[h], a_bits[h], gb, db);
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = db;
}

// 7. Out-of-bounds write: writes one element past the declared count.
kernel void r2d_nc_oob_write(device const uint *alpha_bits [[buffer(0)]],
                             device const uint *dtb_bits   [[buffer(1)]],
                             device const uint *a_bits     [[buffer(2)]],
                             device uint *g_out_bits       [[buffer(3)]],
                             device ulong *decay_out_bits  [[buffer(4)]],
                             constant GateDecayParams &p   [[buffer(5)]],
                             uint idx [[thread_position_in_grid]]) {
    uint tot = p.B * p.n_v;
    if (idx >= tot) return;
    uint h = idx % p.n_v;
    uint gb = 0u; ulong db = 0UL;
    r2d_gate_decay_exact_corrected(alpha_bits[idx], dtb_bits[h], a_bits[h], gb, db);
    g_out_bits[idx] = gb;
    decay_out_bits[idx] = db;
    if (idx == tot - 1u) g_out_bits[tot] = 0xdeadbeefu;
}
