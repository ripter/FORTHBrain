#!/usr/bin/env python3
"""R003.F.4C.2 — independent model of the Gated DeltaNet numerical contract.

`incumbent`  bit-exact model of the incumbent native CPU operation
             `ssm_delta_f32_forth_neon` (src/arm64/generate-ssm.fs `emit-delta`):
             binary64 4-chain FMA reduction ordered `(a0+a2)+(a1+a3)+tail`,
             every binary32 store is a *double* rounding (binary64 op, then
             fcvtn), the binary32-rounded delta is re-read from the output
             array, the correction is a fused binary64 `m' + delta*k`, and the
             output scale is the correctly rounded binary64 `1/sqrt(s_k)`.

`fastpath`   model of the recovered Metal fast path (`ssm_delta_f32_exact`,
             `s_k == 128` branch) with the device arithmetic behaviour measured
             by `metal/probe_ftz.metal` (evidence/probe-ftz.log): f32 DAZ+FTZ,
             FMA contraction of `a*b + c`, no reassociation.  Guards are
             evaluated exactly as written, in device f32 arithmetic; every
             fast-accept / guard-reject decision is counted.

All values are f32 *bit patterns*; signed zeros are preserved.  NaN payloads
are not modelled (device behaviour is recorded by the probe / harness).

Fixture and results binary layouts match forth/qualify-delta-fixture.fs.
"""
from __future__ import annotations

import math
import struct
import warnings
from dataclasses import dataclass, field

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

F32 = np.float32
F32_SIGN = 0x80000000
F32_EXP = 0x7F800000
F32_MAN = 0x007FFFFF
TINY = 2.0 ** -126


def b2f(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def f2b(x) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def b2d(b: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", b & 0xFFFFFFFFFFFFFFFF))[0]


def d2b(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def sgn(x: float) -> bool:
    """True when x is negative (including -0)."""
    return struct.pack("<f", float(x))[3] & 0x80 != 0


def fma64(a: float, b: float, c: float) -> float:
    """IEEE-754 binary64 fused multiply-add (payloads not modelled)."""
    if (math.isnan(a) or math.isnan(b) or math.isnan(c)
            or math.isinf(a) or math.isinf(b) or math.isinf(c)):
        if math.isnan(a) or math.isnan(b) or math.isnan(c):
            return float("nan")
        if math.isinf(a) or math.isinf(b):
            p = math.copysign(math.inf, a) * (1 if b > 0 or
                                              (b == 0 and False) else -1)
            prod = (math.inf if (a > 0) == (b > 0) else -math.inf)
            if math.isinf(c) and (c > 0) != (prod > 0):
                return float("nan")
            return prod
        return c
    return math.fma(a, b, c)


def cast(x) -> float:
    """f64 value -> f32 value, correctly rounded (models fcvtn / float cast)."""
    return float(F32(float(x)))


# ------------------------------------------------------------ device model
class Device:
    ftz = True          # Apple GPU: DAZ + FTZ on f32
    contract = True     # FMA contraction of `a*b + c`

    @classmethod
    def _daz(cls, x):
        x = F32(x)
        if cls.ftz and x != 0 and abs(float(x)) < TINY:
            return F32(0.0)
        return x

    @classmethod
    def _fin(cls, v):
        if cls.ftz and v != 0 and abs(float(v)) < TINY:
            return F32(0.0)
        return v

    @classmethod
    def add(cls, a, b):
        return cls._fin(F32(cls._daz(a) + cls._daz(b)))

    @classmethod
    def sub(cls, a, b):
        return cls._fin(F32(cls._daz(a) - cls._daz(b)))

    @classmethod
    def mul(cls, a, b):
        return cls._fin(F32(cls._daz(a) * cls._daz(b)))

    @classmethod
    def fma(cls, a, b, c):
        a2, b2, c2 = cls._daz(a), cls._daz(b), cls._daz(c)
        v = F32(math.fma(float(a2), float(b2), float(c2)))
        return cls._fin(v)


def dd_quick_two_sum(a, b):
    s = Device.add(a, b)
    e = Device.sub(b, Device.sub(s, a))
    return (s, e)


def dd_two_sum(a, b):
    s = Device.add(a, b)
    bb = Device.sub(s, a)
    e = Device.add(Device.sub(a, Device.sub(s, bb)), Device.sub(b, bb))
    return (s, e)


def dd_two_prod(a, b):
    p = Device.mul(a, b)
    e = Device.fma(a, b, -p if p != 0 else F32(-0.0 if sgn(p) else 0.0))
    return (p, e)


def dd_add(a, b):
    s = dd_two_sum(a[0], b[0])
    t = dd_two_sum(a[1], b[1])
    s = (s[0], Device.add(s[1], t[0]))
    s = dd_quick_two_sum(s[0], s[1])
    s = (s[0], Device.add(s[1], t[1]))
    return dd_quick_two_sum(s[0], s[1])


def dd_mul_f32(a, b):
    p = Device.mul(a[0], b)
    e = Device.fma(a[0], b, -p if p != 0 else F32(-0.0 if sgn(p) else 0.0))
    if Device.contract:
        e = Device.fma(a[1], b, e)
    else:
        e = Device.add(e, Device.mul(a[1], b))
    return dd_quick_two_sum(p, e)


def dd_mul(a, b):
    p = dd_two_prod(a[0], b[0])
    c = Device.add(Device.mul(a[0], b[1]), Device.mul(a[1], b[0]))
    p = (p[0], Device.add(p[1], c))
    return dd_quick_two_sum(p[0], p[1])


# ---------------------------------------------------------------- incumbent
def neon4_reduce(m_bits, x_bits, sk: int) -> float:
    """binary64 4-chain FMA reduction, `(a0+a2)+(a1+a3)+tail`."""
    a0 = a1 = a2 = a3 = 0.0
    tail = 0.0
    c = 0
    while c + 3 < sk:
        a0 = fma64(b2f(m_bits[c]), b2f(x_bits[c]), a0)
        a1 = fma64(b2f(m_bits[c + 1]), b2f(x_bits[c + 1]), a1)
        a2 = fma64(b2f(m_bits[c + 2]), b2f(x_bits[c + 2]), a2)
        a3 = fma64(b2f(m_bits[c + 3]), b2f(x_bits[c + 3]), a3)
        c += 4
    while c < sk:
        tail = fma64(b2f(m_bits[c]), b2f(x_bits[c]), tail)
        c += 1
    return ((a0 + a2) + (a1 + a3)) + tail


def scale_f64(sk: int) -> float:
    return 1.0 / math.sqrt(float(sk))


def incumbent_token(state, qk, v, decay, beta, n_v, n_k, s_k, v_stride,
                    v_col_off, qk_stride, t):
    key_dim = n_k * s_k
    sc = scale_f64(s_k)
    outs = []
    for h in range(n_v):
        hk = h % n_k
        dec = b2d(decay[t * n_v + h])
        bet = b2f(beta[t * n_v + h])
        krow = [qk[t * qk_stride + key_dim + hk * s_k + c] for c in range(s_k)]
        qrow = [qk[t * qk_stride + hk * s_k + c] for c in range(s_k)]
        rows = [state[(h * s_k + r) * s_k:(h * s_k + r) * s_k + s_k]
                for r in range(s_k)]
        delta = []
        for r in range(s_k):
            row = rows[r]
            for c in range(s_k):
                row[c] = f2b(cast(b2f(row[c]) * dec))
            p = neon4_reduce(row, krow, s_k)
            vb = v[t * v_stride + v_col_off + h * s_k + r]
            delta.append(f2b(cast((b2f(vb) - p) * bet)))
        for r in range(s_k):
            row = rows[r]
            d = b2f(delta[r])
            for c in range(s_k):
                row[c] = f2b(cast(fma64(d, b2f(krow[c]), b2f(row[c]))))
            s = neon4_reduce(row, qrow, s_k)
            outs.append(f2b(cast(s * sc)))
        for r in range(s_k):
            base = (h * s_k + r) * s_k
            state[base:base + s_k] = rows[r]
    return outs


# --------------------------------------------------------------- fast path
NICE_LO, NICE_HI = 50, 204

# --- guard configuration -------------------------------------------------
# "recovered" reproduces the R003.F.4C.1 kernel exactly; "corrected" reproduces
# the R003.F.4C.2 kernel (absolute FTZ floor + minimal exponent + budget floor).
GUARD = "corrected"
FTZ_FLOOR = 0.0      # 2^-112 when corrected
MIN_HE = 25          # he > 24 in the recovered kernel; 27 when corrected
MIN_ERR = 0.0        # unconditional in the recovered kernel


def set_guard(mode: str):
    global GUARD, FTZ_FLOOR, MIN_HE, MIN_ERR
    GUARD = mode
    if mode == "corrected":
        FTZ_FLOOR = 2.0 ** -112
        MIN_HE = 27
        MIN_ERR = 1.0e-36
    else:
        FTZ_FLOOR = 0.0
        MIN_HE = 25
        MIN_ERR = 0.0


set_guard("corrected")


def nice(b: int, lo: int = NICE_LO, hi: int = NICE_HI) -> bool:
    # R003.F.4C.2: zeros excluded (signed-zero reduction-order dependence)
    e = (b >> 23) & 0xFF
    return lo <= e <= hi


def half_ulp(hb: int, lo) -> float:
    he = (hb >> 23) & 0xFF
    ulp = b2f((he - 23) << 23)
    if (hb & F32_MAN) == 0 and float(lo) < 0:
        return Device.mul(0.25, ulp)
    return Device.mul(0.5, ulp)


@dataclass
class Stats:
    decay_fast: int = 0
    decay_exact: int = 0
    delta_fast: int = 0
    delta_exact: int = 0
    corr_fast: int = 0
    corr_exact: int = 0
    out_fast: int = 0
    out_exact: int = 0
    reasons: dict = field(default_factory=dict)

    def why(self, k):
        self.reasons[k] = self.reasons.get(k, 0) + 1

    def as_dict(self):
        return dict(decay_fast=self.decay_fast, decay_exact=self.decay_exact,
                    delta_fast=self.delta_fast, delta_exact=self.delta_exact,
                    corr_fast=self.corr_fast, corr_exact=self.corr_exact,
                    out_fast=self.out_fast, out_exact=self.out_exact,
                    reasons=dict(self.reasons))


def _fin(v) -> float:
    return F32(v)


def fast_row_128(row, krow, qrow, vb, decb, betab, st: Stats,
                 lo=NICE_LO, hi=NICE_HI, scale_dd=None):
    sk = 128
    dec = b2d(decb)
    dec_nice = (math.isfinite(dec) and dec != 0.0
                and -60 <= math.frexp(dec)[1] - 1 <= 60)
    if dec_nice:
        hi_v = cast(dec)
        dec_dd = (F32(hi_v), F32(cast(dec - hi_v)))
    else:
        dec_dd = (F32(0.0), F32(0.0))

    md = list(row)
    for c in range(sk):
        mb = row[c]
        if dec_nice and (mb & 0x7FFFFFFF) == 0:
            md[c] = mb
            st.decay_fast += 1
            continue
        if dec_nice and nice(mb, lo, hi):
            p_dd = dd_mul_f32(dec_dd, b2f(mb))
            hb = f2b(p_dd[0])
            he = (hb >> 23) & 0xFF
            if MIN_HE <= he < 253 and np.isfinite(p_dd[0]) and np.isfinite(p_dd[1]):
                half = half_ulp(hb, p_dd[1])
                err = Device.add(Device.mul(abs(float(p_dd[0])), 1.0e-12),
                                 F32(FTZ_FLOOR))
                if err >= MIN_ERR and Device.sub(abs(float(p_dd[1])),
                                                 Device.sub(half, err)) < 0:
                    md[c] = hb
                    st.decay_fast += 1
                    continue
        md[c] = f2b(cast(b2f(mb) * dec))
        st.decay_exact += 1

    acc, abs_sum, bad = _dot(md, krow, lo, hi)
    if not nice(vb, lo, hi) or not nice(betab, lo, hi):
        bad = [1] * 32
    a0, s0 = _butterfly(acc, abs_sum)
    delta_b, ok = 0, 0
    if sum(bad) == 0 and float(a0[0]) != 0.0 and np.isfinite(a0[0]) \
       and np.isfinite(a0[1]) and np.isfinite(s0):
        vf, betf = b2f(vb), b2f(betab)
        diff = dd_add((F32(vf), F32(0.0)), (-a0[0], -a0[1]))
        dl = dd_mul_f32(diff, F32(betf))
        hb = f2b(dl[0])
        he = (hb >> 23) & 0xFF
        if dl[0] == 0 and Device.add(abs(vf), abs(float(s0))) == 0:
            delta_b, ok = hb, 1
        elif MIN_HE <= he < 253 and np.isfinite(dl[0]) and np.isfinite(dl[1]):
            err_dot = _err_dot(s0)
            inner = Device.add(err_dot, Device.mul(
                Device.add(abs(vf), abs(float(a0[0]))), 1.5e-14))
            err_del = Device.add(
                Device.add(Device.mul(inner, abs(betf)),
                           Device.mul(abs(float(dl[0])), 1.5e-14)),
                F32(FTZ_FLOOR))
            half = half_ulp(hb, dl[1])
            if err_del >= MIN_ERR and Device.sub(
                    abs(float(dl[1])), Device.sub(half, err_del)) < 0:
                delta_b, ok = hb, 1
    if ok:
        st.delta_fast += 1
    else:
        st.delta_exact += 1
        st.why("delta_guard")
        p = neon4_reduce(md, krow, sk)
        delta_b = f2b(cast((b2f(vb) - p) * b2f(betab)))

    del_nice = nice(delta_b, lo, hi)
    delf = b2f(delta_b)
    mn = [0] * sk
    for c in range(sk):
        if del_nice and nice(md[c], lo, hi) and nice(krow[c], lo, hi):
            dk = dd_two_prod(delf, b2f(krow[c]))
            res = dd_add((F32(b2f(md[c])), F32(0.0)), dk)
            hb = f2b(res[0])
            he = (hb >> 23) & 0xFF
            if res[0] == 0 and md[c] == 0 and (delta_b & 0x7FFFFFFF) == 0:
                mn[c] = hb
                st.corr_fast += 1
                continue
            if MIN_HE <= he < 253 and np.isfinite(res[0]) and np.isfinite(res[1]):
                err = Device.add(
                    Device.add(
                        Device.mul(Device.add(abs(b2f(md[c])), abs(float(dk[0]))),
                                   1.5e-14),
                        Device.mul(abs(float(res[0])), 1.5e-14)),
                    F32(FTZ_FLOOR))
                half = half_ulp(hb, res[1])
                if err >= MIN_ERR and Device.sub(
                        abs(float(res[1])), Device.sub(half, err)) < 0:
                    mn[c] = hb
                    st.corr_fast += 1
                    continue
        mn[c] = f2b(cast(fma64(delf, b2f(krow[c]), b2f(md[c]))))
        st.corr_exact += 1

    acc, abs_sum, bad = _dot(mn, qrow, lo, hi)
    a0, s0 = _butterfly(acc, abs_sum)
    out_b, ok = 0, 0
    if sum(bad) == 0 and float(a0[0]) != 0.0 and np.isfinite(a0[0]) \
       and np.isfinite(a0[1]) and np.isfinite(s0):
        o_dd = dd_mul(a0, scale_dd)
        hb = f2b(o_dd[0])
        he = (hb >> 23) & 0xFF
        if o_dd[0] == 0 and s0 == 0:
            out_b, ok = hb, 1
        elif MIN_HE <= he < 253 and np.isfinite(o_dd[0]) and np.isfinite(o_dd[1]):
            err_dot = _err_dot(s0)
            err_o = Device.add(
                Device.add(Device.mul(err_dot, abs(float(scale_dd[0]))),
                           Device.mul(abs(float(o_dd[0])), 1.5e-14)),
                F32(FTZ_FLOOR))
            half = half_ulp(hb, o_dd[1])
            if err_o >= MIN_ERR and Device.sub(
                    abs(float(o_dd[1])), Device.sub(half, err_o)) < 0:
                out_b, ok = hb, 1
    if ok:
        st.out_fast += 1
    else:
        st.out_exact += 1
        st.why("out_guard")
        s = neon4_reduce(mn, qrow, sk)
        out_b = f2b(cast(s * scale_f64(128)))
    return out_b, mn, delta_b


def _err_dot(abs_sum):
    c = Device.add(Device.mul(4.0 * 12.0 * 3.5527137e-15, 1.0),
                   Device.mul(1.05 * 128 * 1.1102230e-16, 1.0))
    return Device.add(Device.mul(Device.mul(c, abs(float(abs_sum))), 2.0),
                      F32(FTZ_FLOOR))


def _dot(m_bits, x_bits, lo, hi):
    acc = [(F32(0.0), F32(0.0))] * 32
    abs_sum = [F32(0.0)] * 32
    bad = [0] * 32
    for l in range(32):
        a = (F32(0.0), F32(0.0))
        s = F32(0.0)
        b = 0
        for r in range(4):
            c = l + 32 * r
            if not nice(m_bits[c], lo, hi) or not nice(x_bits[c], lo, hi):
                b = 1
            else:
                pr = dd_two_prod(b2f(m_bits[c]), b2f(x_bits[c]))
                a = dd_add(a, pr)
                s = Device.add(s, abs(float(pr[0])))
        acc[l], abs_sum[l], bad[l] = a, s, b
    return acc, abs_sum, bad


def _butterfly(acc, abs_sum):
    for off in (16, 8, 4, 2, 1):
        old_a, old_s = list(acc), list(abs_sum)
        for l in range(32):
            if l + off < 32:
                acc[l] = dd_add(old_a[l], old_a[l + off])
                abs_sum[l] = Device.add(old_s[l], old_s[l + off])
    return acc[0], abs_sum[0]


def scale_dd_128():
    sc = scale_f64(128)
    hi_v = cast(sc)
    return (F32(hi_v), F32(cast(sc - hi_v)))


def fast_token(state, qk, v, decay, beta, n_v, n_k, s_k, v_stride,
               v_col_off, qk_stride, t, st: Stats, lo=NICE_LO, hi=NICE_HI,
               scale_dd=None):
    key_dim = n_k * s_k
    outs = []
    if scale_dd is None:
        scale_dd = scale_dd_128()
    for h in range(n_v):
        hk = h % n_k
        krow = [qk[t * qk_stride + key_dim + hk * s_k + c] for c in range(s_k)]
        qrow = [qk[t * qk_stride + hk * s_k + c] for c in range(s_k)]
        for r in range(s_k):
            base = (h * s_k + r) * s_k
            out_b, mn, _ = fast_row_128(
                state[base:base + s_k], krow, qrow,
                v[t * v_stride + v_col_off + h * s_k + r],
                decay[t * n_v + h], beta[t * n_v + h], st, lo, hi, scale_dd)
            state[base:base + s_k] = mn
            outs.append(out_b)
    return outs


# ------------------------------------------------------------------ fixture
MAGIC = 0x32433446


def write_fixture(path, B, n_v, n_k, s_k, v_stride, v_col_off, qk_stride,
                  qk, v, decay, beta, state):
    with open(path, "wb") as f:
        f.write(struct.pack("<8I", MAGIC, B, n_v, n_k, s_k, v_stride,
                            v_col_off, qk_stride))
        f.write(struct.pack(f"<{len(qk)}I", *qk))
        f.write(struct.pack(f"<{len(v)}I", *v))
        f.write(struct.pack(f"<{len(decay)}Q", *decay))
        f.write(struct.pack(f"<{len(beta)}I", *beta))
        f.write(struct.pack(f"<{len(state)}I", *state))


def read_fixture(path):
    raw = open(path, "rb").read()
    magic, B, n_v, n_k, s_k, vs, vco, qs = struct.unpack("<8I", raw[:32])
    assert magic == MAGIC, hex(magic)
    off = 32
    n = B * qs
    qk = list(struct.unpack(f"<{n}I", raw[off:off + 4 * n])); off += 4 * n
    n = B * vs
    v = list(struct.unpack(f"<{n}I", raw[off:off + 4 * n])); off += 4 * n
    n = B * n_v
    decay = list(struct.unpack(f"<{n}Q", raw[off:off + 8 * n])); off += 8 * n
    beta = list(struct.unpack(f"<{n}I", raw[off:off + 4 * n])); off += 4 * n
    n = n_v * s_k * s_k
    state = list(struct.unpack(f"<{n}I", raw[off:off + 4 * n]))
    return dict(B=B, n_v=n_v, n_k=n_k, s_k=s_k, v_stride=vs, v_col_off=vco,
                qk_stride=qs, qk=qk, v=v, decay=decay, beta=beta, state=state)


def read_results(path):
    raw = open(path, "rb").read()
    magic, B, n_v, n_k, s_k = struct.unpack("<5I", raw[:20])
    assert magic == MAGIC, hex(magic)
    off = 20
    no = B * n_v * s_k
    ns = n_v * s_k * s_k
    o = []
    for _ in range(2):
        o.append(list(struct.unpack(f"<{no}I", raw[off:off + 4 * no])))
        off += 4 * no
        o.append(list(struct.unpack(f"<{ns}I", raw[off:off + 4 * ns])))
        off += 4 * ns
    return dict(B=B, n_v=n_v, n_k=n_k, s_k=s_k, out_gpu=o[0], st_gpu=o[1],
                out_cpu=o[2], st_cpu=o[3])


def diff(a, b):
    return [i for i in range(len(a)) if a[i] != b[i]]


def run_models(fx, lo=NICE_LO, hi=NICE_HI, device_ftz=True, guard="corrected"):
    B, n_v, n_k, s_k = fx["B"], fx["n_v"], fx["n_k"], fx["s_k"]
    Device.ftz = device_ftz
    set_guard(guard)
    out_cpu, st_cpu = [], list(fx["state"])
    for t in range(B):
        out_cpu += incumbent_token(st_cpu, fx["qk"], fx["v"], fx["decay"],
                                   fx["beta"], n_v, n_k, s_k, fx["v_stride"],
                                   fx["v_col_off"], fx["qk_stride"], t)
    st = Stats()
    out_fa, st_fa = [], list(fx["state"])
    scale_dd = scale_dd_128()
    if s_k == 128:
        for t in range(B):
            out_fa += fast_token(st_fa, fx["qk"], fx["v"], fx["decay"],
                                 fx["beta"], n_v, n_k, s_k, fx["v_stride"],
                                 fx["v_col_off"], fx["qk_stride"], t, st,
                                 lo, hi, scale_dd)
    return dict(out_cpu=out_cpu, st_cpu=st_cpu, out_fa=out_fa, st_fa=st_fa,
                stats=st.as_dict())
