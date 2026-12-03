"""Experiment 009HR.2 independent numerical references.

This module is verification-only. It deliberately spells out the documented
accumulation and rounding order instead of relying on NumPy reductions whose
order is implementation-defined.

Corrected relative to the 009F/009H.1 references:

* convolution accumulates in binary64 and evaluates SiLU from the binary64
  accumulator, rounding once to binary32 (the portable FORTHBrain contract);
  it does not round the raw accumulator to FP32 before the exponential.
* Q8_0 emulation stores ``d`` as binary16 exactly as GGML does, uses the
  binary32 ``d`` for ``1/d`` during quantization, and uses the stored binary16
  ``d`` for dequantization.
* DeltaNet follows the documented decay -> prediction -> correction -> output
  order, rounds every state/output store to binary32, and maps value head
  ``h`` to key head ``h % n_k``.
"""
from __future__ import annotations

import math

import numpy as np


def f32(x) -> np.float32:
    return np.float32(x)


def metrics(got: np.ndarray, ref: np.ndarray) -> dict:
    """Numerical and byte-level comparison kept separate."""
    got = np.asarray(got)
    ref = np.asarray(ref)
    a = got.astype(np.float64).ravel()
    b = ref.astype(np.float64).ravel()
    if a.size != b.size:
        raise ValueError(f"size mismatch {a.size} != {b.size}")
    diff = np.abs(a - b)
    max_abs = float(diff.max()) if diff.size else 0.0
    ref_scale = float(np.abs(b).max()) if b.size else 0.0
    got_scale = float(np.abs(a).max()) if a.size else 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denom) if denom else 1.0
    rms = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
    # Byte identity is only meaningful for same-dtype arrays. Compare the raw
    # IEEE bytes of the values as stored (little-endian F32 unless told otherwise).
    same_dtype = got.dtype == ref.dtype
    byte_equal = int(np.count_nonzero(got.view(np.uint8) != ref.view(np.uint8))) if same_dtype else None
    return {
        "elements": int(a.size),
        "max_abs": max_abs,
        "max_rel": max_abs / ref_scale if ref_scale else 0.0,
        "max_rel_got_scale": max_abs / got_scale if got_scale else 0.0,
        "rms": rms,
        "cosine": cosine,
        "ref_max_abs": ref_scale,
        "nonzero_diff_elements": int(np.count_nonzero(a != b)),
        "byte_diff_elements": byte_equal,
        "bit_identical": bool(byte_equal == 0) if byte_equal is not None else None,
    }


def conv_step(hist: np.ndarray, x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One causal depthwise convolution + SiLU step.

    hist : F32 [conv_dim, kernel-1], oldest first
    x    : F32 [conv_dim]
    w    : F32 [conv_dim, kernel], tap t applies to window[t]
    """
    hist = np.asarray(hist, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    cd, nh = hist.shape
    kk = nh + 1
    if w.shape != (cd, kk):
        raise ValueError(f"weight shape {w.shape} != {(cd, kk)}")
    out = np.empty(cd, dtype=np.float32)
    for ch in range(cd):
        acc = np.float64(0.0)
        for tap in range(nh):
            acc += np.float64(hist[ch, tap]) * np.float64(w[ch, tap])
        acc += np.float64(x[ch]) * np.float64(w[ch, nh])
        # SiLU from the binary64 accumulator; one binary32 store.
        out[ch] = np.float32(acc / (np.float64(1.0) + np.exp(-acc)))
    new_hist = np.empty_like(hist)
    if nh:
        new_hist[:, :-1] = hist[:, 1:]
        new_hist[:, -1] = x
    return out, new_hist


def conv_sequence(hist0, xs, w):
    hist = np.array(hist0, dtype=np.float32, copy=True)
    outs = []
    hists = [hist.copy()]
    for x in np.asarray(xs, dtype=np.float32):
        out, hist = conv_step(hist, x, w)
        outs.append(out)
        hists.append(hist.copy())
    return np.asarray(outs, dtype=np.float32), np.asarray(hists, dtype=np.float32)


def delta_step(state, q, k, v, decay, beta):
    """One Gated DeltaNet update in the pinned transposed layout.

    state : F32 [n_v, s_k, s_k], state[h][i][j] = S[i][j]
    q, k  : F32 [n_k, s_k]
    v     : F32 [n_v, s_k]
    decay : F64 [n_v] = exp(g)
    beta  : F32 [n_v]
    """
    state = np.array(state, dtype=np.float32, copy=True)
    q = np.asarray(q, dtype=np.float32)
    k = np.asarray(k, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    decay = np.asarray(decay, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float32)
    nv, sk, sk2 = state.shape
    if sk != sk2:
        raise ValueError("state must be square per value head")
    nk = q.shape[0]
    out = np.zeros((nv, sk), dtype=np.float32)
    scale = np.float64(1.0) / np.sqrt(np.float64(sk))
    for h in range(nv):
        hk = h % nk
        # decay, one binary32 store per element
        for i in range(sk):
            for j in range(sk):
                state[h, i, j] = np.float32(np.float64(state[h, i, j]) * decay[h])
        # prediction / delta, binary64 reduction
        delta = np.empty(sk, dtype=np.float64)
        for i in range(sk):
            acc = np.float64(0.0)
            for j in range(sk):
                acc += np.float64(state[h, i, j]) * np.float64(k[hk, j])
            delta[i] = np.float64(np.float32((np.float64(v[h, i]) - acc)
                                              * np.float64(beta[h])))
        # correction, one binary32 store per element
        for i in range(sk):
            for j in range(sk):
                state[h, i, j] = np.float32(np.float64(state[h, i, j])
                                            + delta[i] * np.float64(k[hk, j]))
        # output, binary64 reduction then one binary32 store
        for i in range(sk):
            acc = np.float64(0.0)
            for j in range(sk):
                acc += np.float64(state[h, i, j]) * np.float64(q[hk, j])
            out[h, i] = np.float32(acc * scale)
    return out, state


def delta_sequence(state0, qs, ks, vs, decays, betas):
    state = np.array(state0, dtype=np.float32, copy=True)
    outs = []
    states = [state.copy()]
    for t in range(len(qs)):
        out, state = delta_step(state, qs[t], ks[t], vs[t], decays[t], betas[t])
        outs.append(out)
        states.append(state.copy())
    return np.asarray(outs, dtype=np.float32), np.asarray(states, dtype=np.float32)


def rms_norm_portable(x, w, eps=1e-6):
    """Default portable contract: binary64 reduction, one F32 store."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    acc = np.float64(0.0)
    for v in x:
        acc += np.float64(v) * np.float64(v)
    scale = np.float64(1.0) / np.sqrt(acc / np.float64(x.size) + np.float64(eps))
    return np.asarray([np.float32(np.float64(v) * scale * np.float64(w[i]))
                       for i, v in enumerate(x)], dtype=np.float32)


def rms_norm_ggml_two_node(x, w, eps=1e-6):
    """GGML graph: RMS_NORM stores x*scale as F32, MUL then rounds again."""
    x = np.asarray(x, dtype=np.float32)
    w = np.asarray(w, dtype=np.float32)
    acc = np.float64(0.0)
    for v in x:
        acc += np.float64(v) * np.float64(v)
    scale = np.float64(1.0) / np.sqrt(acc / np.float64(x.size) + np.float64(eps))
    mid = np.asarray([np.float32(np.float64(v) * scale) for v in x], dtype=np.float32)
    return np.asarray([np.float32(np.float64(mid[i]) * np.float64(w[i]))
                       for i in range(x.size)], dtype=np.float32)


def quantize_q8_0(x, *, ties: str = "even") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GGML Q8_0 quantizer emulation.

    Returns (dequantized_f32, stored_f16_scale_bits, int8_quants).
    ``ties='even'`` matches the ARM64 NEON quantizer; ``ties='away'`` matches
    the scalar reference's ``roundf`` and is provided only for comparison.
    """
    x = np.asarray(x, dtype=np.float32).ravel()
    if x.size % 32:
        raise ValueError("Q8_0 requires a multiple of 32 elements")
    blocks = x.reshape(-1, 32)
    deq = np.empty_like(blocks)
    scales = np.empty(blocks.shape[0], dtype=np.float16)
    quants = np.empty(blocks.shape, dtype=np.int8)
    for b, xb in enumerate(blocks):
        amax = np.float32(0.0)
        for v in xb:
            av = np.float32(abs(v))
            if av > amax:
                amax = av
        d = np.float32(amax / np.float32(127.0))
        ident = np.float32(1.0 / d) if d != 0 else np.float32(0.0)
        scaled = xb * ident
        if ties == "even":
            q = np.rint(scaled)
        elif ties == "away":
            q = np.floor(np.abs(scaled) + np.float32(0.5)) * np.sign(scaled)
        else:
            raise ValueError(ties)
        q = np.clip(q, -127, 127).astype(np.int8)
        dh = np.float16(d)
        scales[b] = dh
        quants[b] = q
        deq[b] = q.astype(np.float32) * np.float32(dh)
    return deq.ravel(), scales, quants.ravel()


def head_map(h: int, n_k: int) -> int:
    return h % n_k
