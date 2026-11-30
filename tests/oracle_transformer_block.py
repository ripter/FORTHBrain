"""Independent Python/NumPy reference for SmolLM2-135M Llama transformer block.

Implements TWO independent reference paths directly from raw GGUF file bytes
(never invoking FORTHBrain or GGML kernels):
  1. Execution-matched quantized reference:
       - Dynamically quantizes FP32 activations to Q8_0 (before Q4_0 GEMV) and
         Q8_1 (before Q4_1 GEMV) matching GGML's reference rounding rules.
       - Computes exact integer block dot products + binary64 scaling & math.fsum.
       - Computes RMSNorm, Llama NORM RoPE, causal GQA attention, SwiGLU, residuals
         in binary64 (returning FP32 checkpoints to match stored FP32 tensors).
  2. Fully dequantized FP64 reference:
       - Dequantizes Q4_0 / Q4_1 weights directly to binary64 and computes the
         transformer block without activation quantization (for separating
         activation-quantization error from implementation error).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tests.gguf_ref import GgufFileInfo, parse_gguf_independent
from tests.oracle_q4_0_q8_0 import Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK4_0

Q4_1_BLOCK_BYTES = 20  # 2B fp16 d + 2B fp16 m + 16B nibbles
Q8_1_BLOCK_BYTES = 36  # 2B fp16 d + 2B fp16 s + 32B int8 qs


def round_half_away_from_zero(x: np.ndarray) -> np.ndarray:
    """Match C99 roundf / quantize_row_q8_*_ref (round half away from zero)."""
    return np.where(x >= 0.0, np.floor(x + 0.5), np.ceil(x - 0.5))


def quantize_f32_to_q8_0_py(x_f32: np.ndarray, round_mode: str = "even") -> bytes:
    """Independent Python reference for GGML Q8_0 quantization.
    round_mode='even' matches ARM64 NEON quantize_row_q8_0 (vcvtnq_s32_f32) and Gforth fround;
    round_mode='away' matches scalar quantize_row_q8_0_ref (roundf).
    """
    x = np.asarray(x_f32, dtype=np.float32)
    n = len(x)
    assert n % 32 == 0
    nb = n // 32
    blocks = x.reshape(nb, 32)
    amax = np.max(np.abs(blocks), axis=1).astype(np.float32)
    d = (amax / np.float32(127.0)).astype(np.float32)
    inv_d = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=(d != 0.0))
    d_f16 = d.astype("<f2")
    scaled = (blocks * inv_d[:, None]).astype(np.float32)
    rnd = np.rint(scaled) if round_mode == "even" else round_half_away_from_zero(scaled)
    qs = np.clip(rnd, -127, 127).astype(np.int8)

    out = np.empty((nb, Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def quantize_f32_to_q8_1_py(x_f32: np.ndarray, round_mode: str = "even") -> bytes:
    """Independent Python reference for GGML Q8_1 quantization."""
    x = np.asarray(x_f32, dtype=np.float32)
    n = len(x)
    assert n % 32 == 0
    nb = n // 32
    blocks = x.reshape(nb, 32)
    amax = np.max(np.abs(blocks), axis=1).astype(np.float32)
    d = (amax / np.float32(127.0)).astype(np.float32)
    inv_d = np.divide(np.float32(1.0), d, out=np.zeros_like(d), where=(d != 0.0))
    d_f16 = d.astype("<f2")
    scaled = (blocks * inv_d[:, None]).astype(np.float32)
    rnd = np.rint(scaled) if round_mode == "even" else round_half_away_from_zero(scaled)
    qs = np.clip(rnd, -127, 127).astype(np.int8)
    qsum = np.sum(qs.astype(np.int32), axis=1).astype(np.float32)
    s_f16 = (qsum * d).astype("<f2")

    out = np.empty((nb, Q8_1_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:4] = s_f16.view(np.uint8).reshape(nb, 2)
    out[:, 4:] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0_py(q8_bytes: bytes, n: int) -> np.ndarray:
    """Decode Q8_0 bytes into binary64 array of length n."""
    nb = n // 32
    b = np.frombuffer(q8_bytes, dtype=np.uint8).reshape(nb, Q8_0_BLOCK_BYTES)
    d = np.frombuffer(np.ascontiguousarray(b[:, :2]), dtype="<f2").astype(np.float64)[:, None]
    qs = b[:, 2:].view(np.int8).astype(np.float64)
    return (qs * d).reshape(n)


def dequantize_q4_0_matrix_py(w_bytes: bytes, M: int, K: int) -> np.ndarray:
    """Decode M x K Q4_0 weight matrix to binary64."""
    nb = K // 32
    b = np.frombuffer(w_bytes, dtype=np.uint8).reshape(M, nb, Q4_0_BLOCK_BYTES)
    d = np.frombuffer(np.ascontiguousarray(b[:, :, :2]), dtype="<f2").reshape(M, nb, 1).astype(np.float64)
    qs = b[:, :, 2:]
    lo = ((qs & 0x0F).astype(np.int32) - 8).astype(np.float64) * d
    hi = ((qs >> 4).astype(np.int32) - 8).astype(np.float64) * d
    return np.concatenate([lo, hi], axis=2).reshape(M, K)


def dequantize_q4_1_matrix_py(w_bytes: bytes, M: int, K: int) -> np.ndarray:
    """Decode M x K Q4_1 weight matrix (q * d + m, unsigned nibble 0..15) to binary64."""
    nb = K // 32
    b = np.frombuffer(w_bytes, dtype=np.uint8).reshape(M, nb, Q4_1_BLOCK_BYTES)
    d = np.frombuffer(np.ascontiguousarray(b[:, :, 0:2]), dtype="<f2").reshape(M, nb, 1).astype(np.float64)
    m = np.frombuffer(np.ascontiguousarray(b[:, :, 2:4]), dtype="<f2").reshape(M, nb, 1).astype(np.float64)
    qs = b[:, :, 4:]
    lo = (qs & 0x0F).astype(np.float64) * d + m
    hi = (qs >> 4).astype(np.float64) * d + m
    return np.concatenate([lo, hi], axis=2).reshape(M, K)


def gemv_q4_0_q8_0_exact_py(w_bytes: bytes, x_q8_bytes: bytes, M: int, K: int) -> np.ndarray:
    nb = K // 32
    wb = np.frombuffer(w_bytes, dtype=np.uint8).reshape(M, nb, Q4_0_BLOCK_BYTES)
    xb = np.frombuffer(x_q8_bytes, dtype=np.uint8).reshape(nb, Q8_0_BLOCK_BYTES)
    dw = np.frombuffer(np.ascontiguousarray(wb[:, :, :2]), dtype="<f2").reshape(M, nb).astype(np.float64)
    dx = np.frombuffer(np.ascontiguousarray(xb[:, :2]), dtype="<f2").astype(np.float64)
    qwl = (wb[:, :, 2:] & 0x0F).astype(np.int32) - 8
    qwh = (wb[:, :, 2:] >> 4).astype(np.int32) - 8
    qxa = xb[:, 2:].view(np.int8).astype(np.int32)
    sumi = np.sum(qwl * qxa[None, :, :16], axis=2, dtype=np.int64) + np.sum(qwh * qxa[None, :, 16:], axis=2, dtype=np.int64)
    terms = sumi.astype(np.float64) * (dw * dx[None, :])
    return np.array([math.fsum(row) for row in terms.tolist()], dtype=np.float64)


def gemv_q4_1_q8_1_exact_py(w_bytes: bytes, x_q8_1_bytes: bytes, M: int, K: int) -> np.ndarray:
    nb = K // 32
    wb = np.frombuffer(w_bytes, dtype=np.uint8).reshape(M, nb, Q4_1_BLOCK_BYTES)
    xb = np.frombuffer(x_q8_1_bytes, dtype=np.uint8).reshape(nb, Q8_1_BLOCK_BYTES)
    dw = np.frombuffer(np.ascontiguousarray(wb[:, :, 0:2]), dtype="<f2").reshape(M, nb).astype(np.float64)
    mw = np.frombuffer(np.ascontiguousarray(wb[:, :, 2:4]), dtype="<f2").reshape(M, nb).astype(np.float64)
    dx = np.frombuffer(np.ascontiguousarray(xb[:, 0:2]), dtype="<f2").astype(np.float64)
    sx = np.frombuffer(np.ascontiguousarray(xb[:, 2:4]), dtype="<f2").astype(np.float64)
    qwl = (wb[:, :, 4:] & 0x0F).astype(np.int32)
    qwh = (wb[:, :, 4:] >> 4).astype(np.int32)
    qxa = xb[:, 4:].view(np.int8).astype(np.int32)
    sumi = np.sum(qwl * qxa[None, :, :16], axis=2, dtype=np.int64) + np.sum(qwh * qxa[None, :, 16:], axis=2, dtype=np.int64)
    terms = sumi.astype(np.float64) * (dw * dx[None, :]) + (mw * sx[None, :])
    return np.array([math.fsum(row) for row in terms.tolist()], dtype=np.float64)


def rms_norm_py(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """x: (seq, d), w: (d,) -> (seq, d) binary64."""
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    mean_sq = np.mean(x64 * x64, axis=-1, keepdims=True)
    scale = 1.0 / np.sqrt(mean_sq + float(eps))
    return x64 * scale * w64[None, :]


def rope_norm_py(vec: np.ndarray, n_head: int, head_dim: int, positions: List[int], freq_base: float) -> np.ndarray:
    """Llama LLAMA_ROPE_TYPE_NORM: consecutive pairs (2i, 2i+1)."""
    seq = vec.shape[0]
    out = vec.astype(np.float64).reshape(seq, n_head, head_dim).copy()
    half = head_dim // 2
    idx = np.arange(half, dtype=np.float64)
    freqs = freq_base ** (-2.0 * idx / float(head_dim))
    for t, pos in enumerate(positions):
        theta = float(pos) * freqs
        c = np.cos(theta)[None, :]
        s = np.sin(theta)[None, :]
        x0 = out[t, :, 0::2].copy()
        x1 = out[t, :, 1::2].copy()
        out[t, :, 0::2] = x0 * c - x1 * s
        out[t, :, 1::2] = x0 * s + x1 * c
    return out.reshape(seq, n_head * head_dim)


def softmax_py(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    m = np.max(x64, axis=-1, keepdims=True)
    e = np.exp(x64 - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def silu_mul_py(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g64 = gate.astype(np.float64)
    u64 = up.astype(np.float64)
    return (g64 / (1.0 + np.exp(-g64))) * u64


def load_block_tensors(model_path: Path, blk_idx: int) -> Tuple[GgufFileInfo, Dict[str, Tuple[int, List[int], bytes]]]:
    info = parse_gguf_independent(model_path)
    tmap = {t.name: t for t in info.tensors}
    prefix = f"blk.{blk_idx}."
    names = [
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    ]
    loaded = {}
    with model_path.open("rb") as f:
        for nm in names:
            ti = tmap[prefix + nm]
            f.seek(ti.file_offset)
            loaded[nm] = (ti.ggml_type, ti.dims, f.read(ti.nbytes))
    return info, loaded


def load_token_embeddings(model_path: Path, token_ids: List[int]) -> np.ndarray:
    """Independently decode real token embeddings from token_embd.weight (Q8_0) -> (seq, d_model) FP32."""
    info = parse_gguf_independent(model_path)
    ti = {t.name: t for t in info.tensors}["token_embd.weight"]
    d_model = ti.dims[0]
    row_bytes = (d_model // 32) * Q8_0_BLOCK_BYTES
    out = np.empty((len(token_ids), d_model), dtype=np.float32)
    with model_path.open("rb") as f:
        for i, tid in enumerate(token_ids):
            f.seek(ti.file_offset + tid * row_bytes)
            out[i] = dequantize_q8_0_py(f.read(row_bytes), d_model).astype(np.float32)
    return out


def run_block_reference(
    model_path: Path,
    blk_idx: int,
    hidden_in: np.ndarray,
    positions: List[int],
    quantized_activations: bool = True,
) -> Dict[str, np.ndarray]:
    """Run one complete Llama transformer block on real GGUF weights, returning all intermediate activations."""
    info, tensors = load_block_tensors(model_path, blk_idx)
    d_model = int(info.kv["llama.embedding_length"][1])
    d_ff = int(info.kv["llama.feed_forward_length"][1])
    n_head = int(info.kv["llama.attention.head_count"][1])
    n_head_kv = int(info.kv["llama.attention.head_count_kv"][1])
    head_dim = int(info.kv["llama.rope.dimension_count"][1])
    freq_base = float(info.kv["llama.rope.freq_base"][1])
    eps = float(info.kv["llama.attention.layer_norm_rms_epsilon"][1])

    seq = hidden_in.shape[0]
    assert hidden_in.shape == (seq, d_model) and len(positions) == seq

    def proj(x_seq_f32: np.ndarray, w_name: str) -> np.ndarray:
        wtype, dims, wbytes = tensors[w_name]
        K, M = dims[0], dims[1]
        out = np.empty((seq, M), dtype=np.float64)
        if quantized_activations:
            for t in range(seq):
                if wtype == 2:  # Q4_0 x Q8_0
                    xq8 = quantize_f32_to_q8_0_py(x_seq_f32[t])
                    out[t] = gemv_q4_0_q8_0_exact_py(wbytes, xq8, M, K)
                elif wtype == 3:  # Q4_1 x Q8_1
                    xq81 = quantize_f32_to_q8_1_py(x_seq_f32[t])
                    out[t] = gemv_q4_1_q8_1_exact_py(wbytes, xq81, M, K)
                else:
                    raise ValueError(f"Unsupported weight type {wtype} for {w_name}")
        else:
            W64 = dequantize_q4_0_matrix_py(wbytes, M, K) if wtype == 2 else dequantize_q4_1_matrix_py(wbytes, M, K)
            out = x_seq_f32.astype(np.float64) @ W64.T
        return out

    w_anorm = np.frombuffer(tensors["attn_norm.weight"][2], dtype="<f4")
    w_fnorm = np.frombuffer(tensors["ffn_norm.weight"][2], dtype="<f4")

    inp = hidden_in.astype(np.float32)
    attn_norm = rms_norm_py(inp, w_anorm, eps).astype(np.float32)

    q_proj = proj(attn_norm, "attn_q.weight").astype(np.float32)
    k_proj = proj(attn_norm, "attn_k.weight").astype(np.float32)
    v_proj = proj(attn_norm, "attn_v.weight").astype(np.float32)

    q_rope = rope_norm_py(q_proj, n_head, head_dim, positions, freq_base).astype(np.float32)
    k_rope = rope_norm_py(k_proj, n_head_kv, head_dim, positions, freq_base).astype(np.float32)

    # Causal GQA self-attention (n_head=9, n_head_kv=3 -> group=3)
    q_h = q_rope.astype(np.float64).reshape(seq, n_head, head_dim)
    k_h = k_rope.astype(np.float64).reshape(seq, n_head_kv, head_dim)
    v_h = v_proj.astype(np.float64).reshape(seq, n_head_kv, head_dim)
    group = n_head // n_head_kv
    scale = 1.0 / math.sqrt(float(head_dim))

    attn_scores = np.full((n_head, seq, seq), -np.inf, dtype=np.float64)
    attn_probs = np.zeros((n_head, seq, seq), dtype=np.float64)
    attn_ctx = np.zeros((seq, n_head, head_dim), dtype=np.float64)

    for h in range(n_head):
        h_kv = h // group
        for t in range(seq):
            sc = np.array([float(np.dot(q_h[t, h], k_h[s, h_kv])) * scale for s in range(t + 1)], dtype=np.float64)
            attn_scores[h, t, : t + 1] = sc
            pr = softmax_py(sc)
            attn_probs[h, t, : t + 1] = pr
            attn_ctx[t, h] = pr @ v_h[: t + 1, h_kv]

    attn_ctx_f32 = attn_ctx.reshape(seq, d_model).astype(np.float32)
    attn_out = proj(attn_ctx_f32, "attn_output.weight").astype(np.float32)
    ffn_inp = (inp.astype(np.float64) + attn_out.astype(np.float64)).astype(np.float32)

    ffn_norm = rms_norm_py(ffn_inp, w_fnorm, eps).astype(np.float32)
    ffn_gate = proj(ffn_norm, "ffn_gate.weight").astype(np.float32)
    ffn_up = proj(ffn_norm, "ffn_up.weight").astype(np.float32)
    ffn_mid = silu_mul_py(ffn_gate, ffn_up).astype(np.float32)
    ffn_down = proj(ffn_mid, "ffn_down.weight").astype(np.float32)
    block_out = (ffn_inp.astype(np.float64) + ffn_down.astype(np.float64)).astype(np.float32)

    return {
        "inp": inp,
        "attn_norm": attn_norm,
        "q_proj": q_proj,
        "k_proj": k_proj,
        "v_proj": v_proj,
        "q_rope": q_rope,
        "k_rope": k_rope,
        "attn_scores": attn_scores.astype(np.float32),
        "attn_probs": attn_probs.astype(np.float32),
        "attn_ctx": attn_ctx_f32,
        "attn_out": attn_out,
        "ffn_inp": ffn_inp,
        "ffn_norm": ffn_norm,
        "ffn_gate": ffn_gate,
        "ffn_up": ffn_up,
        "ffn_mid": ffn_mid,
        "ffn_down": ffn_down,
        "block_out": block_out,
    }
