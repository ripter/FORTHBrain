"""Independent Python/NumPy complete-model reference for SmolLM2-135M-Instruct-Q4_0.gguf.

Reads raw quantized tensors directly from the GGUF file (zero Forth or GGML dependency)
and executes:
  token IDs -> Q8_0 embedding decode -> 30 Llama transformer blocks (Q4_0 / Q4_1)
            -> final RMSNorm (output_norm.weight)
            -> tied Q8_0 x Q8_0 vocabulary output projection (token_embd.weight) -> FP32 logits

Supports:
  - Execution-matched quantized reference (`quantized_activations=True`)
  - Fully dequantized FP64 reference (`quantized_activations=False`)
  - Mode A (single-block from caller-provided hidden input) & Mode B (full chained execution)
  - Optional FP32-rounded RMSNorm diagnostic mode to isolate 1-ULP RMSNorm quantization-tie flips
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from tests.gguf_ref import GgufFileInfo, parse_gguf_independent
from tests.oracle_q4_0_q8_0 import Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES
from tests.oracle_transformer_block import (
    Q4_1_BLOCK_BYTES,
    Q8_1_BLOCK_BYTES,
    dequantize_q4_0_matrix_py,
    dequantize_q4_1_matrix_py,
    dequantize_q8_0_py,
    quantize_f32_to_q8_0_py,
    quantize_f32_to_q8_1_py,
    rms_norm_py,
    rope_norm_py,
    silu_mul_py,
    softmax_py,
)


def gemv_q4_0_q8_0_vec_py(w_bytes: bytes, x_q8_bytes: bytes, M: int, K: int) -> np.ndarray:
    """Fast vectorized exact Q4_0 x Q8_0 GEMV in float64 (matches block-sum semantics)."""
    nb = K // 32
    wb = np.frombuffer(w_bytes, dtype=np.uint8).reshape(M, nb, Q4_0_BLOCK_BYTES)
    xb = np.frombuffer(x_q8_bytes, dtype=np.uint8).reshape(nb, Q8_0_BLOCK_BYTES)
    dw = np.frombuffer(np.ascontiguousarray(wb[:, :, :2]), dtype="<f2").reshape(M, nb).astype(np.float64)
    dx = np.frombuffer(np.ascontiguousarray(xb[:, :2]), dtype="<f2").astype(np.float64)
    qwl = (wb[:, :, 2:] & 0x0F).astype(np.int32) - 8
    qwh = (wb[:, :, 2:] >> 4).astype(np.int32) - 8
    qxa = xb[:, 2:].view(np.int8).astype(np.int32)
    sumi = (
        np.sum(qwl * qxa[None, :, :16], axis=2, dtype=np.int64)
        + np.sum(qwh * qxa[None, :, 16:], axis=2, dtype=np.int64)
    )
    return np.sum(sumi.astype(np.float64) * (dw * dx[None, :]), axis=1)


def gemv_q4_1_q8_1_vec_py(w_bytes: bytes, x_q8_1_bytes: bytes, M: int, K: int) -> np.ndarray:
    """Fast vectorized exact Q4_1 x Q8_1 GEMV in float64."""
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
    sumi = (
        np.sum(qwl * qxa[None, :, :16], axis=2, dtype=np.int64)
        + np.sum(qwh * qxa[None, :, 16:], axis=2, dtype=np.int64)
    )
    return np.sum(sumi.astype(np.float64) * (dw * dx[None, :]) + (mw * sx[None, :]), axis=1)


def gemv_q8_0_q8_0_exact_py(w_bytes: bytes, x_q8_bytes: bytes, M: int, K: int) -> np.ndarray:
    """Independent exact Q8_0 x Q8_0 GEMV (matching ggml_vec_dot_q8_0_q8_0 arithmetic)."""
    nb = K // 32
    wb = np.frombuffer(w_bytes, dtype=np.uint8).reshape(M, nb, Q8_0_BLOCK_BYTES)
    xb = np.frombuffer(x_q8_bytes, dtype=np.uint8).reshape(nb, Q8_0_BLOCK_BYTES)
    dw = np.frombuffer(np.ascontiguousarray(wb[:, :, :2]), dtype="<f2").reshape(M, nb).astype(np.float64)
    dx = np.frombuffer(np.ascontiguousarray(xb[:, :2]), dtype="<f2").astype(np.float64)
    qw = wb[:, :, 2:].view(np.int8).astype(np.int32)
    qx = xb[:, 2:].view(np.int8).astype(np.int32)
    sumi = np.sum(qw * qx[None, :, :], axis=2, dtype=np.int64)
    return np.sum(sumi.astype(np.float64) * (dw * dx[None, :]), axis=1)


def dequantize_q8_0_matrix_py(w_bytes: bytes, M: int, K: int) -> np.ndarray:
    nb = K // 32
    wb = np.frombuffer(w_bytes, dtype=np.uint8).reshape(M, nb, Q8_0_BLOCK_BYTES)
    dw = np.frombuffer(np.ascontiguousarray(wb[:, :, :2]), dtype="<f2").reshape(M, nb, 1).astype(np.float64)
    qw = wb[:, :, 2:].view(np.int8).astype(np.float64)
    return (qw * dw).reshape(M, K)


def rms_norm_f32_arith_py(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """Diagnostic RMSNorm using FP32 scale & multiply (matching ggml_compute_forward_rms_norm_f32)."""
    x32 = x.astype(np.float32)
    w32 = w.astype(np.float32)
    mean_sq = np.mean(x32 * x32, axis=-1, keepdims=True, dtype=np.float32)
    scale = (np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))).astype(np.float32)
    return ((x32 * scale) * w32[None, :]).astype(np.float32)


class SmolLM2Oracle:
    """In-memory cached independent Python reference for all 30 blocks + tied LM head."""

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.info: GgufFileInfo = parse_gguf_independent(self.model_path)
        kv = self.info.kv
        self.n_layer = int(kv["llama.block_count"][1])
        self.d_model = int(kv["llama.embedding_length"][1])
        self.d_ff = int(kv["llama.feed_forward_length"][1])
        self.n_head = int(kv["llama.attention.head_count"][1])
        self.n_head_kv = int(kv["llama.attention.head_count_kv"][1])
        self.head_dim = int(kv["llama.rope.dimension_count"][1])
        self.freq_base = float(kv["llama.rope.freq_base"][1])
        self.eps = float(kv["llama.attention.layer_norm_rms_epsilon"][1])
        self.vocab_size = int(kv["llama.vocab_size"][1])
        self.context_length = int(kv["llama.context_length"][1])

        self.tensors: Dict[str, Tuple[int, List[int], bytes]] = {}
        with self.model_path.open("rb") as f:
            for ti in self.info.tensors:
                f.seek(ti.file_offset)
                self.tensors[ti.name] = (ti.ggml_type, ti.dims, f.read(ti.nbytes))

        self.has_separate_output = "output.weight" in self.tensors
        self.output_tensor_name = "output.weight" if self.has_separate_output else "token_embd.weight"

        # Pre-split token_embd.weight (Q8_0 [576, 49152]) for fast exact Q8_0 x Q8_0 LM head
        wt, dims, wb = self.tensors[self.output_tensor_name]
        assert wt == 8 and dims == [self.d_model, self.vocab_size]
        nb = self.d_model // 32
        arr = np.frombuffer(wb, dtype=np.uint8).reshape(self.vocab_size, nb, Q8_0_BLOCK_BYTES)
        self._lm_dw = np.frombuffer(np.ascontiguousarray(arr[:, :, :2]), dtype="<f2").reshape(self.vocab_size, nb).astype(np.float64)
        self._lm_qw = np.ascontiguousarray(arr[:, :, 2:].view(np.int8))  # [vocab, nb, 32] int8

        # Load raw vocabulary strings directly from GGUF KV array
        tok_arr = self.info.kv["tokenizer.ggml.tokens"][1]
        # parse_gguf_independent stores array metadata as ('array', elem_type, length, preview_or_full)
        self.vocab_pieces: Optional[List[str]] = None

    def embed_tokens(self, token_ids: List[int]) -> np.ndarray:
        _, dims, wb = self.tensors["token_embd.weight"]
        d_model = dims[0]
        row_bytes = (d_model // 32) * Q8_0_BLOCK_BYTES
        out = np.empty((len(token_ids), d_model), dtype=np.float32)
        for i, tid in enumerate(token_ids):
            assert 0 <= tid < self.vocab_size
            off = tid * row_bytes
            out[i] = dequantize_q8_0_py(wb[off : off + row_bytes], d_model).astype(np.float32)
        return out

    def _proj_block(self, x_seq_f32: np.ndarray, tname: str, quantized_activations: bool) -> np.ndarray:
        wtype, dims, wbytes = self.tensors[tname]
        K, M = dims[0], dims[1]
        seq = x_seq_f32.shape[0]
        if quantized_activations:
            out = np.empty((seq, M), dtype=np.float64)
            for t in range(seq):
                if wtype == 2:
                    xq8 = quantize_f32_to_q8_0_py(x_seq_f32[t], round_mode="even")
                    out[t] = gemv_q4_0_q8_0_vec_py(wbytes, xq8, M, K)
                elif wtype == 3:
                    xq81 = quantize_f32_to_q8_1_py(x_seq_f32[t], round_mode="even")
                    out[t] = gemv_q4_1_q8_1_vec_py(wbytes, xq81, M, K)
                else:
                    raise ValueError(f"Unsupported block weight type {wtype} for {tname}")
            return out
        W64 = dequantize_q4_0_matrix_py(wbytes, M, K) if wtype == 2 else dequantize_q4_1_matrix_py(wbytes, M, K)
        return x_seq_f32.astype(np.float64) @ W64.T

    def run_block(
        self,
        blk_idx: int,
        hidden_in: np.ndarray,
        positions: List[int],
        quantized_activations: bool = True,
        fp32_rmsnorm: bool = False,
    ) -> np.ndarray:
        prefix = f"blk.{blk_idx}."
        w_anorm = np.frombuffer(self.tensors[prefix + "attn_norm.weight"][2], dtype="<f4")
        w_fnorm = np.frombuffer(self.tensors[prefix + "ffn_norm.weight"][2], dtype="<f4")
        seq = hidden_in.shape[0]
        inp = hidden_in.astype(np.float32)

        rn = rms_norm_f32_arith_py if fp32_rmsnorm else rms_norm_py
        attn_norm = rn(inp, w_anorm, self.eps).astype(np.float32)

        q_proj = self._proj_block(attn_norm, prefix + "attn_q.weight", quantized_activations).astype(np.float32)
        k_proj = self._proj_block(attn_norm, prefix + "attn_k.weight", quantized_activations).astype(np.float32)
        v_proj = self._proj_block(attn_norm, prefix + "attn_v.weight", quantized_activations).astype(np.float32)

        q_rope = rope_norm_py(q_proj, self.n_head, self.head_dim, positions, self.freq_base).astype(np.float32)
        k_rope = rope_norm_py(k_proj, self.n_head_kv, self.head_dim, positions, self.freq_base).astype(np.float32)

        q_h = q_rope.astype(np.float64).reshape(seq, self.n_head, self.head_dim)
        k_h = k_rope.astype(np.float64).reshape(seq, self.n_head_kv, self.head_dim)
        v_h = v_proj.astype(np.float64).reshape(seq, self.n_head_kv, self.head_dim)
        group = self.n_head // self.n_head_kv
        scale = 1.0 / math.sqrt(float(self.head_dim))

        attn_ctx = np.zeros((seq, self.n_head, self.head_dim), dtype=np.float64)
        for h in range(self.n_head):
            h_kv = h // group
            for t in range(seq):
                sc = np.einsum("d,sd->s", q_h[t, h], k_h[: t + 1, h_kv]) * scale
                pr = softmax_py(sc)
                attn_ctx[t, h] = pr @ v_h[: t + 1, h_kv]

        attn_ctx_f32 = attn_ctx.reshape(seq, self.d_model).astype(np.float32)
        attn_out = self._proj_block(attn_ctx_f32, prefix + "attn_output.weight", quantized_activations).astype(np.float32)
        ffn_inp = (inp.astype(np.float64) + attn_out.astype(np.float64)).astype(np.float32)

        ffn_norm = rn(ffn_inp, w_fnorm, self.eps).astype(np.float32)
        ffn_gate = self._proj_block(ffn_norm, prefix + "ffn_gate.weight", quantized_activations).astype(np.float32)
        ffn_up = self._proj_block(ffn_norm, prefix + "ffn_up.weight", quantized_activations).astype(np.float32)
        ffn_mid = silu_mul_py(ffn_gate, ffn_up).astype(np.float32)
        ffn_down = self._proj_block(ffn_mid, prefix + "ffn_down.weight", quantized_activations).astype(np.float32)
        return (ffn_inp.astype(np.float64) + ffn_down.astype(np.float64)).astype(np.float32)

    def lm_head(self, final_norm_f32: np.ndarray, quantized_activations: bool = True) -> np.ndarray:
        """Project [N, d_model] FP32 -> [N, vocab_size] FP32 using tied Q8_0 token_embd.weight."""
        N = final_norm_f32.shape[0]
        nb = self.d_model // 32
        out = np.empty((N, self.vocab_size), dtype=np.float32)
        if quantized_activations:
            for t in range(N):
                xq8 = quantize_f32_to_q8_0_py(final_norm_f32[t], round_mode="even")
                xb = np.frombuffer(xq8, dtype=np.uint8).reshape(nb, Q8_0_BLOCK_BYTES)
                dx = np.frombuffer(np.ascontiguousarray(xb[:, :2]), dtype="<f2").astype(np.float64)
                qx = xb[:, 2:].view(np.int8).astype(np.int32)
                # Chunk across vocab rows to keep peak memory small while staying fast
                chunk = 8192
                for s0 in range(0, self.vocab_size, chunk):
                    s1 = min(s0 + chunk, self.vocab_size)
                    sumi = np.sum(self._lm_qw[s0:s1].astype(np.int32) * qx[None, :, :], axis=2, dtype=np.int64)
                    out[t, s0:s1] = np.sum(sumi.astype(np.float64) * (self._lm_dw[s0:s1] * dx[None, :]), axis=1).astype(np.float32)
        else:
            chunk = 8192
            x64 = final_norm_f32.astype(np.float64)
            for s0 in range(0, self.vocab_size, chunk):
                s1 = min(s0 + chunk, self.vocab_size)
                W64 = (self._lm_qw[s0:s1].astype(np.float64) * self._lm_dw[s0:s1, :, None]).reshape(s1 - s0, self.d_model)
                out[:, s0:s1] = (x64 @ W64.T).astype(np.float32)
        return out

    def forward(
        self,
        token_ids: List[int],
        pos0: int = 0,
        quantized_activations: bool = True,
        all_positions: bool = True,
        fp32_rmsnorm: bool = False,
    ) -> Dict[str, object]:
        seq = len(token_ids)
        positions = [pos0 + t for t in range(seq)]
        embd = self.embed_tokens(token_ids)
        h = embd
        layer_outputs: List[np.ndarray] = []
        for il in range(self.n_layer):
            h = self.run_block(il, h, positions, quantized_activations=quantized_activations, fp32_rmsnorm=fp32_rmsnorm)
            layer_outputs.append(h)

        w_out_norm = np.frombuffer(self.tensors["output_norm.weight"][2], dtype="<f4")
        rn = rms_norm_f32_arith_py if fp32_rmsnorm else rms_norm_py
        final_norm = rn(h, w_out_norm, self.eps).astype(np.float32)

        if all_positions:
            logits = self.lm_head(final_norm, quantized_activations=quantized_activations)
        else:
            logits = self.lm_head(final_norm[-1:], quantized_activations=quantized_activations)

        return {
            "embd": embd,
            "layer_outputs": layer_outputs,
            "final_norm": final_norm,
            "logits": logits,
        }


    def forward_cached(
        self,
        token_ids: List[int],
        quantized_activations: bool = True,
    ) -> Dict[str, object]:
        """Independent Python persistent FP32 KV-cache reference (token-by-token incremental decode).
        Returns cached K[n_layer, seq, kv_dim], V[n_layer, seq, kv_dim], final_norm[seq, d_model],
        and logits[seq, vocab_size].
        """
        seq = len(token_ids)
        kv_dim = self.n_head_kv * self.head_dim
        k_cache = np.zeros((self.n_layer, seq, kv_dim), dtype=np.float32)
        v_cache = np.zeros((self.n_layer, seq, kv_dim), dtype=np.float32)
        final_norm = np.zeros((seq, self.d_model), dtype=np.float32)
        logits = np.zeros((seq, self.vocab_size), dtype=np.float32)
        w_out_norm = np.frombuffer(self.tensors["output_norm.weight"][2], dtype="<f4")
        group = self.n_head // self.n_head_kv
        scale = 1.0 / math.sqrt(float(self.head_dim))

        for pos, tid in enumerate(token_ids):
            h = self.embed_tokens([tid])  # [1, d_model]
            for il in range(self.n_layer):
                prefix = f"blk.{il}."
                w_anorm = np.frombuffer(self.tensors[prefix + "attn_norm.weight"][2], dtype="<f4")
                w_fnorm = np.frombuffer(self.tensors[prefix + "ffn_norm.weight"][2], dtype="<f4")
                attn_norm = rms_norm_py(h, w_anorm, self.eps).astype(np.float32)
                q = self._proj_block(attn_norm, prefix + "attn_q.weight", quantized_activations).astype(np.float32)
                k = self._proj_block(attn_norm, prefix + "attn_k.weight", quantized_activations).astype(np.float32)
                v = self._proj_block(attn_norm, prefix + "attn_v.weight", quantized_activations).astype(np.float32)

                q = rope_norm_py(q, self.n_head, self.head_dim, [pos], self.freq_base).astype(np.float32)
                k = rope_norm_py(k, self.n_head_kv, self.head_dim, [pos], self.freq_base).astype(np.float32)
                k_cache[il, pos] = k[0]
                v_cache[il, pos] = v[0]

                q_h = q[0].astype(np.float64).reshape(self.n_head, self.head_dim)
                k_h = k_cache[il, : pos + 1].astype(np.float64).reshape(pos + 1, self.n_head_kv, self.head_dim)
                v_h = v_cache[il, : pos + 1].astype(np.float64).reshape(pos + 1, self.n_head_kv, self.head_dim)
                ctx = np.zeros((self.n_head, self.head_dim), dtype=np.float64)
                for head in range(self.n_head):
                    hkv = head // group
                    sc = np.einsum("d,sd->s", q_h[head], k_h[:, hkv]) * scale
                    pr = softmax_py(sc)
                    ctx[head] = pr @ v_h[:, hkv]
                ctx_f32 = ctx.reshape(1, self.d_model).astype(np.float32)
                attn_out = self._proj_block(ctx_f32, prefix + "attn_output.weight", quantized_activations).astype(np.float32)
                ffn_inp = (h.astype(np.float64) + attn_out.astype(np.float64)).astype(np.float32)
                ffn_norm = rms_norm_py(ffn_inp, w_fnorm, self.eps).astype(np.float32)
                gate = self._proj_block(ffn_norm, prefix + "ffn_gate.weight", quantized_activations).astype(np.float32)
                up = self._proj_block(ffn_norm, prefix + "ffn_up.weight", quantized_activations).astype(np.float32)
                mid = silu_mul_py(gate, up).astype(np.float32)
                down = self._proj_block(mid, prefix + "ffn_down.weight", quantized_activations).astype(np.float32)
                h = (ffn_inp.astype(np.float64) + down.astype(np.float64)).astype(np.float32)

            fn = rms_norm_py(h, w_out_norm, self.eps).astype(np.float32)
            final_norm[pos] = fn[0]
            logits[pos] = self.lm_head(fn, quantized_activations=quantized_activations)[0]

        return {
            "k_cache": k_cache,
            "v_cache": v_cache,
            "final_norm": final_norm,
            "logits": logits,
        }


_ORACLE_CACHE: Dict[Path, SmolLM2Oracle] = {}


def get_oracle(model_path: Path) -> SmolLM2Oracle:
    p = Path(model_path).resolve()
    if p not in _ORACLE_CACHE:
        _ORACLE_CACHE[p] = SmolLM2Oracle(p)
    return _ORACLE_CACHE[p]
