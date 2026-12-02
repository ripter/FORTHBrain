"""Independent Python reference for one qwen35 full-attention block.

Verification-only. Reuses the dequantizing GGUF accessor and Q8_0 activation
emulation from `tests.qwen35_recurrent_ref`; the attention/RoPE/GQA/FFN math is
implemented independently from the Forth block.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tests.qwen35_recurrent_ref import (
    Qwen35Weights,
    matvec,
    rms_norm,
    silu,
)
from tests.gguf_ref import parse_gguf_independent


@dataclass
class FullAttentionDims:
    d_model: int
    d_ff: int
    n_head: int
    n_kv: int
    head_dim: int
    n_rot: int
    rope_base: float
    eps: float


def dims_from_gguf(path: Path) -> FullAttentionDims:
    info = parse_gguf_independent(Path(path))
    kv = {k: v[1] for k, v in info.kv.items()}
    return FullAttentionDims(
        d_model=kv["qwen35.embedding_length"],
        d_ff=kv["qwen35.feed_forward_length"],
        n_head=kv["qwen35.attention.head_count"],
        n_kv=kv["qwen35.attention.head_count_kv"],
        head_dim=kv["qwen35.attention.key_length"],
        n_rot=kv["qwen35.rope.dimension_count"],
        rope_base=float(kv["qwen35.rope.freq_base"]),
        eps=float(kv["qwen35.attention.layer_norm_rms_epsilon"]),
    )


class FullAttentionLayer:
    def __init__(self, w: Qwen35Weights, layer: int, dims: FullAttentionDims,
                 *, execution_matched_q8: bool = False):
        self.w = w
        self.layer = layer
        self.d = dims
        self.em = execution_matched_q8
        p = f"blk.{layer}."
        names = {
            "attn_norm": p + "attn_norm.weight",
            "q": p + "attn_q.weight",
            "k": p + "attn_k.weight",
            "v": p + "attn_v.weight",
            "q_norm": p + "attn_q_norm.weight",
            "k_norm": p + "attn_k_norm.weight",
            "out": p + "attn_output.weight",
            "post": p + "post_attention_norm.weight",
            "ffn_gate": p + "ffn_gate.weight",
            "ffn_up": p + "ffn_up.weight",
            "ffn_down": p + "ffn_down.weight",
        }
        self.names = names
        self.attn_norm = w(names["attn_norm"])
        self.q_norm = w(names["q_norm"])
        self.k_norm = w(names["k_norm"])
        self.post = w(names["post"])
        self.q = w(names["q"])
        self.k = w(names["k"])
        self.v = w(names["v"])
        self.out = w(names["out"])
        self.ffn_gate = w(names["ffn_gate"])
        self.ffn_up = w(names["ffn_up"])
        self.ffn_down = w(names["ffn_down"])

    def _mv(self, key: str, x: np.ndarray) -> np.ndarray:
        t = self.w.by_name[self.names[key]]
        # attribute names map directly; q_norm/k_norm are not matvecs
        w = getattr(self, key)
        return matvec(w, x, execution_matched_q8=self.em and t.type_name == "q8_0")

    def _rope(self, vec: np.ndarray, pos: int) -> np.ndarray:
        hd, nrot = self.d.head_dim, self.d.n_rot
        half = nrot // 2
        out = vec.reshape(-1, hd).copy()
        k = np.arange(half, dtype=np.float64)
        theta = pos * (self.d.rope_base ** (-2.0 * k / nrot))
        c, s = np.cos(theta), np.sin(theta)
        for h in range(out.shape[0]):
            x0 = out[h, :half].copy()
            x1 = out[h, half:nrot].copy()
            out[h, :half] = x0 * c - x1 * s
            out[h, half:nrot] = x0 * s + x1 * c
        return out.reshape(-1)

    def forward_sequence(self, x: np.ndarray, pos0: int = 0) -> np.ndarray:
        """x: [seq, d_model] -> block outputs [seq, d_model]."""
        x = np.asarray(x, dtype=np.float64)
        seq = x.shape[0]
        d = self.d
        hd, nh, nkv = d.head_dim, d.n_head, d.n_kv
        q_all, k_all, v_all, gate_all = [], [], [], []
        for t in range(seq):
            xn = rms_norm(x[t], self.attn_norm, d.eps)
            qg = self._mv("q", xn)
            k = self._mv("k", xn)
            v = self._mv("v", xn)
            q = np.empty(nh * hd)
            gate = np.empty(nh * hd)
            for h in range(nh):
                q[h * hd:(h + 1) * hd] = qg[(2 * h) * hd:(2 * h + 1) * hd]
                gate[h * hd:(h + 1) * hd] = qg[(2 * h + 1) * hd:(2 * h + 2) * hd]
            for h in range(nh):
                q[h * hd:(h + 1) * hd] = rms_norm(q[h * hd:(h + 1) * hd], self.q_norm, d.eps)
            for h in range(nkv):
                k[h * hd:(h + 1) * hd] = rms_norm(k[h * hd:(h + 1) * hd], self.k_norm, d.eps)
            pos = pos0 + t
            q_all.append(self._rope(q, pos))
            k_all.append(self._rope(k, pos))
            v_all.append(v)
            gate_all.append(gate)
        q_all = np.stack(q_all)
        k_all = np.stack(k_all)
        v_all = np.stack(v_all)
        out_seq = np.empty((seq, d.d_model))
        for t in range(seq):
            q = q_all[t].reshape(nh, hd)
            k = k_all[:t + 1].reshape(t + 1, nkv, hd)
            v = v_all[:t + 1].reshape(t + 1, nkv, hd)
            heads = np.empty((nh, hd))
            for h in range(nh):
                kvh = h * nkv // nh
                scores = np.einsum("d,td->t", q[h], k[:, kvh, :]) / np.sqrt(hd)
                scores = scores - scores.max()
                p = np.exp(scores)
                p /= p.sum()
                heads[h] = np.einsum("t,td->d", p, v[:, kvh, :])
            gated = heads.reshape(-1) * (1.0 / (1.0 + np.exp(-gate_all[t])))
            attn = self._mv("out", gated)
            res = x[t] + attn
            post = rms_norm(res, self.post, d.eps)
            up = self._mv("ffn_up", post)
            gate_ffn = self._mv("ffn_gate", post)
            swiglu = silu(gate_ffn) * up
            out_seq[t] = res + self._mv("ffn_down", swiglu)
        return out_seq
