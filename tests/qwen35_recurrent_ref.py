"""Independent Python reference for the qwen35 Gated DeltaNet recurrent block.

Two levels are provided:

* Mathematical reference (default): dequantized weights, all arithmetic in float64.
  This is a higher-precision reference for the *quantized weight set*.
* Execution-matched emulation (``quantized_activation=True``): quantizes each
  activation vector to Q8_0 blocks with the same rule as GGML before any Q8_0
  weight matvec, matching what ``ggml_mul_mat`` does.

Nothing here is used by FORTHBrain at run time; this file is verification-only.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tests.gguf_ref import parse_gguf_independent


def _dequant(t, raw: bytes) -> np.ndarray:
    shape = tuple(reversed(t.dims))
    if t.type_name == "f32":
        a = np.frombuffer(raw, dtype="<f4").astype(np.float64)
    elif t.type_name == "f16":
        a = np.frombuffer(raw, dtype="<f2").astype(np.float64)
    elif t.type_name == "bf16":
        u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        a = u.view(np.float32).astype(np.float64)
    elif t.type_name == "q8_0":
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = b[:, :2].copy().view("<f2").astype(np.float64)
        q = b[:, 2:].view(np.int8).astype(np.int64)
        a = (q * d).ravel()
    else:
        raise ValueError(f"unsupported tensor type {t.type_name}")
    return a.reshape(shape)


class Qwen35Weights:
    """Read-only access to the qwen35 tensors of one GGUF (dequantized)."""

    def __init__(self, path: Path):
        self.info = parse_gguf_independent(Path(path))
        self.path = Path(path)
        self.by_name = {t.name: t for t in self.info.tensors}
        self._cache: dict[str, np.ndarray] = {}
        self.kv = {k: v[1] for k, v in self.info.kv.items()}

    def __call__(self, name: str) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        t = self.by_name[name]
        with open(self.path, "rb") as f:
            f.seek(t.file_offset)
            raw = f.read(t.nbytes)
        a = _dequant(t, raw)
        self._cache[name] = a
        return a


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.sqrt((x * x).mean() + eps) * w


def l2_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    return x / np.sqrt((x * x).sum(axis=-1, keepdims=True) + eps)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(x))


def quantize_q8_0(x: np.ndarray, *, round_half_even: bool = True) -> np.ndarray:
    """GGML quantize_row_q8_0: block max/127 scale, f16-stored d, int8 quants."""
    x = np.asarray(x, dtype=np.float32)
    nb = x.size // 32
    xb = x.reshape(nb, 32)
    amax = np.max(np.abs(xb), axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    inv = np.where(d != 0, (np.float32(1.0) / d).astype(np.float32), np.float32(0)).astype(np.float32)
    v = xb * inv[:, None]
    q = np.rint(v) if round_half_even else (np.floor(np.abs(v) + 0.5) * np.sign(v))
    q = np.clip(q, -127, 127).astype(np.int64)
    return (q * d.astype(np.float64)[:, None]).ravel()


def matvec(w: np.ndarray, x: np.ndarray, *, execution_matched_q8: bool) -> np.ndarray:
    """Row-major GGML matrix times a vector; w is [M, K]."""
    if execution_matched_q8 and w.shape[1] % 32 == 0:
        # Every Q8_0 weight matvec in these blocks uses a Q8_0-quantized activation.
        return quantize_q8_0(x) @ w.T
    return x @ w.T


@dataclass
class RecurrentDims:
    d_model: int
    d_ff: int
    s_k: int          # head_k_dim == head_v_dim (128)
    n_k_heads: int    # qwen35.ssm.group_count (16)
    n_v_heads: int    # qwen35.ssm.dt_rank
    conv_kernel: int
    eps: float

    @property
    def key_dim(self) -> int:
        return self.s_k * self.n_k_heads

    @property
    def value_dim(self) -> int:
        return self.s_k * self.n_v_heads

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim


class RecurrentLayer:
    """One qwen35 Gated DeltaNet block executed token by token."""

    def __init__(self, w: Qwen35Weights, layer: int, dims: RecurrentDims,
                 *, execution_matched_q8: bool = False):
        self.w = w
        self.layer = layer
        self.d = dims
        self.em = execution_matched_q8
        p = f"blk.{layer}."
        self.attn_norm = w(p + "attn_norm.weight")
        self.wqkv = w(p + "attn_qkv.weight")
        self.wgate = w(p + "attn_gate.weight")
        self.conv_w = w(p + "ssm_conv1d.weight")      # [conv_dim, kernel]
        self.dt_bias = w(p + "ssm_dt.bias")           # [n_v_heads]
        self.ssm_a = w(p + "ssm_a")                   # [n_v_heads]
        self.wbeta = w(p + "ssm_beta.weight")         # [n_v_heads, d_model]
        self.walpha = w(p + "ssm_alpha.weight")
        self.ssm_norm = w(p + "ssm_norm.weight")      # [s_k]
        self.wout = w(p + "ssm_out.weight")           # [d_model, value_dim]
        self.ffn_gate = w(p + "ffn_gate.weight")
        self.ffn_up = w(p + "ffn_up.weight")
        self.ffn_down = w(p + "ffn_down.weight")
        self.post_norm = w(p + "post_attention_norm.weight")
        self._names = {
            "wqkv": p + "attn_qkv.weight", "wgate": p + "attn_gate.weight",
            "wbeta": p + "ssm_beta.weight", "walpha": p + "ssm_alpha.weight",
            "wout": p + "ssm_out.weight", "ffn_gate": p + "ffn_gate.weight",
            "ffn_up": p + "ffn_up.weight", "ffn_down": p + "ffn_down.weight",
        }

    def _mv(self, key: str, w: np.ndarray, x: np.ndarray) -> np.ndarray:
        t = self.w.by_name[self._names[key]]
        return matvec(w, x, execution_matched_q8=self.em and t.type_name == "q8_0")

    # -- state ---------------------------------------------------------
    def zero_state(self):
        return (np.zeros((self.d.conv_dim, self.d.conv_kernel - 1)),
                np.zeros((self.d.n_v_heads, self.d.s_k, self.d.s_k)))

    # -- math ----------------------------------------------------------
    def conv(self, history: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """history [conv_dim, kernel-1] oldest first; x [conv_dim] current input."""
        window = np.concatenate([history, x[:, None]], axis=1)   # [conv_dim, kernel]
        out = (window * self.conv_w).sum(axis=1)
        new_hist = window[:, 1:]
        return out, new_hist

    def delta(self, state: np.ndarray, q: np.ndarray, k: np.ndarray, v: np.ndarray,
              g: np.ndarray, beta: np.ndarray):
        """state [H_v, S, S] with state[h][i][j] = S[i][j]; returns (out[H_v,S], state)."""
        nv, s = v.shape
        out = np.zeros_like(v)
        new_state = np.empty_like(state)
        for h in range(nv):
            hk = h % self.d.n_k_heads
            sh = state[h] * np.exp(g[h])
            delta = (v[h] - sh.T @ k[hk]) * beta[h]
            sh = sh + np.outer(k[hk], delta)
            out[h] = (sh.T @ q[hk]) / np.sqrt(s)
            new_state[h] = sh
        return out, new_state

    def step(self, x: np.ndarray, history: np.ndarray, state: np.ndarray, *, capture=None):
        d = self.d
        xnorm = rms_norm(x, self.attn_norm, d.eps)
        qkv = self._mv("wqkv", self.wqkv, xnorm)
        z = self._mv("wgate", self.wgate, xnorm)
        beta = 1.0 / (1.0 + np.exp(-self._mv("wbeta", self.wbeta, xnorm)))
        alpha = self._mv("walpha", self.walpha, xnorm)
        g = softplus(alpha + self.dt_bias) * self.ssm_a

        conv_out, new_hist = self.conv(history, qkv)
        conv_silu = silu(conv_out)
        q = l2_norm(conv_silu[: d.key_dim].reshape(d.n_k_heads, d.s_k), d.eps)
        k = l2_norm(conv_silu[d.key_dim: 2 * d.key_dim].reshape(d.n_k_heads, d.s_k), d.eps)
        v = conv_silu[2 * d.key_dim:].reshape(d.n_v_heads, d.s_k)

        out, new_state = self.delta(state, q, k, v, g, beta)

        normed = np.stack([rms_norm(out[h], self.ssm_norm, d.eps) * silu(z[h * d.s_k:(h + 1) * d.s_k])
                           for h in range(d.n_v_heads)])
        final = normed.reshape(-1)
        attn_out = self._mv("wout", self.wout, final)

        residual = x + attn_out
        post = rms_norm(residual, self.post_norm, d.eps)
        up = self._mv("ffn_up", self.ffn_up, post)
        gate = self._mv("ffn_gate", self.ffn_gate, post)
        swiglu = silu(gate) * up
        down = self._mv("ffn_down", self.ffn_down, swiglu)
        y = residual + down

        if capture is not None:
            capture.update(dict(xnorm=xnorm, qkv=qkv, z=z, beta=beta, alpha=alpha, g=g,
                                conv_out=conv_out, conv_silu=conv_silu, q=q, k=k, v=v,
                                attn_out=out, final=final, linear_attn_out=attn_out,
                                residual=residual, post=post, ffn_up=up, ffn_gate=gate,
                                ffn_swiglu=swiglu, ffn_down=down, l_out=y))
        return y, new_hist, new_state


def dims_from_gguf(info) -> RecurrentDims:
    kv = {k: v[1] for k, v in info.kv.items()}
    d_inner = kv["qwen35.ssm.inner_size"]
    dt_rank = kv["qwen35.ssm.time_step_rank"]
    return RecurrentDims(
        d_model=kv["qwen35.embedding_length"],
        d_ff=kv["qwen35.feed_forward_length"],
        s_k=kv["qwen35.ssm.state_size"],
        n_k_heads=kv["qwen35.ssm.group_count"],
        n_v_heads=dt_rank,
        conv_kernel=kv["qwen35.ssm.conv_kernel"],
        eps=float(kv["qwen35.attention.layer_norm_rms_epsilon"]),
    )._replace_d_inner(d_inner)


def _replace_d_inner(self, d_inner):
    assert self.s_k * self.n_v_heads == d_inner, (self.s_k, self.n_v_heads, d_inner)
    return self


RecurrentDims._replace_d_inner = _replace_d_inner
