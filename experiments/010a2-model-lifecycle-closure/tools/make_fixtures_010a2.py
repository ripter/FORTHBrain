#!/usr/bin/env python3
"""010A.2 — independent GGUF v3 fixture writer and fixture set.

Written for this closure verification; it does not import
tests/gguf_synth.py. The GGUF v3 layout and the ggml type table are taken
from the engine's own parser (src/gguf.fs) so the emitted files are
structurally consistent with what the engine derives:

  header : "GGUF" u32 version=3, i64 n_tensors, i64 n_kv
  kv     : u64 keylen + key, u32 value-type, value bytes
  tensor : u64 namelen + name, u32 n_dims, u64 dims[], i32 type, u64 rel_off
  data   : payloads at 32-byte-aligned relative offsets from the aligned
           data-section start

ggml type table (blck_size, type_size) from src/gguf.fs ggml-blck-tab /
ggml-size-tab:
  0 F32 (1,4)  1 F16 (1,2)  2 Q4_0 (32,18)  3 Q4_1 (32,20)
  8 Q8_0 (32,34)  30 BF16 (1,2)
"""
from __future__ import annotations

import struct
from pathlib import Path

# --- engine value-type codes (src/gguf.fs) ----------------------------------
T_U32 = 4
T_I32 = 5
T_F32 = 6
T_STR = 8
T_ARR = 9

# --- ggml tensor type table (src/gguf.fs) -----------------------------------
BLK = {0: 1, 1: 1, 2: 32, 3: 32, 8: 32, 30: 1}
SIZE = {0: 4, 1: 2, 2: 18, 3: 20, 8: 34, 30: 2}

ALIGN = 32


def nbytes(ty: int, dims: tuple[int, ...]) -> int:
    n = 1
    for d in dims:
        n *= d
    return (n // BLK[ty]) * SIZE[ty]


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


def kv_str(key: str, val: str) -> bytes:
    kb, vb = key.encode(), val.encode()
    return (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", T_STR)
            + struct.pack("<Q", len(vb)) + vb)


def kv_u32(key: str, val: int) -> bytes:
    kb = key.encode()
    return (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", T_U32)
            + struct.pack("<I", val))


def kv_f32(key: str, val: float) -> bytes:
    kb = key.encode()
    return (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", T_F32)
            + struct.pack("<f", val))


def kv_arr_i32(key: str, vals: list[int]) -> bytes:
    kb = key.encode()
    return (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", T_ARR)
            + struct.pack("<I", T_I32) + struct.pack("<Q", len(vals))
            + b"".join(struct.pack("<i", v) for v in vals))


def kv_arr_str(key: str, vals: list[str]) -> bytes:
    kb = key.encode()
    body = b"".join(struct.pack("<Q", len(v.encode())) + v.encode()
                    for v in vals)
    return (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", T_ARR)
            + struct.pack("<I", T_STR) + struct.pack("<Q", len(vals)) + body)


def write_gguf(path: Path, kvs: list[bytes],
               tensors: list[tuple[str, int, tuple[int, ...]]]) -> int:
    """Write a GGUF v3 file; returns the file size."""
    kv_body = b"".join(kvs)
    dir_pos = 24 + len(kv_body)
    rel: list[int] = []
    cur = 0
    for _n, ty, dims in tensors:
        cur = align_up(cur)
        rel.append(cur)
        cur += nbytes(ty, dims)
    entries = []
    for (name, ty, dims), roff in zip(tensors, rel):
        entries.append(
            struct.pack("<Q", len(name.encode())) + name.encode()
            + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", d) for d in dims)
            + struct.pack("<i", ty)
            + struct.pack("<Q", roff))
    dir_body = b"".join(entries)
    data_base = align_up(dir_pos + len(dir_body))
    pad = data_base - (dir_pos + len(dir_body))
    header = (b"GGUF" + struct.pack("<I", 3)
              + struct.pack("<q", len(tensors))
              + struct.pack("<q", len(kvs)))
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(kv_body)
        fh.write(dir_body)
        fh.write(b"\x00" * pad)
        written = 0
        for (_n, ty, dims), roff in zip(tensors, rel):
            gap = roff - written
            if gap:
                fh.write(b"\x00" * gap)
                written += gap
            nb = nbytes(ty, dims)
            fh.write(b"\x00" * nb)
            written += nb
    return path.stat().st_size


# --- SmolLM2-135M (llama) ---------------------------------------------------
SM2_KV = [
    kv_str("general.architecture", "llama"),
    kv_str("tokenizer.ggml.pre", "smollm"),
    kv_u32("llama.block_count", 30),
    kv_u32("llama.embedding_length", 576),
    kv_u32("llama.feed_forward_length", 1536),
    kv_u32("llama.attention.head_count", 9),
    kv_u32("llama.attention.head_count_kv", 3),
    kv_u32("llama.vocab_size", 49152),
    kv_u32("llama.context_length", 8192),
]

SM2_BLOCK = [
    ("attn_norm.weight", 0, (576,)),
    ("ffn_norm.weight", 0, (576,)),
    ("attn_q.weight", 2, (576, 576)),
    ("attn_k.weight", 2, (576, 192)),
    ("attn_v.weight", 2, (576, 192)),
    ("attn_output.weight", 2, (576, 576)),
    ("ffn_gate.weight", 2, (576, 1536)),
    ("ffn_up.weight", 2, (576, 1536)),
    ("ffn_down.weight", 2, (1536, 576)),
]


def sm2_tensors(mutate=None) -> list:
    """Complete 273-tensor SmolLM2 layout.
    mutate(block, suffix, type, dims) -> (type, dims) | None; None drops."""
    out = [("token_embd.weight", 8, (576, 49152)),
           ("output_norm.weight", 0, (576,))]
    for blk in range(30):
        for suffix, ty, dims in SM2_BLOCK:
            if mutate is None:
                out.append((f"blk.{blk}.{suffix}", ty, dims))
            else:
                res = mutate(blk, suffix, ty, dims)
                if res is not None:
                    out.append((f"blk.{blk}.{suffix}", res[0], res[1]))
    return out


# --- Qwen3.5-0.8B (qwen35) --------------------------------------------------
Q08_KV = [
    kv_str("general.architecture", "qwen35"),
    kv_str("tokenizer.ggml.pre", "qwen35"),
    kv_u32("qwen35.block_count", 24),
    kv_u32("qwen35.embedding_length", 1024),
    kv_u32("qwen35.feed_forward_length", 3584),
    kv_u32("qwen35.attention.head_count", 8),
    kv_u32("qwen35.attention.head_count_kv", 2),
    kv_u32("qwen35.attention.key_length", 256),
    kv_u32("qwen35.attention.value_length", 256),
    kv_u32("qwen35.full_attention_interval", 4),
    kv_u32("qwen35.ssm.state_size", 128),
    kv_u32("qwen35.ssm.group_count", 16),
    kv_u32("qwen35.ssm.time_step_rank", 16),
    kv_u32("qwen35.ssm.conv_kernel", 4),
    kv_u32("qwen35.ssm.inner_size", 2048),
    kv_u32("qwen35.context_length", 262144),
    kv_u32("qwen35.rope.dimension_count", 64),
]

Q08_FULL = [
    ("attn_norm.weight", 0, (1024,)),
    ("post_attention_norm.weight", 0, (1024,)),
    ("attn_q.weight", 8, (1024, 4096)),
    ("attn_k.weight", 8, (1024, 512)),
    ("attn_v.weight", 8, (1024, 512)),
    ("attn_output.weight", 8, (2048, 1024)),
    ("attn_q_norm.weight", 0, (256,)),
    ("attn_k_norm.weight", 0, (256,)),
    ("ffn_gate.weight", 8, (1024, 3584)),
    ("ffn_up.weight", 8, (1024, 3584)),
    ("ffn_down.weight", 8, (3584, 1024)),
]
Q08_REC = [
    ("attn_norm.weight", 0, (1024,)),
    ("post_attention_norm.weight", 0, (1024,)),
    ("attn_qkv.weight", 8, (1024, 6144)),
    ("attn_gate.weight", 8, (1024, 2048)),
    ("ssm_beta.weight", 8, (1024, 16)),
    ("ssm_alpha.weight", 8, (1024, 16)),
    ("ssm_out.weight", 8, (2048, 1024)),
    ("ffn_gate.weight", 8, (1024, 3584)),
    ("ffn_up.weight", 8, (1024, 3584)),
    ("ffn_down.weight", 8, (3584, 1024)),
    ("ssm_conv1d.weight", 0, (4, 6144)),
    ("ssm_dt.bias", 0, (16,)),
    ("ssm_a", 0, (16,)),
    ("ssm_norm.weight", 0, (128,)),
]


def q08_tensors(mutate=None) -> list:
    out = [("token_embd.weight", 1, (1024, 248320)),
           ("output_norm.weight", 0, (1024,))]
    for blk in range(24):
        layout = Q08_FULL if (blk + 1) % 4 == 0 else Q08_REC
        for suffix, ty, dims in layout:
            if mutate is None:
                out.append((f"blk.{blk}.{suffix}", ty, dims))
            else:
                res = mutate(blk, suffix, ty, dims)
                if res is not None:
                    out.append((f"blk.{blk}.{suffix}", res[0], res[1]))
    return out


# --- Qwen3.8-27B profile metadata (complete, zero tensors) -------------------
def q27_profile_kv() -> list[bytes]:
    kvs = [
        kv_str("general.architecture", "qwen35"),
        kv_str("tokenizer.ggml.pre", "qwen35"),
    ]
    for key, val in {
        "qwen35.block_count": 65,
        "qwen35.nextn_predict_layers": 1,
        "qwen35.embedding_length": 5120,
        "qwen35.feed_forward_length": 17408,
        "qwen35.attention.head_count": 24,
        "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 256,
        "qwen35.full_attention_interval": 4,
        "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 16,
        "qwen35.ssm.time_step_rank": 48,
        "qwen35.ssm.inner_size": 6144,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.rope.dimension_count": 64,
        "qwen35.context_length": 262144,
        "tokenizer.ggml.bos_token_id": 248044,
        "tokenizer.ggml.eos_token_id": 248046,
        "tokenizer.ggml.padding_token_id": 248055,
    }.items():
        kvs.append(kv_u32(key, val))
    kvs.append(kv_f32("qwen35.rope.freq_base", 1e7))
    kvs.append(kv_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6))
    kvs.append(kv_arr_i32("qwen35.rope.dimension_sections", [11, 11, 10, 0]))
    kvs.append(kv_arr_str("tokenizer.ggml.tokens", ["x"] * 248320))
    kvs.append(kv_arr_i32("tokenizer.ggml.token_type", [2] * 248320))
    kvs.append(kv_arr_str("tokenizer.ggml.merges", ["a b"] * 247587))
    return kvs


def build(out: Path) -> dict[str, str]:
    out.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {}
    sizes: dict[str, int] = {}

    def emit(name: str, key: str, kvs, tensors):
        p = out / name
        sizes[name] = write_gguf(p, kvs, tensors)
        env[key] = str(p)

    # --- SmolLM2 rejection / control classes ---
    emit("sm2-metadata-only.gguf", "FB2_SM_ZERO", SM2_KV, [])
    emit("sm2-missing-tensor.gguf", "FB2_SM_MISSING", SM2_KV,
         sm2_tensors(lambda b, s, t, d: None
                     if (b, s) == (29, "attn_v.weight") else (t, d)))
    emit("sm2-wrong-dims.gguf", "FB2_SM_WRONGDIM", SM2_KV,
         sm2_tensors(lambda b, s, t, d: (t, (576, 1537))
                     if (b, s) == (17, "ffn_gate.weight") else (t, d)))
    emit("sm2-wrong-format.gguf", "FB2_SM_WRONGFMT", SM2_KV,
         sm2_tensors(lambda b, s, t, d: (0, d)
                     if (b, s) == (8, "attn_output.weight") else (t, d)))
    emit("sm2-wrong-rank.gguf", "FB2_SM_WRONGRANK", SM2_KV,
         sm2_tensors(lambda b, s, t, d: (t, (576, 1))
                     if (b, s) == (2, "attn_norm.weight") else (t, d)))
    emit("sm2-valid-layout.gguf", "FB2_SM_VALID", SM2_KV, sm2_tensors())

    # --- Qwen3.5-0.8B rejection / control classes ---
    emit("q08-metadata-only.gguf", "FB2_Q_ZERO", Q08_KV, [])
    emit("q08-missing-tensor.gguf", "FB2_Q_MISSING", Q08_KV,
         q08_tensors(lambda b, s, t, d: None
                     if (b, s) == (22, "ssm_out.weight") else (t, d)))
    emit("q08-wrong-dims.gguf", "FB2_Q_WRONGDIM", Q08_KV,
         q08_tensors(lambda b, s, t, d: (t, (1024, 513))
                     if (b, s) == (7, "attn_k.weight") else (t, d)))
    emit("q08-wrong-format.gguf", "FB2_Q_WRONGFMT", Q08_KV,
         q08_tensors(lambda b, s, t, d: (2, d)
                     if (b, s) == (11, "attn_q.weight") else (t, d)))
    emit("q08-valid-layout.gguf", "FB2_Q_VALID", Q08_KV, q08_tensors())

    # --- Qwen3.8-27B: complete validated profile metadata, zero tensors ---
    emit("q27-profile-zero-tensors.gguf", "FB2_Q27_PROFILE",
         q27_profile_kv(), [])

    for name, size in sorted(sizes.items()):
        print(f"  {name:34s} {size:>14,d} B")
    return env


if __name__ == "__main__":
    import sys
    target = Path(sys.argv[1] if len(sys.argv) > 1
                  else "build/tmp/010a2/data/fixtures")
    print(f"writing fixtures under {target}")
    build(target)
    print("done")
