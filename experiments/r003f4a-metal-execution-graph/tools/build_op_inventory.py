#!/usr/bin/env python3
"""R003.F.4A Milestone 1 — Complete operation & dependency inventory.

Reads the GGUF tensor directories of Qwen3.5-0.8B-UD-Q8_K_XL.gguf and
Qwen3.8-27B-UD-Q8_K_XL.gguf read-only (never loads weight payloads) and
enumerates every executable operation in the current forward path
(`src/qwen35-model.fs`, `src/qwen35-block.fs`, `src/qwen35-recurrent.fs`,
and `experiments/r003f3b-metal-bf16-projections/forth/metal-backend.fs`).

Produces `evidence/operation-inventory.json`.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVID = EXP / "evidence"
sys.path.insert(0, str(ROOT / "tests"))
from gguf_ref import parse_gguf_independent  # type: ignore

MODELS = {
    "qwen35_08b": Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf",
    "qwen38_27b": Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf",
}

Q8_BYTES_PER_BLOCK = 34


def q8_row_bytes(k: int) -> int:
    return ((k + 31) // 32) * Q8_BYTES_PER_BLOCK


def f32_bytes(n: int) -> int:
    return n * 4


def analyze_model(key: str, path: Path) -> dict[str, Any]:
    g = parse_gguf_independent(path)
    kv = g.kv

    def mval(name: str, default: Any = None) -> Any:
        return kv[name][1] if name in kv else default

    block_count = int(mval("qwen35.block_count"))
    nextn = int(mval("qwen35.nextn_predict_layers", 0))
    n_trunk = block_count - nextn
    full_interval = int(mval("qwen35.full_attention_interval"))
    d_model = int(mval("qwen35.embedding_length"))
    d_ff = int(mval("qwen35.feed_forward_length"))
    n_head = int(mval("qwen35.attention.head_count"))
    n_kv = int(mval("qwen35.attention.head_count_kv"))
    hd = int(mval("qwen35.attention.key_length"))
    n_rot = int(mval("qwen35.rope.dimension_count"))
    s_k = int(mval("qwen35.ssm.state_size"))
    n_k = int(mval("qwen35.ssm.group_count"))
    n_v = int(mval("qwen35.ssm.time_step_rank"))
    conv_k = int(mval("qwen35.ssm.conv_kernel"))
    q_dim = n_head * hd
    kv_dim = n_kv * hd
    key_dim = s_k * n_k
    value_dim = s_k * n_v
    conv_dim = 2 * key_dim + value_dim

    tensors = {t.name: t for t in g.tensors}
    vocab = int(tensors["output.weight"].dims[1]) if "output.weight" in tensors else int(tensors["token_embd.weight"].dims[1])

    def ttype(name: str) -> str:
        t = tensors.get(name)
        return t.type_name if t else "missing"

    def tbytes(name: str) -> int:
        t = tensors.get(name)
        return t.nbytes if t else 0

    def tdims(name: str) -> list[int]:
        t = tensors.get(name)
        return list(t.dims) if t else []

    full_layers = [b for b in range(n_trunk) if (b + 1) % full_interval == 0]
    linear_layers = [b for b in range(n_trunk) if (b + 1) % full_interval != 0]

    # Per-layer dtype classification matching q35-block-inner / q35r-block-inner
    proj_dtype_counts: Counter[tuple[str, str]] = Counter()
    ffn_all_q8_layers: list[int] = []
    ffn_all_q8_full: list[int] = []
    ffn_all_q8_linear: list[int] = []
    ffn_mixed_layers: list[dict[str, Any]] = []

    for b in range(n_trunk):
        u_t = ttype(f"blk.{b}.ffn_up.weight")
        g_t = ttype(f"blk.{b}.ffn_gate.weight")
        d_t = ttype(f"blk.{b}.ffn_down.weight")
        if u_t == "q8_0" and g_t == "q8_0" and d_t == "q8_0":
            ffn_all_q8_layers.append(b)
            if b in full_layers:
                ffn_all_q8_full.append(b)
            else:
                ffn_all_q8_linear.append(b)
        else:
            ffn_mixed_layers.append({"blk": b, "up": u_t, "gate": g_t, "down": d_t})

    # Per-layer command buffer and dispatch count model matching metal-backend.fs
    def count_sync_for_mode(bf16_mode: str, bf16_grp: bool, grouped: bool) -> dict[str, int]:
        cmd_bufs = 0
        dispatches = 0
        gpu_q8 = 0
        gpu_bf16 = 0
        cpu_bf16 = 0
        cpu_f16 = 0
        cpu_q8 = 0
        input_uploads = 0
        output_downloads = 0
        cpu_ops_between_waits = 0

        def uses_gpu_bf16(M: int, B: int = 1) -> bool:
            if bf16_mode == "off":
                return False
            if bf16_mode == "strict":
                return True
            if bf16_mode == "auto":
                if M >= 65536:
                    return True
                if M >= 8192 and B >= 16:
                    return True
                return False
            if bf16_mode == "output":
                return M >= 65536
            if bf16_mode == "qkv":
                return M < 65536
            return False

        def is_gpu_q8(dt: str) -> bool:
            return dt == "q8_0"

        for b in full_layers:
            qt = ttype(f"blk.{b}.attn_q.weight")
            kt = ttype(f"blk.{b}.attn_k.weight")
            vt = ttype(f"blk.{b}.attn_v.weight")
            ot = ttype(f"blk.{b}.attn_output.weight")
            q_gpu = is_gpu_q8(qt) or (qt == "bf16" and uses_gpu_bf16(2 * q_dim))
            k_gpu = is_gpu_q8(kt) or (kt == "bf16" and uses_gpu_bf16(kv_dim))
            v_gpu = is_gpu_q8(vt) or (vt == "bf16" and uses_gpu_bf16(kv_dim))
            o_gpu = is_gpu_q8(ot) or (ot == "bf16" and uses_gpu_bf16(d_model))

            for dt, m_val, gflag in ((qt, 2 * q_dim, q_gpu), (kt, kv_dim, k_gpu), (vt, kv_dim, v_gpu)):
                if gflag:
                    dispatches += 1
                    output_downloads += 1
                    if dt == "q8_0":
                        gpu_q8 += 1
                    else:
                        gpu_bf16 += 1
                else:
                    if dt == "bf16":
                        cpu_bf16 += 1
                    elif dt == "f16":
                        cpu_f16 += 1
                    else:
                        cpu_q8 += 1

            # Matching q35-block-inner grouping branch
            grp_cond = (
                qt == "q8_0" or (qt == "bf16" and bf16_grp and bf16_mode in ("strict", "qkv"))
                or kt == "q8_0" or (kt == "bf16" and bf16_grp and bf16_mode in ("strict", "qkv"))
            )
            if grouped and grp_cond:
                n_qkv_gpu = int(q_gpu) + int(k_gpu) + int(v_gpu)
                if n_qkv_gpu > 0:
                    cmd_bufs += 1
                    # Deduplicated upload when same dtype
                    dtypes_gpu = [d for d, f in ((qt, q_gpu), (kt, k_gpu), (vt, v_gpu)) if f]
                    runs = 1
                    for idx in range(1, len(dtypes_gpu)):
                        if dtypes_gpu[idx] != dtypes_gpu[idx - 1]:
                            runs += 1
                    input_uploads += runs
            elif grouped:
                # Overlaps V async if GPU
                if v_gpu:
                    cmd_bufs += 1
                    input_uploads += 1
                for dt, gflag in ((qt, q_gpu), (kt, k_gpu)):
                    if gflag:
                        cmd_bufs += 1
                        input_uploads += 1
            else:
                n_qkv_gpu = int(q_gpu) + int(k_gpu) + int(v_gpu)
                cmd_bufs += n_qkv_gpu
                input_uploads += n_qkv_gpu

            if o_gpu:
                dispatches += 1
                cmd_bufs += 1
                input_uploads += 1
                output_downloads += 1
                gpu_q8 += 1 if ot == "q8_0" else 0
                gpu_bf16 += 1 if ot == "bf16" else 0
            elif ot == "f16":
                cpu_f16 += 1
            elif ot == "bf16":
                cpu_bf16 += 1

            # FFN up/gate/down
            ut = ttype(f"blk.{b}.ffn_up.weight")
            gt = ttype(f"blk.{b}.ffn_gate.weight")
            dt = ttype(f"blk.{b}.ffn_down.weight")
            u_gpu = is_gpu_q8(ut)
            g_gpu = is_gpu_q8(gt)
            d_gpu = is_gpu_q8(dt)
            if u_gpu:
                gpu_q8 += 1; dispatches += 1; output_downloads += 1
            elif ut == "f16":
                cpu_f16 += 1
            if g_gpu:
                gpu_q8 += 1; dispatches += 1; output_downloads += 1
            elif gt == "f16":
                cpu_f16 += 1
            n_ug = int(u_gpu) + int(g_gpu)
            if n_ug > 0:
                if grouped:
                    cmd_bufs += 1
                    input_uploads += 1
                else:
                    cmd_bufs += n_ug
                    input_uploads += n_ug
            if d_gpu:
                gpu_q8 += 1; dispatches += 1; cmd_bufs += 1; input_uploads += 1; output_downloads += 1
            elif dt == "f16":
                cpu_f16 += 1

        for b in linear_layers:
            names = [
                ("attn_qkv", f"blk.{b}.attn_qkv.weight", conv_dim),
                ("attn_gate", f"blk.{b}.attn_gate.weight", value_dim),
                ("ssm_beta", f"blk.{b}.ssm_beta.weight", n_v),
                ("ssm_alpha", f"blk.{b}.ssm_alpha.weight", n_v),
            ]
            q8_pre = [n for n, tname, _ in names if ttype(tname) == "q8_0"]
            f16_pre = [n for n, tname, _ in names if ttype(tname) == "f16"]
            gpu_q8 += len(q8_pre)
            dispatches += len(q8_pre)
            output_downloads += len(q8_pre)
            cpu_f16 += len(f16_pre)
            if q8_pre:
                if grouped:
                    cmd_bufs += 1
                    input_uploads += 1
                else:
                    cmd_bufs += len(q8_pre)
                    input_uploads += len(q8_pre)
            ot = ttype(f"blk.{b}.ssm_out.weight")
            if ot == "q8_0":
                gpu_q8 += 1; dispatches += 1; cmd_bufs += 1; input_uploads += 1; output_downloads += 1
            elif ot == "f16":
                cpu_f16 += 1
            ut = ttype(f"blk.{b}.ffn_up.weight")
            gt = ttype(f"blk.{b}.ffn_gate.weight")
            dt = ttype(f"blk.{b}.ffn_down.weight")
            u_gpu = is_gpu_q8(ut)
            g_gpu = is_gpu_q8(gt)
            d_gpu = is_gpu_q8(dt)
            if u_gpu:
                gpu_q8 += 1; dispatches += 1; output_downloads += 1
            elif ut == "f16":
                cpu_f16 += 1
            if g_gpu:
                gpu_q8 += 1; dispatches += 1; output_downloads += 1
            elif gt == "f16":
                cpu_f16 += 1
            n_ug = int(u_gpu) + int(g_gpu)
            if n_ug > 0:
                if grouped:
                    cmd_bufs += 1
                    input_uploads += 1
                else:
                    cmd_bufs += n_ug
                    input_uploads += n_ug
            if d_gpu:
                gpu_q8 += 1; dispatches += 1; cmd_bufs += 1; input_uploads += 1; output_downloads += 1
            elif dt == "f16":
                cpu_f16 += 1

        # output.weight (when logits requested — once per decode step)
        out_name = "output.weight" if "output.weight" in tensors else "token_embd.weight"
        out_t = ttype(out_name)
        if out_t == "bf16" and uses_gpu_bf16(vocab):
            gpu_bf16 += 1; dispatches += 1; cmd_bufs += 1; input_uploads += 1; output_downloads += 1
        elif out_t == "q8_0":
            gpu_q8 += 1; dispatches += 1; cmd_bufs += 1; input_uploads += 1; output_downloads += 1
        elif out_t == "bf16":
            cpu_bf16 += 1
        elif out_t == "f16":
            cpu_f16 += 1

        return {
            "cmd_buffers_and_sync_waits": cmd_bufs,
            "dispatches": dispatches,
            "gpu_q8_projections": gpu_q8,
            "gpu_bf16_projections": gpu_bf16,
            "cpu_bf16_projections": cpu_bf16,
            "cpu_f16_projections": cpu_f16,
            "cpu_q8_projections": cpu_q8,
            "input_uploads": input_uploads,
            "output_downloads": output_downloads,
            "saved_waits_with_ffn_chain": len(ffn_all_q8_layers),
            "cmd_buffers_after_ffn_chain": cmd_bufs - len(ffn_all_q8_layers),
        }

    # Summarize projection tensor dtype breakdown
    trunk_proj_summary: dict[str, dict[str, Any]] = {}
    role_names = [
        ("full", "attn_q.weight"),
        ("full", "attn_k.weight"),
        ("full", "attn_v.weight"),
        ("full", "attn_output.weight"),
        ("linear", "attn_qkv.weight"),
        ("linear", "attn_gate.weight"),
        ("linear", "ssm_beta.weight"),
        ("linear", "ssm_alpha.weight"),
        ("linear", "ssm_out.weight"),
        ("all", "ffn_up.weight"),
        ("all", "ffn_gate.weight"),
        ("all", "ffn_down.weight"),
    ]
    for scope, suffix in role_names:
        blks = full_layers if scope == "full" else (linear_layers if scope == "linear" else list(range(n_trunk)))
        dt_counts = Counter(ttype(f"blk.{b}.{suffix}") for b in blks)
        sample_name = f"blk.{blks[0]}.{suffix}"
        trunk_proj_summary[suffix] = {
            "scope": scope,
            "layer_count": len(blks),
            "dtypes": dict(dt_counts),
            "dims_K_M": tdims(sample_name),
            "bytes_per_tensor_sample": tbytes(sample_name),
            "bytes_total": sum(tbytes(f"blk.{b}.{suffix}") for b in blks),
        }

    # Detailed operation catalog (matching exact forward execution order)
    def op_entry(
        op_id: str,
        stage: str,
        word: str,
        scope: str,
        count_per_tok: int,
        inputs: list[str],
        outputs: list[str],
        shape_note: str,
        dtype: str,
        backend_cur: str,
        contract: str,
        mutable_state: str,
        raw_deps: list[str],
        war_waw_deps: list[str],
        cpu_vis: str,
        sync_kind: str,
        deferred_compat: str,
        b1_bytes_io: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        return {
            "id": op_id,
            "stage": stage,
            "forth_word": word,
            "scope": scope,
            "count_per_token": count_per_tok,
            "inputs": inputs,
            "outputs": outputs,
            "shape": shape_note,
            "dtype": dtype,
            "current_backend": backend_cur,
            "numerical_contract": contract,
            "mutable_state": mutable_state,
            "read_after_write_deps": raw_deps,
            "war_waw_deps": war_waw_deps,
            "cpu_visibility": cpu_vis,
            "host_sync": sync_kind,
            "deferred_gpu_compatible": deferred_compat,
            "b1_bytes_io": b1_bytes_io or {},
        }

    n_full = len(full_layers)
    n_lin = len(linear_layers)
    out_tensor = "output.weight" if "output.weight" in tensors else "token_embd.weight"
    out_dtype = ttype(out_tensor)
    tok_dtype = ttype("token_embd.weight")

    ops = [
        op_entry(
            "embed_lookup", "model_entry", "q35m-embedding", "1/token", 1,
            ["token_id", f"token_embd.weight ({tok_dtype})"], ["q35m-x"],
            f"[B, {d_model}]", f"{tok_dtype} -> F32", "CPU (scalar dequant)",
            "exact row decode", "none (reads immutable mmap)",
            ["token_id (host)"], ["overwrites q35m-x / q35b-xa"],
            "none unless layer hook", "none (CPU origin)", "high (trivial GPU gather kernel)",
            {"out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "full_attn_norm", "full_block", "op-rmsnorm", f"{n_full} full layers", n_full,
            ["inp", "attn_norm.weight (F32)"], ["q35-b-xnorm"],
            f"[B, {d_model}]", "F32", "CPU ARM64 NEON (binary64 sum)",
            "TIER-SCALAR / binary64 left-to-right", "none",
            ["prev_layer.out"], ["reuses q35-b-xnorm"],
            "none", "impl-imposed before GPU QKV upload", "high (exact certified kernel or ordered warp sum)",
            {"in_f32": f32_bytes(d_model), "out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "full_quant_xnorm_q8", "full_block", "op-quant-q8_0 / -batch", f"{n_full} full layers (when Q/K/V is Q8_0)",
            sum(1 for b in full_layers if any(ttype(f"blk.{b}.{s}") == "q8_0" for s in ("attn_q.weight", "attn_k.weight", "attn_v.weight"))),
            ["q35-b-xnorm"], ["q35-b-q8"],
            f"[B, {d_model}] -> [B, {d_model // 32}*34B]", "F32 -> Q8_0", "CPU ARM64 NEON",
            "bit-exact Q8_0 RNE", "none (shared scratch)",
            ["full_attn_norm"], ["overwrites q35-b-q8"],
            "none", "impl-imposed upload barrier", "high (quantize_f32_q8_0_exact)",
            {"in_f32": f32_bytes(d_model), "out_q8": q8_row_bytes(d_model)},
        ),
        op_entry(
            "full_q_proj", "full_block", "q35-gemv-shared / q35-gemm-shared", f"{n_full} full layers", n_full,
            ["attn_q.weight", "xnorm (F32 or Q8_0)"], ["q35-b-qg"],
            f"W=[{2*q_dim}, {d_model}], Y=[B, {2*q_dim}]", str(trunk_proj_summary["attn_q.weight"]["dtypes"]),
            "Metal BF16 a6_cert (auto B>=16, strict all) / CPU R002 BF16 / Metal Q8_0",
            "TIER-FUSED2 (BF16) / TIER-METAL-FUSED2-EXP (Q8_0)", "none (immutable mmap)",
            ["full_attn_norm", "full_quant_xnorm_q8"], ["reuses q35-b-qg"],
            "none", "impl-imposed wait (grouped with K,V when eligible)", "high (already on Metal)",
            {"out_f32": f32_bytes(2 * q_dim)},
        ),
        op_entry(
            "full_k_proj", "full_block", "q35-gemv-shared / q35-gemm-shared", f"{n_full} full layers", n_full,
            ["attn_k.weight", "xnorm (F32 or Q8_0)"], ["q35-b-k"],
            f"W=[{kv_dim}, {d_model}], Y=[B, {kv_dim}]", str(trunk_proj_summary["attn_k.weight"]["dtypes"]),
            "Metal BF16 (strict) / CPU R002 BF16 (auto) / Metal Q8_0",
            "TIER-FUSED2 (BF16) / TIER-METAL-FUSED2-EXP (Q8_0)", "none",
            ["full_attn_norm", "full_quant_xnorm_q8"], ["reuses q35-b-k"],
            "none", "impl-imposed wait (grouped with Q,V when eligible)", "high (already on Metal)",
            {"out_f32": f32_bytes(kv_dim)},
        ),
        op_entry(
            "full_v_proj", "full_block", "q35-gemv-shared / q35-gemm-shared", f"{n_full} full layers", n_full,
            ["attn_v.weight", "xnorm (F32 or Q8_0)"], ["q35-b-v"],
            f"W=[{kv_dim}, {d_model}], Y=[B, {kv_dim}]", str(trunk_proj_summary["attn_v.weight"]["dtypes"]),
            "Metal BF16 (strict) / CPU R002 BF16 (auto) / Metal Q8_0",
            "TIER-FUSED2 (BF16) / TIER-METAL-FUSED2-EXP (Q8_0)", "none",
            ["full_attn_norm", "full_quant_xnorm_q8"], ["reuses q35-b-v"],
            "none", "impl-imposed wait before KV write", "high (already on Metal)",
            {"out_f32": f32_bytes(kv_dim)},
        ),
        op_entry(
            "full_qk_split_norm_rope", "full_block", "q35-copy + op-rmsnorm + q35-rope-neox", f"{n_full} full layers", n_full,
            ["q35-b-qg", "q35-b-k", "attn_q_norm.weight", "attn_k_norm.weight", "pos"],
            ["q35-b-q", "q35-b-gate", "q35-b-k"],
            f"Q=[B,{n_head},{hd}], K=[B,{n_kv},{hd}], n_rot={n_rot}", "F32", "CPU (Forth scalar RoPE + NEON norm)",
            "binary64 fsincos / RMSNorm", "none",
            ["full_q_proj", "full_k_proj"], ["in-place Q/K"],
            "none", "none (CPU today)", "medium (needs exact fsincos/binary64 parity or new contract)",
            {"q_f32": f32_bytes(q_dim), "k_f32": f32_bytes(kv_dim)},
        ),
        op_entry(
            "full_kv_write_and_gqa", "full_block", "q35-write-kv + op-attn-cached", f"{n_full} full layers", n_full,
            ["q35-b-q", "q35-b-k", "q35-b-v", "KV cache [n_full, cap, kv_dim]"],
            ["q35-b-attn", "KV cache updated"],
            f"Q=[{n_head},{hd}], KV=[<=cap,{n_kv},{hd}]", "F32", "CPU (ARM64 NEON / Forth)",
            "binary64 softmax/accum", "KV cache (q35-k-base, q35-v-base, q35-pos-base)",
            ["full_qk_split_norm_rope", "full_v_proj", "KV[0..pos-1]"], ["writes KV[pos]"],
            "none", "none (CPU today)", "medium (requires GPU KV state ownership + binary64/certified attn)",
            {"attn_out_f32": f32_bytes(q_dim)},
        ),
        op_entry(
            "full_sigmoid_gate", "full_block", "op-sigmoid-mul + q35-attn-gate-hook", f"{n_full} full layers", n_full,
            ["q35-b-attn", "q35-b-gate"], ["q35-b-gated"],
            f"[B, {q_dim}]", "F32", "CPU ARM64 NEON",
            "binary64 exp + mul", "none",
            ["full_kv_write_and_gqa", "full_qk_split_norm_rope"], ["reuses q35-b-gated"],
            "optional q35-attn-gate-hook", "impl-imposed if hook active", "high (trivial after GPU attn)",
            {"out_f32": f32_bytes(q_dim)},
        ),
        op_entry(
            "full_attn_output_proj", "full_block", "q35-gemv / q35-gemm", f"{n_full} full layers", n_full,
            ["attn_output.weight", "q35-b-gated (Q8_0)"], ["q35-b-attnout"],
            f"W=[{d_model}, {q_dim}], Y=[B, {d_model}]", str(trunk_proj_summary["attn_output.weight"]["dtypes"]),
            "Metal Q8_0 (when Q8_0) / CPU", "TIER-METAL-FUSED2-EXP (Q8_0)", "none",
            ["full_sigmoid_gate", "quant(q35-b-gated)"], ["reuses q35-b-attnout"],
            "none", "impl-imposed wait before CPU residual add", "high (already on Metal)",
            {"in_q8": q8_row_bytes(q_dim), "out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "lin_attn_norm", "linear_block", "op-rmsnorm", f"{n_lin} linear layers", n_lin,
            ["inp", "attn_norm.weight (F32)"], ["q35r-b-xnorm"],
            f"[B, {d_model}]", "F32", "CPU ARM64 NEON",
            "TIER-SCALAR / binary64 left-to-right", "none",
            ["prev_layer.out"], ["reuses q35r-b-xnorm"],
            "none", "impl-imposed before GPU upload", "high (future R003.F.4B)",
            {"in_f32": f32_bytes(d_model), "out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "lin_pre_projections", "linear_block", "q35-gemv-shared / q35-gemm-shared", f"{n_lin} linear layers", n_lin,
            ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "q35r-b-xnorm"],
            ["q35r-b-qkv", "q35r-b-z", "q35r-b-beta", "q35r-b-alpha"],
            f"qkv=[{conv_dim},{d_model}], gate=[{value_dim},{d_model}], beta/alpha=[{n_v},{d_model}]",
            str(trunk_proj_summary["attn_qkv.weight"]["dtypes"]),
            "Metal Q8_0 (grouped) + CPU F16 (0.8B only)", "TIER-METAL-FUSED2-EXP (Q8_0)", "none",
            ["lin_attn_norm", "quant(q35r-b-xnorm)"], ["reuses q35r-b-qkv/z/beta/alpha"],
            "none", "impl-imposed wait before CPU conv/DeltaNet", "high (already on Metal for Q8_0)",
            {"in_q8": q8_row_bytes(d_model), "out_f32": f32_bytes(conv_dim + value_dim + 2 * n_v)},
        ),
        op_entry(
            "lin_gates_conv_l2", "linear_block", "op-ssm-sigmoid + op-ssm-gate + op-ssm-conv + op-ssm-l2", f"{n_lin} linear layers", n_lin,
            ["q35r-b-qkv", "q35r-b-beta", "q35r-b-alpha", "ssm_dt.bias", "ssm_a", "ssm_conv1d.weight", "conv_hist"],
            ["q35r-b-g", "q35r-b-conv", "q35r-b-newhist", "q35r-b-q", "q35r-b-k", "q35r-b-v"],
            f"conv=[{conv_dim}, k={conv_k}], q/k=[{key_dim}], v=[{value_dim}]", "F32", "CPU (Forth / NEON)",
            "binary64 exp/log/silu/l2", "conv history [n_linear, conv_dim, k-1]",
            ["lin_pre_projections", "conv_hist[t-1]"], ["updates conv_hist"],
            "optional q35r-conv-hook", "impl-imposed if hook active", "medium (requires GPU conv state + exact SiLU/softplus/L2)",
            {"conv_f32": f32_bytes(conv_dim)},
        ),
        op_entry(
            "lin_deltanet", "linear_block", "op-ssm-delta", f"{n_lin} linear layers", n_lin,
            ["q35r-b-q", "q35r-b-k", "q35r-b-v", "q35r-b-decay (F64)", "q35r-b-beta", "rec_state"],
            ["q35r-b-attn", "rec_state updated"],
            f"state=[{n_v},{s_k},{s_k}] F32", "F32 state / F64 decay", "CPU (ARM64 NEON / Forth)",
            "binary64 decay & accum", "DeltaNet state [n_linear, n_v, s_k, s_k]",
            ["lin_gates_conv_l2", "rec_state[t-1]"], ["in-place rec_state update"],
            "none", "none (CPU today)", "medium (requires GPU state ownership; high decode impact)",
            {"state_per_layer_b": f32_bytes(n_v * s_k * s_k), "out_f32": f32_bytes(value_dim)},
        ),
        op_entry(
            "lin_gate_norm_outproj", "linear_block", "q35r-gate-out + ssm_out.weight", f"{n_lin} linear layers", n_lin,
            ["q35r-b-attn", "ssm_norm.weight", "q35r-b-z", "ssm_out.weight"],
            ["q35r-b-out"],
            f"W_out=[{d_model}, {value_dim}], Y=[B, {d_model}]", str(trunk_proj_summary["ssm_out.weight"]["dtypes"]),
            "CPU norm+SiLU -> Metal Q8_0 ssm_out", "binary64 SiLU / TIER-METAL-FUSED2-EXP (Q8_0)", "none",
            ["lin_deltanet", "lin_pre_projections(z)"], ["reuses q35r-b-out"],
            "none", "impl-imposed wait before CPU residual add", "high (already on Metal for ssm_out)",
            {"in_q8": q8_row_bytes(value_dim), "out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "res_add_and_post_norm", "both_blocks", "op-vec-add + op-rmsnorm", f"{n_trunk} trunk layers", n_trunk,
            ["inp", "attn_out / ssm_out", "post_attention_norm.weight"],
            ["res", "post"],
            f"[B, {d_model}]", "F32", "CPU ARM64 NEON",
            "binary64 add & RMSNorm", "none",
            ["full_attn_output_proj / lin_gate_norm_outproj"], ["reuses res, post"],
            "none", "impl-imposed before GPU FFN upload", "high (future R003.F.4B)",
            {"in_f32": f32_bytes(d_model), "out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "ffn_quant_post", "both_blocks (R003.F.4A target)", "op-quant-q8_0 / -batch", f"{len(ffn_all_q8_layers)}/{n_trunk} all-Q8_0 FFN layers", len(ffn_all_q8_layers),
            ["post (F32)"], ["post_q8 (Q8_0)"],
            f"[B, {d_model}] -> [B, {q8_row_bytes(d_model)}B]", "F32 -> Q8_0", "CPU NEON (graph=0) / Metal exact (graph=1)",
            "bit-exact Q8_0 RNE", "none (GPU arena slot-in-q8)",
            ["res_add_and_post_norm"], ["overwrites slot-in-q8"],
            "none", "eliminated upload when fused with FFN chain", "IMPLEMENTED in R003.F.4A",
            {"in_f32": f32_bytes(d_model), "out_q8": q8_row_bytes(d_model)},
        ),
        op_entry(
            "ffn_up_gate_proj", "both_blocks (R003.F.4A target)", "q35-gemv-shared / q35-gemm-shared", f"{len(ffn_all_q8_layers)}/{n_trunk} all-Q8_0 FFN layers", len(ffn_all_q8_layers) * 2,
            ["ffn_up.weight", "ffn_gate.weight", "post_q8"],
            ["up (F32)", "gate (F32)"],
            f"W=[{d_ff}, {d_model}] x2, Y=[B, {d_ff}] x2", str(trunk_proj_summary["ffn_up.weight"]["dtypes"]),
            "Metal Q8_0 (grouped)", "TIER-METAL-FUSED2-EXP", "none",
            ["ffn_quant_post"], ["GPU arena slot-up, slot-gate"],
            "none", "ELIMINATED in R003.F.4A (stays GPU-resident!)", "IMPLEMENTED in R003.F.4A",
            {"out_f32_both": f32_bytes(d_ff) * 2},
        ),
        op_entry(
            "ffn_silu_mul", "both_blocks (R003.F.4A target)", "op-silu-mul + q35-ffn-act-hook", f"{len(ffn_all_q8_layers)}/{n_trunk} all-Q8_0 FFN layers", len(ffn_all_q8_layers),
            ["gate (F32)", "up (F32)"], ["swiglu (F32)"],
            f"[B, {d_ff}]", "F32", "CPU NEON (graph=0) / Metal exact (graph=1)",
            "bit-exact binary64 exp+div+mul", "none (GPU arena slot-swiglu)",
            ["ffn_up_gate_proj"], ["GPU arena slot-swiglu"],
            "optional q35-ffn-act-hook / gx-obs / gx-int", "ONLY when hook/obs/int targets (blk,pos)", "IMPLEMENTED in R003.F.4A",
            {"in_f32_both": f32_bytes(d_ff) * 2, "out_f32": f32_bytes(d_ff)},
        ),
        op_entry(
            "ffn_quant_swiglu", "both_blocks (R003.F.4A target)", "op-quant-q8_0 / -batch", f"{len(ffn_all_q8_layers)}/{n_trunk} all-Q8_0 FFN layers", len(ffn_all_q8_layers),
            ["swiglu (F32)"], ["swiglu_q8 (Q8_0)"],
            f"[B, {d_ff}] -> [B, {q8_row_bytes(d_ff)}B]", "F32 -> Q8_0", "CPU NEON (graph=0) / Metal exact (graph=1)",
            "bit-exact Q8_0 RNE", "none (GPU arena slot-swiglu-q8)",
            ["ffn_silu_mul"], ["GPU arena slot-swiglu-q8"],
            "none", "ELIMINATED in R003.F.4A (stays GPU-resident!)", "IMPLEMENTED in R003.F.4A",
            {"in_f32": f32_bytes(d_ff), "out_q8": q8_row_bytes(d_ff)},
        ),
        op_entry(
            "ffn_down_proj", "both_blocks (R003.F.4A target)", "q35-gemv / q35-gemm", f"{len(ffn_all_q8_layers)}/{n_trunk} all-Q8_0 FFN layers", len(ffn_all_q8_layers),
            ["ffn_down.weight", "swiglu_q8"], ["down (F32)"],
            f"W=[{d_model}, {d_ff}], Y=[B, {d_model}]", str(trunk_proj_summary["ffn_down.weight"]["dtypes"]),
            "Metal Q8_0", "TIER-METAL-FUSED2-EXP", "none",
            ["ffn_quant_swiglu"], ["GPU arena slot-out -> host down"],
            "none", "1 sync wait at end of FFN chain (reads back down)", "IMPLEMENTED in R003.F.4A",
            {"out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "final_residual_and_layer_hook", "both_blocks", "op-vec-add + q35m-layer-hook", f"{n_trunk} trunk layers", n_trunk,
            ["res", "down"], ["out"],
            f"[B, {d_model}]", "F32", "CPU ARM64 NEON",
            "binary64 add", "none",
            ["ffn_down_proj"], ["writes layer output"],
            "optional q35m-layer-hook", "none (CPU today)", "high (future R003.F.4B)",
            {"out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "output_norm", "model_head", "q35m-final-norm", "1/request (prefill last) & 1/decode", 1,
            ["q35m-x", "output_norm.weight (F32)"], ["q35m-x"],
            f"[{d_model}]", "F32", "CPU ARM64 NEON",
            "TIER-SCALAR / binary64 left-to-right", "none",
            [f"blk.{n_trunk-1}.out"], ["in-place q35m-x"],
            "none", "impl-imposed before output.weight upload", "high (future R003.F.4B)",
            {"in_f32": f32_bytes(d_model), "out_f32": f32_bytes(d_model)},
        ),
        op_entry(
            "output_proj", "model_head", "q35m-logits", "1/request (prefill last) & 1/decode", 1,
            [f"{out_tensor} ({out_dtype})", "q35m-x"], ["cgen-logits-buf"],
            f"W=[{vocab}, {d_model}], Y=[{vocab}]", out_dtype,
            "Metal BF16 a6_cert (27B auto/strict) / Metal Q8_0 (0.8B)",
            "TIER-FUSED2 (BF16) / TIER-METAL-FUSED2-EXP (Q8_0)", "none",
            ["output_norm"], ["writes cgen-logits-buf"],
            "logits consumed by host sampler", "TRUE host sync if CPU samples", "high (already on Metal)",
            {"out_f32": f32_bytes(vocab)},
        ),
        op_entry(
            "logit_sampling", "model_head", "op-select-token", "1/decode step", 1,
            ["cgen-logits-buf"], ["next_tok"],
            f"[{vocab}] -> 1 token ID", "F32 -> int64", "CPU Forth",
            "deterministic greedy / seeded PRNG", "PRNG state (sampler)",
            ["output_proj"], ["writes cgen-out-ids"],
            "TRUE CPU visibility (emitted token, stop check, host streaming)", "TRUE host sync point", "optional GPU argmax (still returns 1 int64)",
            {"in_f32": f32_bytes(vocab)},
        ),
    ]

    # Traffic saved by GPU-resident FFN chain
    ffn_n = len(ffn_all_q8_layers)
    b1_down_saved = ffn_n * (f32_bytes(d_ff) * 2)  # up + gate no longer downloaded
    b1_up_saved = ffn_n * q8_row_bytes(d_ff)       # swiglu_q8 no longer uploaded
    b1_post_saved_f32_vs_q8 = ffn_n * (q8_row_bytes(d_model) - f32_bytes(d_model))  # upload post f32 instead of q8 (slightly larger per tok, no CPU quant!)
    b32_down_saved = b1_down_saved * 32
    b32_up_saved = b1_up_saved * 32

    modes = {}
    if key == "qwen38_27b":
        modes = {
            "bf16_off_grouped": count_sync_for_mode("off", True, True),
            "bf16_auto_grouped": count_sync_for_mode("auto", True, True),
            "bf16_output_grouped": count_sync_for_mode("output", True, True),
            "bf16_strict_grp1": count_sync_for_mode("strict", True, True),
            "bf16_strict_grp0": count_sync_for_mode("strict", False, True),
            "bf16_off_sync": count_sync_for_mode("off", False, False),
        }
    else:
        modes = {
            "grouped": count_sync_for_mode("auto", True, True),
            "sync": count_sync_for_mode("auto", False, False),
        }

    return {
        "model_key": key,
        "file_size_bytes": g.file_size,
        "dimensions": {
            "trunk_layers": n_trunk,
            "full_layers": n_full,
            "linear_layers": n_lin,
            "nextn_mtp_layers": nextn,
            "d_model": d_model,
            "d_ff": d_ff,
            "n_head": n_head,
            "n_kv": n_kv,
            "head_dim": hd,
            "n_rot": n_rot,
            "q_dim": q_dim,
            "kv_dim": kv_dim,
            "ssm_state_size": s_k,
            "ssm_group_count": n_k,
            "ssm_dt_rank": n_v,
            "ssm_conv_kernel": conv_k,
            "ssm_key_dim": key_dim,
            "ssm_value_dim": value_dim,
            "ssm_conv_dim": conv_dim,
            "vocab_size": vocab,
        },
        "ffn_all_q8_layer_count": len(ffn_all_q8_layers),
        "ffn_all_q8_full_count": len(ffn_all_q8_full),
        "ffn_all_q8_linear_count": len(ffn_all_q8_linear),
        "ffn_all_q8_layers": ffn_all_q8_layers,
        "ffn_mixed_layers": ffn_mixed_layers,
        "trunk_projection_summary": trunk_proj_summary,
        "head_and_embed": {
            "token_embd": {"type": tok_dtype, "dims": tdims("token_embd.weight"), "bytes": tbytes("token_embd.weight")},
            "output_weight": {"name": out_tensor, "type": out_dtype, "dims": tdims(out_tensor), "bytes": tbytes(out_tensor)},
        },
        "per_decode_token_sync_counts": modes,
        "ffn_chain_transfer_savings": {
            "eligible_layers": ffn_n,
            "b1_download_eliminated_bytes": b1_down_saved,
            "b1_upload_swiglu_q8_eliminated_bytes": b1_up_saved,
            "b1_post_f32_vs_q8_upload_delta_bytes": b1_post_saved_f32_vs_q8,
            "b32_download_eliminated_bytes": b32_down_saved,
            "b32_upload_swiglu_q8_eliminated_bytes": b32_up_saved,
        },
        "operations": ops,
    }


def main() -> int:
    EVID.mkdir(parents=True, exist_ok=True)
    result = {
        "assignment": "R003.F.4A",
        "milestone": 1,
        "parser": "tests/gguf_ref.py (read-only header/directory scan)",
        "models": {},
    }
    for key, path in MODELS.items():
        if not path.exists():
            print(f"ERROR: missing model {path}", file=sys.stderr)
            return 1
        info = analyze_model(key, path)
        result["models"][key] = info
        print(f"=== {key} ===")
        print(f"  trunk={info['dimensions']['trunk_layers']} (full={info['dimensions']['full_layers']}, linear={info['dimensions']['linear_layers']})")
        print(f"  ffn_all_q8={info['ffn_all_q8_layer_count']}/{info['dimensions']['trunk_layers']} (full={info['ffn_all_q8_full_count']}, lin={info['ffn_all_q8_linear_count']})")
        for mname, mdata in info["per_decode_token_sync_counts"].items():
            print(f"  {mname:22s}: cmds={mdata['cmd_buffers_and_sync_waits']:3d} dispatches={mdata['dispatches']:3d} q8={mdata['gpu_q8_projections']:3d} bf16_gpu={mdata['gpu_bf16_projections']:2d} bf16_cpu={mdata['cpu_bf16_projections']:2d} f16_cpu={mdata['cpu_f16_projections']:2d} -> after_ffn={mdata['cmd_buffers_after_ffn_chain']:3d}")
        sv = info["ffn_chain_transfer_savings"]
        print(f"  FFN chain B=1  eliminated: dl={sv['b1_download_eliminated_bytes']/1e6:.2f} MB, ul_swiglu_q8={sv['b1_upload_swiglu_q8_eliminated_bytes']/1e6:.2f} MB")
        print(f"  FFN chain B=32 eliminated: dl={sv['b32_download_eliminated_bytes']/1e6:.2f} MB, ul_swiglu_q8={sv['b32_upload_swiglu_q8_eliminated_bytes']/1e6:.2f} MB")

    out_path = EVID / "operation-inventory.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
