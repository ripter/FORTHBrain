#!/usr/bin/env python3
"""R003.G.1 — Build whole-engine operation-category profile from raw runs.

Combines:
  - whole-model profile logs (timeline summary, CPU stage timers, per-kernel
    host dispatch counts from the diagnostic bridge)
  - isolated production-kernel timings at real 27B shapes/weights
  - model architecture counts and context-length scaling
to attribute 27B prefill/decode GPU execution to operation categories and
reconcile against measured GPU active and complete request time.
All category figures are estimates from isolated kernels + measured counts;
GPU execution time and blocking waits are never added together.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
PDIR = EV / "profile"
ISO_PATH = EV / "isolated-kernels.json"
RUNS_PATH = EV / "whole-engine-profile-runs.json"
OUT_PATH = EV / "whole-engine-profile.json"

CATEGORIES = [
    ("projection_q8", "Projection: Q8_0 GEMV/batched GEMM"),
    ("projection_bf16_qkv", "Projection: BF16 Q/K/V"),
    ("projection_bf16_output", "Projection: BF16 output"),
    ("projection_activation_quant", "Projection: activation quantization"),
    ("recurrent_conv1d", "Recurrent: Conv1D + history commit"),
    ("recurrent_delta", "Recurrent: DeltaNet state update"),
    ("recurrent_output_projection", "Recurrent: DeltaNet output projection"),
    ("recurrent_norm", "Recurrent: L2 + head normalization"),
    ("recurrent_gating", "Recurrent: sigmoid/gate/decay/output gating"),
    ("attention_qk_norm", "Full attention: Q/K normalization"),
    ("attention_rope", "Full attention: RoPE"),
    ("attention_kv_write", "Full attention: KV-cache writes"),
    ("attention_scores", "Full attention: attention scores"),
    ("attention_softmax", "Full attention: softmax (max/exp/norm)"),
    ("attention_value_accum", "Full attention: value accumulation"),
    ("attention_gate", "Full attention: attention gating"),
    ("shared_rmsnorm", "Shared: RMSNorm"),
    ("shared_residual", "Shared: residual additions"),
    ("shared_swiglu", "Shared: SwiGLU"),
    ("shared_embedding_logits", "Shared: embedding and final-logit handling (host-side)"),
]


def parse_prof(line: str, prefix: str = "PROF ") -> dict:
    out = {}
    idx = line.find(prefix)
    if idx < 0:
        return out
    for tok in line[idx + len(prefix):].strip().split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        if k in ("label", "backend", "bf16", "graph", "ids"):
            out[k] = v
            continue
        try:
            out[k] = int(v)
        except ValueError:
            out[k] = v
    return out


def parse_kprof(text: str) -> dict[str, dict]:
    out = {}
    active = False
    for ln in text.splitlines():
        if ln.startswith("KPROF_BEGIN"):
            active = True
            continue
        if ln.startswith("KPROF_END"):
            active = False
            continue
        if not active or not ln.startswith("KPROF "):
            continue
        kv = {}
        for tok in ln[len("KPROF "):].split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    kv[k] = int(v)
                except ValueError:
                    kv[k] = v
        if "name" in kv:
            out[kv["name"]] = {"dispatches": kv.get("dispatches", 0),
                               "threads": kv.get("threads", 0)}
    return out


def load_profile_log(name: str) -> tuple[dict, dict[str, dict], str]:
    p = PDIR / f"{name}.log"
    txt = p.read_text()
    prof = {}
    for ln in txt.splitlines():
        if ln.startswith("PROF "):
            prof = parse_prof(ln)
    kp = parse_kprof(txt)
    return prof, kp, txt


def iso_index() -> dict[tuple[str, str], dict]:
    doc = json.loads(ISO_PATH.read_text())
    idx = {}
    for r in doc["rows"]:
        idx[(r["category"], r["name"])] = r
    return idx


def interp_b(t1: float, t32: float, B: int) -> float:
    if B <= 1:
        return t1
    if B >= 32:
        return t32
    return t1 + (t32 - t1) * (B - 1) / 31.0


def interp_L(points: list[tuple[int, float]], L: int) -> float:
    pts = sorted(points)
    if L <= pts[0][0]:
        return pts[0][1]
    if L >= pts[-1][0]:
        return pts[-1][1]
    for (l0, t0), (l1, t1) in zip(pts, pts[1:]):
        if l0 <= L <= l1:
            if l1 == l0:
                return t0
            return t0 + (t1 - t0) * (L - l0) / (l1 - l0)
    return pts[-1][1]


class Estimator:
    def __init__(self, iso: dict):
        self.iso = iso
        self.need = [
            ("projection_q8_gemv", "linear_attn_qkv_B1"),
            ("projection_q8_gemm", "linear_attn_qkv_B32"),
            ("projection_bf16_gemv", "full_attn_q_B1"),
            ("projection_bf16_gemm", "full_attn_q_B32"),
        ]
        # collect families explicitly below
        self.lexp = {}
        for L in (55, 166, 547, 1352):
            self.lexp[L] = {
                "scores": self.g("attention_scores", f"scores_L{L}_B1"),
                "smax": self.g("attention_softmax", f"smax_L{L}_B1"),
                "sexp": self.g("attention_softmax", f"sexp_L{L}_B1"),
                "snorm": self.g("attention_softmax", f"snorm_L{L}_B1"),
                "vsum": self.g("attention_vsum", f"vsum_L{L}_B1"),
            }
        self.prefill_attn_ref = {
            "scores": self.g("attention_scores", "scores_B32_slot128"),
            "smax": self.g("attention_softmax", "smax_B32_slot128"),
            "sexp": self.g("attention_softmax", "sexp_B32_slot128"),
            "snorm": self.g("attention_softmax", "snorm_B32_slot128"),
            "vsum": self.g("attention_vsum", "vsum_B32_slot128"),
        }
        self.prev_work = 32 * (128 + 1) + 32 * 31 / 2  # 4624

    def g(self, cat: str, name: str) -> float:
        r = self.iso.get((cat, name))
        if not r:
            raise KeyError(f"missing isolated row {cat}/{name}")
        return r["gpu_ms_median"]

    def pair(self, cat1: str, name1: str, cat32: str, name32: str, B: int) -> float:
        return interp_b(self.g(cat1, name1), self.g(cat32, name32), B)

    def q8_time(self, fam: str, B: int) -> float:
        if B <= 1:
            return self.g("projection_q8_gemv", f"{fam}_B1")
        t32 = self.g("projection_q8_gemm", f"{fam}_B32")
        if B >= 32:
            return t32
        if B >= 4:
            return t32 * (math.ceil(B / 4) / 8.0)
        return t32 / 8.0

    def bf16_qkv_time(self, fam: str, B: int) -> float:
        if B >= 16:
            t32 = self.g("projection_bf16_gemm", f"{fam}_B32")
            return t32 * (B / 32.0)
        t1 = self.g("projection_bf16_gemv", f"{fam}_B1")
        return t1 * B

    def fixed_forward(self, B: int, include_output: bool = False) -> dict[str, float]:
        out = {k: 0.0 for k, _ in CATEGORIES}
        # Q8 families: count per forward on 27B trunk
        q8fam = [
            ("projection_q8", "linear_attn_qkv", 48),
            ("projection_q8", "linear_attn_gate", 48),
            ("projection_q8", "linear_ssm_beta", 48),
            ("projection_q8", "linear_ssm_alpha", 48),
            ("recurrent_output_projection", "linear_ssm_out", 48),
            ("projection_q8", "linear_ffn_up", 64),
            ("projection_q8", "linear_ffn_gate", 64),
            ("projection_q8", "linear_ffn_down", 64),
            ("projection_q8", "full_attn_output", 16),
        ]
        for cat, fam, cnt in q8fam:
            out[cat] += cnt * self.q8_time(fam, B)
        # BF16 Q/K/V projections (output.weight only once at final logits)
        for fam, cnt in (("full_attn_q", 16), ("full_attn_k", 16), ("full_attn_v", 16)):
            out["projection_bf16_qkv"] += cnt * self.bf16_qkv_time(fam, B)
        if include_output:
            out["projection_bf16_output"] += self.g("projection_bf16_gemv", "output_logits_B1")
        # Activation quantization
        for label, cnt in (("d", 112), ("qdim", 64), ("ff", 64)):
            t = self.pair("projection_activation_quant", f"quant_f32_q8_{label}_B1",
                          "projection_activation_quant", f"quant_f32_q8_{label}_B32", B)
            out["projection_activation_quant"] += cnt * t
        # Recurrent
        def fp(cat: str, base: str, cnt: int):
            return cnt * self.pair(cat, f"{base}_B1", cat, f"{base}_B32", B)
        out["recurrent_conv1d"] += fp("recurrent_conv1d", "ssm_conv1d", 48)
        out["recurrent_conv1d"] += fp("recurrent_conv1d", "ssm_commit_hist", 48)
        out["recurrent_delta"] += fp("recurrent_delta", "ssm_delta", 48)
        out["recurrent_norm"] += fp("recurrent_norm", "rmsnorm_head", 48)
        out["recurrent_norm"] += fp("recurrent_norm", "ssm_l2_norm", 48)
        out["recurrent_gating"] += fp("recurrent_sigmoid", "ssm_sigmoid", 48)
        out["recurrent_gating"] += fp("recurrent_gating", "ssm_gate_decay", 48)
        out["recurrent_gating"] += fp("recurrent_gating", "silu_qdim", 48)
        # Shared
        # RMSNorm: 128 layer norms (rows=B) + 1 final output norm (rows=1)
        t_rm_B = self.pair("shared_rmsnorm", "rmsnorm_f32_exact_B1",
                           "shared_rmsnorm", "rmsnorm_f32_exact_B32", B)
        t_rm_1 = self.g("shared_rmsnorm", "rmsnorm_f32_exact_B1")
        out["shared_rmsnorm"] += 128 * t_rm_B + (1 * t_rm_1 if include_output else 0.0)
        out["shared_residual"] += fp("shared_residual", "vec_add_f32_exact", 128)
        out["shared_swiglu"] += fp("shared_swiglu", "silu_mul_f32_exact", 64)
        # Full attention fixed-shape
        out["attention_qk_norm"] += 16 * self.pair(
            "attention_qk_norm", "attn_qnorm_B1", "attention_qk_norm", "attn_qnorm_B32", B)
        out["attention_qk_norm"] += 16 * self.pair(
            "attention_qk_norm", "attn_knorm_B1", "attention_qk_norm", "attn_knorm_B32", B)
        out["attention_rope"] += 16 * self.pair(
            "attention_rope", "attn_rope_q_B1", "attention_rope", "attn_rope_q_B32", B)
        out["attention_rope"] += 16 * self.pair(
            "attention_rope", "attn_rope_k_B1", "attention_rope", "attn_rope_k_B32", B)
        out["attention_kv_write"] += fp("attention_kv_write", "attn_kvwrite", 16)
        out["attention_gate"] += fp("attention_gate", "attn_gate", 16)
        return out

    def decode_forward(self, L: int) -> dict[str, float]:
        out = self.fixed_forward(1, include_output=True)
        pts_scores = [(L0, self.lexp[L0]["scores"]) for L0 in self.lexp]
        pts_smax = [(L0, self.lexp[L0]["smax"]) for L0 in self.lexp]
        pts_sexp = [(L0, self.lexp[L0]["sexp"]) for L0 in self.lexp]
        pts_snorm = [(L0, self.lexp[L0]["snorm"]) for L0 in self.lexp]
        pts_vsum = [(L0, self.lexp[L0]["vsum"]) for L0 in self.lexp]
        out["attention_scores"] += 16 * interp_L(pts_scores, L)
        out["attention_softmax"] += 16 * (
            interp_L(pts_smax, L) + interp_L(pts_sexp, L) + interp_L(pts_snorm, L))
        out["attention_value_accum"] += 16 * interp_L(pts_vsum, L)
        return out

    def prefill_chunk(self, B: int, L0: int) -> dict[str, float]:
        out = self.fixed_forward(B, include_output=False)
        work = B * (L0 + 1) + B * (B - 1) / 2.0
        ratio = work / self.prev_work
        ref = self.prefill_attn_ref
        out["attention_scores"] += 16 * ref["scores"] * ratio
        out["attention_softmax"] += 16 * (ref["smax"] + ref["sexp"] + ref["snorm"]) * ratio
        out["attention_value_accum"] += 16 * ref["vsum"] * ratio
        return out


def sum_categories(dicts: list[dict[str, float]]) -> dict[str, float]:
    out = {k: 0.0 for k, _ in CATEGORIES}
    for d in dicts:
        for k in out:
            out[k] += d.get(k, 0.0)
    return out


def chunks_for(prompt_n: int, batch: int = 32):
    out = []
    pos = 0
    while pos < prompt_n:
        b = min(batch, prompt_n - pos)
        out.append((b, pos))
        pos += b
    return out


def pct(x: float, whole: float) -> float:
    return (100.0 * x / whole) if whole else 0.0


def evaluate_workload(est: Estimator, prompt_n: int, decode_steps: int):
    pre_chunks = [est.prefill_chunk(B, L0) for B, L0 in chunks_for(prompt_n)]
    pre = sum_categories(pre_chunks)
    # Final output_norm and BF16 output.weight projection execute once for the
    # request (final prompt position, B=1), not once per prefill chunk.
    pre["shared_rmsnorm"] += est.g("shared_rmsnorm", "rmsnorm_f32_exact_B1")
    pre["projection_bf16_output"] += est.g("projection_bf16_gemv", "output_logits_B1")
    dec_forwards = [est.decode_forward(prompt_n + j + 1) for j in range(decode_steps)]
    dec = sum_categories(dec_forwards)
    return pre, dec


def main() -> int:
    iso = iso_index()
    est = Estimator(iso)
    # Load graph4 profile case logs
    needed = [
        "27b-g4-card185-full", "27b-g4-card185-prefill",
        "27b-g3-card185-full", "27b-g3-card185-prefill",
        "27b-g4-w3-full", "27b-g4-w3-prefill",
        "27b-g4-long512-full", "27b-g4-long512-prefill",
        "27b-cpu-card185-full", "27b-cpu-card185-prefill",
        "08b-g4-card185-full", "08b-g4-card185-prefill",
    ]
    profs = {}
    for n in needed:
        try:
            prof, kp, _ = load_profile_log(n)
            profs[n] = {"prof": prof, "kprof": kp}
        except FileNotFoundError:
            profs[n] = None

    def split_counts(full_name: str, pre_name: str):
        if not profs.get(full_name) or not profs.get(pre_name):
            return None, None, None
        f = profs[full_name]["kprof"]
        p = profs[pre_name]["kprof"]
        dec = {}
        pre = {}
        for name in set(f) | set(p):
            fd = f.get(name, {"dispatches": 0})["dispatches"]
            pd = p.get(name, {"dispatches": 0})["dispatches"]
            if fd - pd:
                dec[name] = fd - pd
            if pd:
                pre[name] = pd
        fp = profs[full_name]["prof"]
        pp = profs[pre_name]["prof"]
        dsteps = fp.get("decode_steps", 0)
        per_step = {}
        if dsteps > 0:
            for k, v in dec.items():
                per_step[k] = v / dsteps
        return per_step, pre, {"full": fp, "prefill": pp,
                               "full_kprof": f, "prefill_kprof": p}

    g4_card_split = split_counts("27b-g4-card185-full", "27b-g4-card185-prefill")
    g3_card_split = split_counts("27b-g3-card185-full", "27b-g3-card185-prefill")
    g4_w3_split = split_counts("27b-g4-w3-full", "27b-g4-w3-prefill")
    g4_long_split = split_counts("27b-g4-long512-full", "27b-g4-long512-prefill")

    # Expected per-forward decode kernel counts (27B graph4)
    expected_decode = {
        "q8_0_projection_fused2_s32_r1": 448,
        "bf16_a6_strict_dd_cert_s8": 49,
        "rmsnorm_f32_exact": 129,
        "quantize_f32_q8_0_exact": 240,
        "vec_add_f32_exact": 128,
        "silu_mul_f32_exact": 112,
        "rmsnorm_head_f32_exact": 48,
        "ssm_sigmoid_f32_exact": 48,
        "ssm_gate_decay_f32_exact": 48,
        "ssm_conv1d_silu_f32_exact": 48,
        "ssm_conv1d_commit_hist": 48,
        "ssm_l2_norm_f32_exact": 48,
        "ssm_delta_f32_exact": 48,
        "r4d_attn_rmsnorm_head_f32_exact": 32,
        "r4d_attn_rope_neox_exact": 32,
        "r4d_attn_kv_write": 16,
        "r4d_attn_scores_f32_exact": 16,
        "r4d_attn_softmax_max_f32": 16,
        "r4d_attn_exp_f64_exact": 16,
        "r4d_attn_softmax_norm_f32_exact": 16,
        "r4d_attn_vsum_f32_exact": 16,
        "r4d_attn_gate_sigmoid_mul_f32_exact": 16,
    }
    decode_count_check = None
    if g4_card_split[0] is not None:
        per_step = g4_card_split[0]
        check = {}
        for k, v in per_step.items():
            exp = expected_decode.get(k)
            check[k] = {"observed_per_forward": (round(v, 4) if abs(v - round(v)) > 1e-6 else int(round(v))),
                        "expected": exp,
                        "match": exp is not None and abs(v - exp) < 1e-4}
        for k, exp in expected_decode.items():
            if k not in per_step:
                check[k] = {"observed_per_forward": 0, "expected": exp, "match": False}
        decode_count_check = {"per_kernel": check,
                              "all_expected_match": all(v["match"] for v in check.values())}

    # Compute category breakdown for workloads with profile measurements.
    breakdowns = {}
    for tag, prompt_n, dec_steps, full_name, pre_name in [
        ("w3_short", 55, 7, "27b-g4-w3-full", "27b-g4-w3-prefill"),
        ("card185", 166, 47, "27b-g4-card185-full", "27b-g4-card185-prefill"),
        ("long512", 547, 7, "27b-g4-long512-full", "27b-g4-long512-prefill"),
    ]:
        if not profs.get(full_name) or not profs.get(pre_name):
            continue
        pre, dec = evaluate_workload(est, prompt_n, dec_steps)
        fp = profs[full_name]["prof"]
        pp = profs[pre_name]["prof"]
        # measured GPU active = full gpu active - prefill gpu active (assuming same prefill path)
        meas_gpu_total_ms = fp.get("c_gpu_us", 0) / 1000.0
        meas_gpu_pre_ms = pp.get("c_gpu_us", 0) / 1000.0
        meas_gpu_dec_ms = max(0.0, meas_gpu_total_ms - meas_gpu_pre_ms)
        modeled_pre = sum(pre.values())
        modeled_dec = sum(dec.values())
        # build manually per phase
        def rows(d, measured_gpu_ms):
            tot = sum(d.values())
            out_rows = []
            for k, label in CATEGORIES:
                row = {
                    "key": k, "label": label, "gpu_ms_estimate": round(d[k], 5),
                    "pct_of_modeled_gpu": round(pct(d[k], tot), 2),
                    "pct_of_measured_gpu": round(pct(d[k], measured_gpu_ms), 2),
                }
                if k == "shared_embedding_logits":
                    row["note"] = ("Host-side token embedding row lookup, final logits copy/sampling; "
                                   "BF16 output projection is counted under projection_bf16_output; "
                                   "host time is included in complete-request residual/runtime overhead")
                out_rows.append(row)
            return out_rows
        breakdowns[tag] = {
            "prompt_n": prompt_n, "decode_steps": dec_steps,
            "prefill": {
                "measured_gpu_active_ms": round(meas_gpu_pre_ms, 3),
                "measured_wall_engine_ms": round(pp.get("total_us", 0) / 1000.0, 3),
                "modeled_gpu_ms_sum": round(modeled_pre, 3),
                "unaccounted_ms": round(meas_gpu_pre_ms - modeled_pre, 3),
                "rows": rows(pre, meas_gpu_pre_ms),
            },
            "decode": {
                "measured_gpu_active_ms": round(meas_gpu_dec_ms, 3),
                "measured_wall_engine_ms": round(max(0.0, fp.get("total_us", 0) - pp.get("total_us", 0)) / 1000.0, 3),
                "modeled_gpu_ms_sum": round(modeled_dec, 3),
                "unaccounted_ms": round(meas_gpu_dec_ms - modeled_dec, 3),
                "rows": rows(dec, meas_gpu_dec_ms),
            },
        }

    # Profile timeline summary per key case
    timeline = {}
    for n in needed:
        if profs.get(n):
            timeline[n] = profs[n]["prof"]

    # Graph3 vs graph4 explicit comparison for card185
    g3g4 = {}
    if profs.get("27b-g4-card185-full") and profs.get("27b-g3-card185-full"):
        for nm, key in (("g4", "27b-g4-card185-full"), ("g3", "27b-g3-card185-full")):
            p = profs[key]["prof"]
            pp = profs[key.replace("-full", "-prefill")]["prof"]
            g3g4[nm] = {
                "wall_ms": p.get("total_us", 0) / 1000.0,
                "prefill_ms": p.get("prefill_us", 0) / 1000.0,
                "decode_ms": p.get("decode_us", 0) / 1000.0,
                "gpu_active_ms": p.get("c_gpu_us", 0) / 1000.0,
                "gpu_active_prefill_ms": pp.get("c_gpu_us", 0) / 1000.0,
                "gpu_active_decode_ms": (p.get("c_gpu_us", 0) - pp.get("c_gpu_us", 0)) / 1000.0,
                "host_wait_ms": p.get("c_wait_us", 0) / 1000.0,
                "encode_ms": p.get("c_enc_us", 0) / 1000.0,
                "commit_ms": p.get("c_com_us", 0) / 1000.0,
                "queue_delay_ms": p.get("c_qdelay_us", 0) / 1000.0,
                "idle_gap_ms": p.get("c_idle_gap_us", 0) / 1000.0,
                "true_sync_ms": p.get("c_true_sync_us", 0) / 1000.0,
                "sync_waits": p.get("sync_waits"),
                "cpu_attn_ms": p.get("q35_attn_us", 0) / 1000.0,
                "cpu_kv_ms": p.get("q35_kv_us", 0) / 1000.0,
                "cpu_rope_ms": p.get("q35_rope_us", 0) / 1000.0,
                "cpu_proj_ms": p.get("q35_proj_us", 0) / 1000.0,
                "cpu_delta_ms": p.get("q35r_delta_us", 0) / 1000.0,
            }
    # CPU R002 stage timers (full/prefill subtraction)
    cpu_profile = None
    if profs.get("27b-cpu-card185-full") and profs.get("27b-cpu-card185-prefill"):
        f = profs["27b-cpu-card185-full"]["prof"]
        p = profs["27b-cpu-card185-prefill"]["prof"]
        keys = [k for k in f if k.startswith(("q35_", "q35r_"))]
        cpu_profile = {
            "full_wall_ms": f.get("wall_us", 0) / 1000.0,
            "prefill_wall_ms": p.get("wall_us", 0) / 1000.0,
            "decode_wall_ms": (f.get("wall_us", 0) - p.get("wall_us", 0)) / 1000.0,
            "full_stage_us": {k: f[k] for k in keys},
            "prefill_stage_us": {k: p[k] for k in keys},
            "decode_stage_us": {k: f.get(k, 0) - p.get(k, 0) for k in keys},
        }
    # 0.8B profile overview
    p08 = None
    if profs.get("08b-g4-card185-full") and profs.get("08b-g4-card185-prefill"):
        f = profs["08b-g4-card185-full"]["prof"]
        p = profs["08b-g4-card185-prefill"]["prof"]
        p08 = {"full": f, "prefill": p}
    invariance = None
    invp = EV / "profiling-invariance.json"
    if invp.exists():
        invariance = json.loads(invp.read_text())

    doc = {
        "description": "Whole-engine 27B profile attribution from isolated production-kernel timings + measured per-forward dispatch counts; reconciled against measured GPU active time",
        "method_notes": [
            "GPU active and blocking wait are reported separately; wait overlaps GPU execution and is never added to it.",
            "Category times are estimates = per-op isolated GPU time (real shapes/weights) x measured/architectural per-forward counts, with batch/context interpolation where needed.",
            "Unaccounted_ms is measured GPU active minus modeled sum; it includes intra-command-buffer dispatch/barrier gaps, numeric domain differences, cache/layout effects and interpolation error.",
            "Pre-fill chunks use batch split 32/... with the final partial chunk interpolated; decode uses per-step context lengths prompt_n+1 .. prompt_n+decode_steps.",
        ],
        "profile_cases": timeline,
        "decode_count_verification": decode_count_check,
        "workload_breakdowns": breakdowns,
        "graph3_vs_graph4_card185": g3g4,
        "cpu_r002_profile": cpu_profile,
        "qwen08b_g4_profile": p08,
        "profiling_invariance": invariance,
        "prefill_chunks": {k: chunks_for(v) for k, v in (("w3_short", 55), ("card185", 166), ("long512", 547))},
    }
    OUT_PATH.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"wrote {OUT_PATH}")
    if decode_count_check:
        print("decode_counts_match=", decode_count_check["all_expected_match"])
        bad = [k for k, v in decode_count_check["per_kernel"].items() if not v["match"]]
        if bad:
            print("mismatches:", [(k, decode_count_check["per_kernel"][k]) for k in bad])
    for tag, b in breakdowns.items():
        print(tag, "prefill modeled/measured", b["prefill"]["modeled_gpu_ms_sum"], b["prefill"]["measured_gpu_active_ms"],
              "decode", b["decode"]["modeled_gpu_ms_sum"], b["decode"]["measured_gpu_active_ms"])
        top_pre = sorted(b["prefill"]["rows"], key=lambda r: -r["gpu_ms_estimate"])[:5]
        top_dec = sorted(b["decode"]["rows"], key=lambda r: -r["gpu_ms_estimate"])[:5]
        print("  top prefill:", [(r["key"], round(r["pct_of_measured_gpu"], 1)) for r in top_pre])
        print("  top decode :", [(r["key"], round(r["pct_of_measured_gpu"], 1)) for r in top_dec])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
