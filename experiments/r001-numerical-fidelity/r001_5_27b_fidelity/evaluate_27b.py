#!/usr/bin/env python3
"""Milestone R001.5 — Complete-Model Qwen3.8-27B Numerical Fidelity Evaluation.

Evaluates three numerical configurations on actual Qwen3.8-27B-UD-Q8_K_XL:
  A_precision_preserving_fast:
      FORTHBrain binary64/precision-preserving contract with native ARM64 kernels
      (bf16-act-preserve, rms-norm-f32, silu-mul-f32, ssm-l2-f32, ssm-delta-f32-native,
       ssm-conv-f32-forth-neon, gemv-q8_0-q8_0-forth-fused2, gemv-bf16-f32-forth-fused2).
  B_009i2b4_native_hybrid:
      Historical 009I.2B.4 generation contract (bf16-act-reference, rms-norm-f32-ggml,
      native Q8/BF16/SSM/attn kernels).
  C_r001_reference_compatible:
      New R001 portable GGML-matched contract (`q35m-use-reference-compatible`),
      paired only with byte-identical native `gemv-bf16-f32-forth-fused2` and
      `quantize-f32>q8_0-forth-neon` (both proven 0-diff vs portable & GGML).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[3]
TARGET = Path("/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf")
REF_SINGLE = Path("/Users/<user>/dev/FORTHBrain/build/009i2b3/reference-T1zsag/t0")
REF_3TOK_LOGITS = Path("/Users/<user>/dev/FORTHBrain/build/009i2b4/reference-fnXYLU/fixed-logits.bin")
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
OUT = REPO / "build/r001_5"
OUT.mkdir(parents=True, exist_ok=True)


def stable_softmax_f64(logits: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = logits.astype(np.float64)
    m = float(np.max(x))
    shifted = x - m
    ex = np.exp(shifted)
    lse = math.log(float(np.sum(ex)))
    log_p = shifted - lse
    p = np.exp(log_p)
    return p, log_p


def kl_div(p: np.ndarray, log_p: np.ndarray, q: np.ndarray, log_q: np.ndarray) -> float:
    # Exact stable sum(p * (log_p - log_q) + q - p)
    return float(np.sum(p * (log_p - log_q) + (q - p)))


def vector_metrics(cand_f32: np.ndarray, ref_f32: np.ndarray, frozen_rel_limit: float) -> Dict[str, Any]:
    assert cand_f32.shape == ref_f32.shape
    c = cand_f32.astype(np.float64)
    r = ref_f32.astype(np.float64)
    finite = bool(np.all(np.isfinite(c)) and np.all(np.isfinite(r)))
    byte_eq = cand_f32.tobytes() == ref_f32.tobytes()
    d = np.abs(c - r)
    rel_elem = d / np.maximum(np.abs(r), 1e-12)
    max_abs = float(np.max(d))
    mae = float(np.mean(d))
    rmse = float(np.sqrt(np.mean(d * d)))
    ref_rms = float(np.sqrt(np.mean(r * r)))
    norm_l2 = float(np.linalg.norm(d) / np.linalg.norm(r)) if np.linalg.norm(r) > 0 else 0.0
    cos = float(np.dot(c, r) / (np.linalg.norm(c) * np.linalg.norm(r))) if (np.linalg.norm(c) > 0 and np.linalg.norm(r) > 0) else 0.0
    max_rel_elem = float(np.max(rel_elem))
    inf_rel = float(max_abs / np.max(np.abs(r))) if np.max(np.abs(r)) > 0 else 0.0
    pcts = [0, 50, 90, 95, 99, 99.9, 99.99, 100]
    abs_pcts = {f"p{p}": float(np.percentile(d, p)) for p in pcts}
    rel_pcts = {f"p{p}": float(np.percentile(rel_elem, p)) for p in pcts}
    breaches = int(np.sum(rel_elem > frozen_rel_limit))
    return {
        "n": int(c.size),
        "finite": finite,
        "byte_identical": byte_eq,
        "nonzero_diffs": int(np.sum(cand_f32 != ref_f32)),
        "ref_rms": ref_rms,
        "max_abs": max_abs,
        "mae": mae,
        "rmse": rmse,
        "normalized_l2": norm_l2,
        "cosine": cos,
        "worst_elementwise_rel": max_rel_elem,
        "inf_norm_rel": inf_rel,
        "frozen_rel_limit": frozen_rel_limit,
        "frozen_rel_breaches": breaches,
        "abs_percentiles": abs_pcts,
        "rel_percentiles": rel_pcts,
    }


def logit_behavioral_metrics(cand_f32: np.ndarray, ref_f32: np.ndarray) -> Dict[str, Any]:
    # Sort descending by logit, ascending by token ID on exact ties
    idx_c = np.lexsort((np.arange(cand_f32.size), -cand_f32.astype(np.float64)))
    idx_r = np.lexsort((np.arange(ref_f32.size), -ref_f32.astype(np.float64)))
    p_r, lp_r = stable_softmax_f64(ref_f32)
    p_c, lp_c = stable_softmax_f64(cand_f32)
    tv = float(0.5 * np.sum(np.abs(p_c - p_r)))
    kl_rc = kl_div(p_r, lp_r, p_c, lp_c)
    kl_cr = kl_div(p_c, lp_c, p_r, lp_r)
    max_p_diff = float(np.max(np.abs(p_c - p_r)))
    top1_c, top1_r = int(idx_c[0]), int(idx_r[0])
    top1_margin_c = float(cand_f32[idx_c[0]]) - float(cand_f32[idx_c[1]])
    top1_margin_r = float(ref_f32[idx_r[0]]) - float(ref_f32[idx_r[1]])
    top5_c = [int(i) for i in idx_c[:5]]
    top5_r = [int(i) for i in idx_r[:5]]
    top10_c = [int(i) for i in idx_c[:10]]
    top10_r = [int(i) for i in idx_r[:10]]
    return {
        "top1_cand": top1_c,
        "top1_ref": top1_r,
        "top1_match": top1_c == top1_r,
        "top1_margin_cand": top1_margin_c,
        "top1_margin_ref": top1_margin_r,
        "top5_cand": top5_c,
        "top5_ref": top5_r,
        "top5_set_equal": set(top5_c) == set(top5_r),
        "top5_order_equal": top5_c == top5_r,
        "top10_order_equal": top10_c == top10_r,
        "top20_overlap": len(set(int(i) for i in idx_c[:20]) & set(int(i) for i in idx_r[:20])),
        "total_variation": tv,
        "kl_ref_cand_nats": kl_rc,
        "kl_cand_ref_nats": kl_cr,
        "max_prob_diff": max_p_diff,
        "passes_009i2b3a_prospective_tv_0_000625": tv <= 0.000625,
    }


def run_27b(tag: str, tokens: List[int], setup_forth: str, use_native_load: bool, save_layers: bool = False) -> Tuple[Path, float]:
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    hidden_f = out_dir / "hidden.f32"
    logits_f = out_dir / "logits.f32"
    layers_f = out_dir / "layers.f32"

    n_tok = len(tokens)
    tok_init = " ".join(f"{t} toks {i} cells + !" for i, t in enumerate(tokens))
    layer_hook_code = ""
    if save_layers:
        layer_hook_code = f"""
s" {layers_f}" w/o bin create-file throw Value lfd
: rec-layer ( addr n layer -- ) drop lfd write-file throw ;
' rec-layer is q35m-layer-hook
"""
    layer_close_code = "lfd close-file throw" if save_layers else ""

    req_model = str((REPO / "src/qwen35-model.fs").resolve())
    req_bf16  = str((REPO / "src/arm64/bind-bf16.fs").resolve())
    req_q8    = str((REPO / "src/arm64/bind-quantize.fs").resolve())
    code = f"""
require {req_model}
{"require " + req_bf16 + " require " + req_q8 if (not use_native_load) else ""}
Create toks {n_tok} cells allot
: init-toks {tok_init} ;
init-toks
s" {TARGET}" brain-open
q35m-validate-target-27b
q35m-init
{setup_forth}
16 q35m-alloc
{layer_hook_code}
q35m-reset
q35m-ops-info
."   op-bf16-prepare  -> " action-of op-bf16-prepare .xt-name cr
."   op-sigmoid-mul   -> " action-of op-sigmoid-mul .xt-name cr
q35m-vocab 4 * allocate throw Value lbuf
s" {hidden_f}" w/o bin create-file throw Value hfd
s" {logits_f}" w/o bin create-file throw Value ofd
: go
  utime drop
  {n_tok} 0 do
    toks i cells + @ lbuf q35m-step
    q35m-hidden hfd write-file throw
    lbuf q35m-vocab 4 * ofd write-file throw
  loop
  utime drop swap - ." TOTAL_STEP_US=" . cr
  hfd close-file throw
  ofd close-file throw
  {layer_close_code}
  lbuf free throw
  q35m-free brain-close ;
go bye
"""
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
    env["FORTHBRAIN_LIBDIR"] = str((REPO / "build").resolve())
    if use_native_load:
        env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    else:
        env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    t0 = time.perf_counter()
    p = subprocess.run([GFORTH], input=code, text=True, env=env, check=True, capture_output=True)
    dt = time.perf_counter() - t0
    step_us = 0
    for line in p.stdout.splitlines():
        if line.startswith("TOTAL_STEP_US="):
            step_us = int(line.split("=", 1)[1].strip())
    (out_dir / "run.log").write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr)
    return out_dir, (step_us / 1e6 if step_us > 0 else dt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-3tok", action="store_true", help="Also run bounded 3-token [760, 3841, 13477] evaluation")
    args = ap.parse_args()

    ref_h0 = np.fromfile(REF_SINGLE / "result_norm.bin", dtype=np.float32)
    ref_l0 = np.fromfile(REF_SINGLE / "result_output.bin", dtype=np.float32)

    configs = [
        (
            "A_precision_preserving_fast",
            "bf16-act-preserve q35m-use-rmsnorm-portable q35m-use-silu-portable q35m-use-l2-portable q35m-use-ssm-gates-portable",
            True,
        ),
        (
            "B_009i2b4_native_hybrid",
            "bf16-act-reference q35m-use-rmsnorm-ggml",
            True,
        ),
        (
            "C_r001_reference_compatible",
            "q35m-use-reference-compatible ' gemv-bf16-f32-forth-fused2 is op-matvec-bf16 ' quantize-f32>q8_0-forth-neon is op-quant-q8_0",
            False,
        ),
    ]

    results: Dict[str, Any] = {
        "experiment": "R001.5",
        "target_model": str(TARGET),
        "single_token_760_pos0": {},
        "three_token_760_3841_13477": {},
    }

    print("=== SINGLE TOKEN (760, pos 0) ON COMPLETE 64-LAYER Qwen3.8-27B ===")
    for cname, setup, use_nat in configs:
        out_dir, step_s = run_27b(f"single_{cname}", [760], setup, use_nat)
        h = np.fromfile(out_dir / "hidden.f32", dtype=np.float32)
        l = np.fromfile(out_dir / "logits.f32", dtype=np.float32)
        hm = vector_metrics(h, ref_h0, 0.04)
        lm = vector_metrics(l, ref_l0, 0.05)
        bm = logit_behavioral_metrics(l, ref_l0)
        gate_e_pass = (
            hm["finite"] and lm["finite"]
            and hm["max_abs"] <= 1.0 and hm["worst_elementwise_rel"] <= 0.04 and hm["cosine"] >= 0.999
            and lm["max_abs"] <= 1.0 and lm["worst_elementwise_rel"] <= 0.05 and lm["cosine"] >= 0.999
            and bm["top1_match"] and bm["top5_set_equal"]
        )
        results["single_token_760_pos0"][cname] = {
            "step_time_s": round(step_s, 4),
            "passes_frozen_gate_e": gate_e_pass,
            "hidden": hm,
            "logits": lm,
            "behavioral": bm,
        }
        print(
            f"  {cname:28s} ({step_s:6.2f}s): GateE={gate_e_pass} "
            f"| hidden: byte_eq={hm['byte_identical']} max_abs={hm['max_abs']:.3e} normL2={hm['normalized_l2']:.3e} worst_rel={hm['worst_elementwise_rel']:.3e} "
            f"| logits: byte_eq={lm['byte_identical']} max_abs={lm['max_abs']:.3e} normL2={lm['normalized_l2']:.3e} worst_rel={lm['worst_elementwise_rel']:.3e} "
            f"| TV={bm['total_variation']:.3e} KL={bm['kl_ref_cand_nats']:.3e} top1={bm['top1_cand']} top5_ord={bm['top5_order_equal']}"
        )

    if args.with_3tok:
        print("\n=== BOUNDED 3-TOKEN [760, 3841, 13477] ON COMPLETE 64-LAYER Qwen3.8-27B ===")
        ref3 = np.fromfile(REF_3TOK_LOGITS, dtype=np.float32).reshape(3, 248320)
        for cname, setup, use_nat in configs:
            out_dir, step_s = run_27b(f"tok3_{cname}", [760, 3841, 13477], setup, use_nat)
            l3 = np.fromfile(out_dir / "logits.f32", dtype=np.float32).reshape(3, 248320)
            per_tok = []
            for t in range(3):
                lm = vector_metrics(l3[t], ref3[t], 0.05)
                bm = logit_behavioral_metrics(l3[t], ref3[t])
                per_tok.append({"position": t, "logits": lm, "behavioral": bm})
                print(
                    f"  {cname:28s} pos {t}: byte_eq={lm['byte_identical']} max_abs={lm['max_abs']:.3e} "
                    f"normL2={lm['normalized_l2']:.3e} worst_rel={lm['worst_elementwise_rel']:.3e} "
                    f"TV={bm['total_variation']:.3e} top1={bm['top1_cand']}/{bm['top1_ref']} top5_ord={bm['top5_order_equal']}"
                )
            results["three_token_760_3841_13477"][cname] = {
                "total_step_time_s": round(step_s, 4),
                "per_position": per_tok,
            }

    out_json = Path(__file__).resolve().parent / "r001_5_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
