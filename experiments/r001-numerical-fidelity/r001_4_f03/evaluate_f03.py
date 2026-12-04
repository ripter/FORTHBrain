#!/usr/bin/env python3
"""Milestone R001.4 — Reproducible F03 (0.8B 19-Position Discrepancy) Evaluation.

Reproduces the exact historical 0.8B 19-position workload and unchanged F03
acceptance criteria (Top-1 19/19, Top-5 19/19, max_abs <= 0.5, per-position
max_rel <= 0.03, min_cos >= 0.9995) across bounded, controlled configurations.
"""
from __future__ import annotations

import argparse
import ctypes
from decimal import Decimal
import decimal
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[3]
CAP19 = Path("/Users/<user>/dev/FORTHBrain/build/scratch-009h/discrepancy/llama_cap19")
REF_LOGITS = CAP19 / "result_output.bin"
SMALL = Path("/Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf")
GFORTH = shutil.which("gforth-fast") or shutil.which("gforth")
OUT = REPO / "build/r001_4"
OUT.mkdir(parents=True, exist_ok=True)

TOKENS = [248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068,
          271, 248069, 271, 9419, 0, 2500, 628, 353, 1438]

ABS_TOL = 0.5
REL_TOL = 0.03
COS_TOL = 0.9995


def score_logits(logits: np.ndarray, ref: np.ndarray) -> Dict[str, Any]:
    per_pos = []
    global_ref_max = float(np.max(np.abs(ref.astype(np.float64))))
    for t in range(len(TOKENS)):
        a = logits[t].astype(np.float64)
        b = ref[t].astype(np.float64)
        diff = a - b
        ma = float(np.max(np.abs(diff)))
        mr = ma / float(np.max(np.abs(b)))
        rmse = float(np.sqrt(np.mean(diff * diff)))
        nl2 = float(np.linalg.norm(diff) / np.linalg.norm(b))
        co = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        t1_c, t1_r = int(np.argmax(logits[t])), int(np.argmax(ref[t]))
        t5_eq = set(np.argsort(-logits[t])[:5].tolist()) == set(np.argsort(-ref[t])[:5].tolist())
        beq = logits[t].tobytes() == ref[t].tobytes()
        per_pos.append({
            "position": t,
            "byte_identical": beq,
            "max_abs": ma,
            "max_rel": mr,
            "rmse": rmse,
            "normalized_l2": nl2,
            "cosine": co,
            "top1_match": t1_c == t1_r,
            "top5_set_equal": t5_eq,
            "abs_gt_0_5": ma > ABS_TOL,
            "rel_gt_0_03": mr > REL_TOL,
            "cos_lt_0_9995": co < COS_TOL,
        })
    top1 = sum(1 for p in per_pos if p["top1_match"])
    top5 = sum(1 for p in per_pos if p["top5_set_equal"])
    beq_cnt = sum(1 for p in per_pos if p["byte_identical"])
    max_abs = max(p["max_abs"] for p in per_pos)
    max_rel = max(p["max_rel"] for p in per_pos)
    min_cos = min(p["cosine"] for p in per_pos)
    passed = (top1 == 19 and top5 == 19 and max_abs <= ABS_TOL and max_rel <= REL_TOL and min_cos >= COS_TOL)
    return {
        "passes_all_unchanged_f03_criteria": passed,
        "top1": top1,
        "top5_set": top5,
        "byte_exact_positions": beq_cnt,
        "max_abs": max_abs,
        "max_rel_per_pos": max_rel,
        "max_rel_global_denom": max_abs / global_ref_max,
        "min_cosine": min_cos,
        "abs_gt_0_5_positions": [p["position"] for p in per_pos if p["abs_gt_0_5"]],
        "rel_gt_0_03_positions": [p["position"] for p in per_pos if p["rel_gt_0_03"]],
        "cos_lt_0_9995_positions": [p["position"] for p in per_pos if p["cos_lt_0_9995"]],
        "top5_bad_positions": [p["position"] for p in per_pos if not p["top5_set_equal"]],
        "per_position": per_pos,
    }


def run_forth_19(out_path: Path, prelude: str, setup: str, recompute: bool) -> float:
    if out_path.exists() and not recompute:
        return -1.0
    code = f"""
{prelude}
require src/qwen35-model.fs
Create toks 19 cells allot
: init-toks {" ".join(f"{t} toks {i} cells + !" for i, t in enumerate(TOKENS))} ;
init-toks
s" {SMALL}" brain-open
q35m-init
{setup}
32 q35m-alloc
q35m-vocab 4 * allocate throw Value lbuf
s" {out_path}" w/o bin create-file throw Value ofd
: go
  19 0 do
    toks i cells + @ lbuf q35m-step
    lbuf q35m-vocab 4 * ofd write-file throw
  loop
  ofd close-file throw
  lbuf free throw q35m-free brain-close ;
go bye
"""
    env = os.environ.copy()
    env["FORTHBRAIN_PORTABLE_CORE"] = "1"
    env["XDG_CACHE_HOME"] = str((REPO / "build/gforth-cache-r001").resolve())
    t0 = time.perf_counter()
    subprocess.run([GFORTH], input=code, text=True, env=env, check=True, capture_output=True)
    return round(time.perf_counter() - t0, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()

    ref = np.fromfile(REF_LOGITS, dtype=np.float32).reshape(19, 248320)

    diag_prelude = """
c-library r001_diag_libm
\\c #include <math.h>
c-function c-expf   expf   r -- r
c-function c-log1pf log1pf r -- r
end-c-library
"""
    diag_setup = """
q35m-use-reference-compatible
: diag-sigmoid-libm ( vec n -- ) { v n } n 0 ?do v i 4 * + sf@ fnegate c-expf >f32 1e f+ >f32 1e fswap f/ v i 4 * + sf! loop ;
: diag-gate-libm ( alpha dtb a g n -- ) { al dt a g n } n 0 ?do al i 4 * + sf@ dt i 4 * + sf@ f+ >f32 fdup 20e f> if else c-expf >f32 c-log1pf >f32 then a i 4 * + sf@ f* g i 4 * + sf! loop ;
: diag-delta-libm ( state q k v decay beta out n-v n-k s-k -- ) { st qp kp vp dv bp outp nvh nkh skh } nvh 0 ?do q35r-b-g i 4 * + sf@ c-expf >f32 dv i 8 * + df! loop st qp kp vp dv bp outp nvh nkh skh ssm-delta-f32-ggml ;
' diag-sigmoid-libm is op-ssm-sigmoid
' diag-gate-libm    is op-ssm-gate
' diag-delta-libm   is op-ssm-delta
"""

    configs = [
        ("A_portable_default", OUT / "logits19_0_portable_default.bin", "", "", False),
        ("B_009i2a2_norm_q8", OUT / "logits19_1_009i2a2_norm_q8.bin", "", "q35m-use-rmsnorm-ggml q35m-use-q8-ggml", False),
        ("C_refcompat_f16_fp64", OUT / "logits19_2_r001_2_refcompat_f16fp64.bin", "", "q35m-use-reference-compatible q35m-use-f16-portable", False),
        ("D_full_portable_refcompat", OUT / "logits19_3_full_refcompat_with_f16ggml.bin", "", "q35m-use-reference-compatible", False),
        ("E_diag_only_host_libm_expf", OUT / "logits19_diag_libm_expf.bin", diag_prelude, diag_setup, True),
    ]

    results: Dict[str, Any] = {
        "experiment": "R001.4",
        "workload": "Qwen3.5-0.8B 19-position F03 workload vs llama_cap19/result_output.bin",
        "unchanged_acceptance_criteria": {
            "top1": "19/19",
            "top5_set": "19/19",
            "max_abs": "<= 0.5",
            "max_rel_per_pos": "<= 0.03",
            "min_cosine": ">= 0.9995",
        },
        "configurations": {},
        "libm_expf_causal_verification": {},
    }

    for name, path, prel, setup, is_diag in configs:
        dt = run_forth_19(path, prel, setup, args.recompute)
        logits = np.fromfile(path, dtype=np.float32).reshape(19, 248320)
        sc = score_logits(logits, ref)
        sc["diagnostic_only_not_in_src"] = is_diag
        if dt >= 0:
            sc["wall_s"] = dt
        results["configurations"][name] = sc
        print(f"{name:28s}: pass={sc['passes_all_unchanged_f03_criteria']} top1={sc['top1']}/19 top5={sc['top5_set']}/19 exact={sc['byte_exact_positions']}/19 max_abs={sc['max_abs']:.4f} max_rel={sc['max_rel_per_pos']:.5f} min_cos={sc['min_cosine']:.6f}")

    # Verify the exact 60-digit Decimal ground truth for the two libm expf discrepancies
    ctx = decimal.Context(prec=60, rounding=decimal.ROUND_HALF_EVEN)
    libm = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    libm.expf.argtypes = [ctypes.c_float]
    libm.expf.restype = ctypes.c_float
    for lbl, layer, tok, head in [("L1_t2_h5", 1, 2, 5), ("L21_t1_h15", 21, 1, 15)]:
        g_arr = np.fromfile(CAP19 / f"gate-{layer}.bin", dtype=np.float32).reshape(19, 16)
        v32 = g_arr[tok, head]
        fr = Fraction(float(v32))
        dec_e = ctx.exp(ctx.divide(Decimal(fr.numerator), Decimal(fr.denominator)))
        e_exact = np.float32(float(dec_e))
        e_fb = np.float32(np.exp(np.float64(v32)))
        e_libm = np.float32(libm.expf(float(v32)))
        results["libm_expf_causal_verification"][lbl] = {
            "layer": layer,
            "position": tok,
            "head": head,
            "g_f32": float(v32),
            "g_hex": f"0x{v32.view(np.uint32):08x}",
            "exact_60digit_rne_hex": f"0x{e_exact.view(np.uint32):08x}",
            "forth_fexp_f32_hex": f"0x{e_fb.view(np.uint32):08x}",
            "macos_libm_expf_hex": f"0x{e_libm.view(np.uint32):08x}",
            "forth_matches_exact_rne": bool(e_fb == e_exact),
            "macos_libm_matches_exact_rne": bool(e_libm == e_exact),
        }

    out_json = Path(__file__).resolve().parent / "r001_4_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
