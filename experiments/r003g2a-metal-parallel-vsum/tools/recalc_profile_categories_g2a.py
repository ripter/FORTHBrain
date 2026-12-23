#!/usr/bin/env python3
"""R003.G.2A — Recalculate before/after whole-engine category profiles from
fresh graph=4 incumbent/optimized profile logs using the archived R003.G.1
Estimator read-only plus the new R003.G.2A vsum schedule timings."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
PDIR = EV / "profile"
ARCH_TOOL = ROOT / "experiments/r003g1-metal-performance-characterization/tools/build_whole_engine_profile.py"
VS_MODEL = EV / "vsum-time-model.json"


def load_arch_module():
    spec = importlib.util.spec_from_file_location("arch_profile_r003g1", ARCH_TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


def parse_prof_text(text: str) -> tuple[dict, dict]:
    m = None
    import re
    # reuse archived parser functions by importing? simpler local parse
    prof = {}
    for ln in text.splitlines():
        if ln.startswith("PROF "):
            for tok in ln[len("PROF "):].strip().split():
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k in ("label", "backend", "bf16", "graph", "ids"):
                    prof[k] = v
                else:
                    try:
                        prof[k] = int(v)
                    except ValueError:
                        prof[k] = v
    kprof = {}
    active = False
    for ln in text.splitlines():
        if ln.startswith("KPROF_BEGIN"):
            active = True
            continue
        if ln.startswith("KPROF_END"):
            active = False
            continue
        if active and ln.startswith("KPROF "):
            kv = {}
            for tok in ln[len("KPROF "):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    try:
                        kv[k] = int(v)
                    except ValueError:
                        kv[k] = v
            if "name" in kv:
                kprof[kv["name"]] = kv
    return prof, kprof


def chunks_for(prompt_n: int, batch: int = 32):
    out = []
    pos = 0
    while pos < prompt_n:
        b = min(batch, prompt_n - pos)
        out.append((b, pos))
        pos += b
    return out


def vsum_schedule_split(vs_shapes: dict, model: str, prompt_n: int, decode_steps: int,
                        layers: int, selector: str):
    pre = 0.0
    dec = 0.0
    pre_chunks = chunks_for(prompt_n)
    for B, start in pre_chunks:
        key = (model, B, start)
        t = vs_shapes[key][selector]["gpu_ms_median"]
        pre += layers * t
    for j in range(decode_steps):
        # decode nvalid = prompt_n + j + 1, slot0 = prompt_n + j
        key = (model, 1, prompt_n + j)
        t = vs_shapes[key][selector]["gpu_ms_median"]
        dec += layers * t
    return pre, dec


def main() -> int:
    mod = load_arch_module()
    iso = mod.iso_index()
    est = mod.Estimator(iso)
    vs_doc = json.loads(VS_MODEL.read_text())
    vs_shapes = {}
    for r in vs_doc["shape_timings"]:
        vs_shapes[(r["model"], r["shape"]["B"], r["shape"]["slot0"])] = r
    layers = 16
    cases = {}
    for tag, prompt_n, decode_steps in (("card185", 166, 47), ("long512", 547, 7)):
        for sel_name, sel in (("incumbent", "incumbent"), ("optimized", "optimized")):
            full_log = PDIR / f"27b-g4-{'inc' if sel=='incumbent' else 'opt'}-{tag}-full.log"
            pre_log = PDIR / f"27b-g4-{'inc' if sel=='incumbent' else 'opt'}-{tag}-prefill.log"
            if not full_log.exists() or not pre_log.exists():
                continue
            fp, fk = parse_prof_text(full_log.read_text())
            pp, pk = parse_prof_text(pre_log.read_text())
            # Estimate non-vsum categories using archived estimator and zero vsum.
            pre_non = mod.sum_categories([est.prefill_chunk(B, L0) for B, L0 in chunks_for(prompt_n)])
            pre_non["shared_rmsnorm"] += est.g("shared_rmsnorm", "rmsnorm_f32_exact_B1")
            pre_non["projection_bf16_output"] += est.g("projection_bf16_gemv", "output_logits_B1")
            dec_non = mod.sum_categories([est.decode_forward(prompt_n + j + 1)
                                          for j in range(decode_steps)])
            pre_non["attention_value_accum"] = 0.0
            dec_non["attention_value_accum"] = 0.0
            vs_pre, vs_dec = vsum_schedule_split(vs_shapes, "27b", prompt_n, decode_steps,
                                                 layers, sel)
            pre_non["attention_value_accum"] = vs_pre
            dec_non["attention_value_accum"] = vs_dec
            meas_gpu_full_ms = fp.get("c_gpu_us", 0) / 1000.0
            meas_gpu_pre_ms = pp.get("c_gpu_us", 0) / 1000.0
            decode_wall_ms = fp.get("decode_us", 0) / 1000.0
            meas_gpu_dec_ms = max(0.0, meas_gpu_full_ms - meas_gpu_pre_ms)
            # The full and prefill profile processes ran in separate host
            # sessions. Flag subtraction only when decode GPU active agrees
            # approximately with the measured decode wall interval (graph=4
            # overlaps GPU execution with its single blocking wait per forward).
            ratio = (meas_gpu_dec_ms / decode_wall_ms) if decode_wall_ms > 0 else 0.0
            subtraction_valid = 0.6 <= ratio <= 1.5
            meas_gpu_dec_for_pct = meas_gpu_dec_ms if subtraction_valid else None
            # decode per-forward counts
            dec_k = {}
            for name in set(fk) | set(pk):
                fd = fk.get(name, {}).get("dispatches", 0)
                pd = pk.get(name, {}).get("dispatches", 0)
                if fd - pd:
                    dec_k[name] = (fd - pd) / decode_steps if decode_steps else 0
            def rows(d, meas):
                tot = sum(d.values())
                out = []
                for k, label in mod.CATEGORIES:
                    out.append({
                        "key": k, "label": label,
                        "gpu_ms_estimate": round(d[k], 5),
                        "pct_of_modeled_gpu": round(100.0 * d[k] / tot, 2) if tot else 0,
                        "pct_of_measured_gpu": round(100.0 * d[k] / meas, 2) if meas else 0,
                    })
                return out
            cases[f"27b/{tag}/{sel}"] = {
                "prompt_n": prompt_n, "decode_steps": decode_steps,
                "selector": sel,
                "prof_full": fp, "prof_prefill": pp,
                "decode_kprof_per_forward": dec_k,
                "prefill": {
                    "measured_gpu_active_ms": round(meas_gpu_pre_ms, 3),
                    "measured_wall_engine_ms": round(pp.get("total_us", 0) / 1000.0, 3),
                    "modeled_gpu_ms_sum": round(sum(pre_non.values()), 3),
                    "unaccounted_ms": round(meas_gpu_pre_ms - sum(pre_non.values()), 3),
                    "rows": rows(pre_non, meas_gpu_pre_ms),
                },
                "decode": {
                    "measured_gpu_active_ms": round(meas_gpu_dec_ms, 3) if subtraction_valid else None,
                    "measured_decode_us_ms": round(decode_wall_ms, 3),
                    "profile_subtraction_valid": bool(subtraction_valid),
                    "profile_subtraction_ratio_to_decode_us": round(ratio, 3),
                    "measured_wall_engine_ms": round(max(0.0, (fp.get("total_us", 0) - pp.get("total_us", 0)) / 1000.0), 3),
                    "modeled_gpu_ms_sum": round(sum(dec_non.values()), 3),
                    "unaccounted_ms": round(meas_gpu_dec_ms - sum(dec_non.values()), 3) if subtraction_valid else None,
                    "rows": rows(dec_non, meas_gpu_dec_for_pct or 0.0),
                },
                "modeled_vsum_ms": {"prefill": round(vs_pre, 4), "decode": round(vs_dec, 4)},
            }
            print(f"{tag}/{sel}: decode gpu_active={meas_gpu_dec_ms:.1f}ms "
                  f"subtraction_valid={subtraction_valid} decode_us={decode_wall_ms:.1f}ms "
                  f"modeled={sum(dec_non.values()):.1f}ms vsum={vs_dec:.1f}ms")
            denom = meas_gpu_dec_for_pct or max(sum(dec_non.values()), 1e-9)
            top = sorted([(r["key"], round(100.0 * r["gpu_ms_estimate"] / denom, 1))
                          for r in rows(dec_non, denom)], key=lambda x: -x[1])[:5]
    doc = {
        "description": "Before/after graph=4 category profiles recalculation from fresh R003.G.2A profile logs and archived R003.G.1 isolated production-kernel timings; vsum uses R003.G.2A shape-schedule modeled timings",
        "method": "Archived R003.G.1 Estimator (read-only) for non-vsum categories; exact production vsum schedule timings from evidence/vsum-time-model.json; GPU active measured from command-buffer timeline c_gpu_us; blocking wait excluded.",
        "cases": cases,
        "all_ok": bool(cases),
    }
    (EV / "profile-categories.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"PROFILE_CATEGORIES cases={list(cases.keys())}")
    return 0 if cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
