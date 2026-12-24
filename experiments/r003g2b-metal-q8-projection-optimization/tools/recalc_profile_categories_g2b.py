#!/usr/bin/env python3
"""R003.G.2B — Recalculate remaining-bottleneck category shares for the new
production q8opt profile (27B graph=4 card185 decode/prefill).

Uses the archived R003.G.1 Estimator (read-only) for non-Q8 categories, with
Q8 B=1 family timings replaced by the current fast-state paired
`final-isolated-bench.json` u16/optimized timings and Q8 B=32 family timings
by the selected r4_b8/r4_b4 optimized timings; attention value accumulation
uses the R003.G.2A optimized shape schedule. Modeled times are estimates from
isolated kernels × KPROF dispatch counts, not hardware counters.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent.parent
EV = EXP / "evidence"
PDIR = EV / "profile"
ARCH_TOOL = ROOT / "experiments/r003g1-metal-performance-characterization/tools/build_whole_engine_profile.py"
VS_MODEL = ROOT / "experiments/r003g2a-metal-parallel-vsum/evidence/vsum-time-model.json"
ISO_FINAL = EV / "final-isolated-bench.json"

Q8_FAMILIES = ["linear_attn_qkv", "linear_attn_gate", "linear_ssm_beta",
               "linear_ssm_alpha", "linear_ssm_out", "linear_ffn_up",
               "linear_ffn_gate", "linear_ffn_down", "full_attn_output"]


def load_arch_module():
    spec = importlib.util.spec_from_file_location("arch_profile_r003g1", ARCH_TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


def parse_prof_text(text: str):
    prof = {}
    for ln in text.splitlines():
        if ln.startswith("PROF "):
            for tok in ln[len("PROF "):].strip().split():
                if "=" not in tok:
                    continue
                k, v = tok.split("=", 1)
                if k in ("label", "backend", "bf16", "graph", "ids", "kernel",
                         "q8_decode", "q8_gemm", "vsum_kernel", "vsum_selector"):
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


def vsum_schedule_split(vs_shapes, model, prompt_n, decode_steps, layers, selector):
    pre = 0.0
    dec = 0.0
    for B, start in chunks_for(prompt_n):
        key = (model, B, start)
        if key not in vs_shapes:
            continue
        pre += layers * vs_shapes[key][selector]["gpu_ms_median"]
    for j in range(decode_steps):
        key = (model, 1, prompt_n + j)
        if key in vs_shapes:
            dec += layers * vs_shapes[key][selector]["gpu_ms_median"]
    return pre, dec


def main() -> int:
    mod = load_arch_module()
    iso = mod.iso_index()
    iso = {k: dict(v) for k, v in iso.items()}
    fin = json.loads(ISO_FINAL.read_text())
    gemv_rows = {r["label"]: r for r in fin["rows"]
                 if r["model"] == "27b" and r["suite"] == "gemv" and r["B"] == 1}
    gemm32_rows = {r["label"]: r for r in fin["rows"]
                   if r["model"] == "27b" and r["suite"] == "gemm" and r["B"] == 32}
    # Replace Q8 family isolated timings with fast-state paired measurements.
    for fam in Q8_FAMILIES:
        if fam not in gemv_rows:
            continue
        r = gemv_rows[fam]
        k1 = ("projection_q8_gemv", f"{fam}_B1")
        if k1 in iso:
            iso[k1]["gpu_ms_median"] = r["optimized"]["group_ms"]
        k32 = ("projection_q8_gemm", f"{fam}_B32")
        if k32 in iso:
            if r["B"] == 1:
                # Try to find a B=32 row of the same family in final-isolated
                pass
    # B=32 rows available for subset of families; use indexed rows.
    for fam in Q8_FAMILIES:
        k32 = ("projection_q8_gemm", f"{fam}_B32")
        match = gemm32_rows.get(fam)
        if k32 in iso and match is not None:
            iso[k32]["gpu_ms_median"] = match["optimized"]["group_ms"]
        elif k32 in iso:
            # fallback: keep archived B32 timing scaled by the B=1 optimized/
            # incumbent ratio for this family (documented modeling estimate)
            r1 = gemv_rows.get(fam)
            if r1 is not None and r1["incumbent"]["group_ms"] > 0:
                ratio = r1["optimized"]["group_ms"] / r1["incumbent"]["group_ms"]
                iso[k32]["gpu_ms_median"] = iso[k32]["gpu_ms_median"] * ratio

    est = mod.Estimator(iso)
    vs_doc = json.loads(VS_MODEL.read_text())
    vs_shapes = {(r["model"], r["shape"]["B"], r["shape"]["slot0"]): r
                 for r in vs_doc["shape_timings"]}
    layers = 16
    prompt_n, decode_steps = 166, 47
    full_log = PDIR / "27b-g4-opt-card185-full.log"
    pre_log = PDIR / "27b-g4-opt-card185-prefill.log"
    fp, fk = parse_prof_text(full_log.read_text())
    pp, pk = parse_prof_text(pre_log.read_text())
    pre_non = mod.sum_categories([est.prefill_chunk(B, L0) for B, L0 in chunks_for(prompt_n)])
    pre_non["shared_rmsnorm"] += est.g("shared_rmsnorm", "rmsnorm_f32_exact_B1")
    pre_non["projection_bf16_output"] += est.g("projection_bf16_gemv", "output_logits_B1")
    dec_non = mod.sum_categories([est.decode_forward(prompt_n + j + 1)
                                  for j in range(decode_steps)])
    pre_non["attention_value_accum"] = 0.0
    dec_non["attention_value_accum"] = 0.0
    vs_pre, vs_dec = vsum_schedule_split(vs_shapes, "27b", prompt_n, decode_steps,
                                         layers, "optimized")
    pre_non["attention_value_accum"] = vs_pre
    dec_non["attention_value_accum"] = vs_dec
    meas_gpu_full_ms = fp.get("c_gpu_us", 0) / 1000.0
    meas_gpu_pre_ms = pp.get("c_gpu_us", 0) / 1000.0
    decode_wall_ms = fp.get("decode_us", 0) / 1000.0
    meas_gpu_dec_ms = max(0.0, meas_gpu_full_ms - meas_gpu_pre_ms)
    ratio = (meas_gpu_dec_ms / decode_wall_ms) if decode_wall_ms > 0 else 0.0
    subtraction_valid = 0.6 <= ratio <= 1.5

    def rows_out(d, meas):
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

    # Q8 combined view (projection_q8 + recurrent_output_projection, the latter
    # is the 48 linear ssm_out Q8 projections in the archived estimator).
    q8_dec = dec_non["projection_q8"] + dec_non["recurrent_output_projection"]
    q8_pre = pre_non["projection_q8"] + pre_non["recurrent_output_projection"]
    doc = {
        "description": "R003.G.2B new production q8opt graph=4 card185 category profile recalculation",
        "method": "Archived R003.G.1 Estimator with Q8 family timings replaced by final-isolated fast-state optimized timings; optimized vsum schedule from R003.G.2A shape timings; GPU active measured from command-buffer timeline",
        "profile_logs": {"full": str(full_log.relative_to(EXP)),
                         "prefill": str(pre_log.relative_to(EXP))},
        "prof_full": fp, "prof_prefill": pp,
        "kprof_q8_kernels": {
            "q8_0_projection_fused2_s32_r1_u16": fk.get("q8_0_projection_fused2_s32_r1_u16"),
            "q8_0_projection_fused2_t8_r4_b8": fk.get("q8_0_projection_fused2_t8_r4_b8"),
            "q8_0_projection_fused2_t8_r4_b4": fk.get("q8_0_projection_fused2_t8_r4_b4"),
        },
        "q8_combined_ms": {"decode": q8_dec, "prefill": q8_pre},
        "prefill": {
            "measured_gpu_active_ms": round(meas_gpu_pre_ms, 3),
            "measured_wall_engine_ms": round(pp.get("total_us", 0) / 1000.0, 3),
            "modeled_gpu_ms_sum": round(sum(pre_non.values()), 3),
            "unaccounted_ms": round(meas_gpu_pre_ms - sum(pre_non.values()), 3),
            "rows": rows_out(pre_non, meas_gpu_pre_ms),
        },
        "decode": {
            "measured_gpu_active_ms": round(meas_gpu_dec_ms, 3) if subtraction_valid else None,
            "measured_decode_us_ms": round(decode_wall_ms, 3),
            "profile_subtraction_valid": bool(subtraction_valid),
            "profile_subtraction_ratio_to_decode_us": round(ratio, 3),
            "measured_wall_engine_ms": round(max(0.0, (fp.get("total_us", 0) - pp.get("total_us", 0)) / 1000.0), 3),
            "modeled_gpu_ms_sum": round(sum(dec_non.values()), 3),
            "unaccounted_ms": round(meas_gpu_dec_ms - sum(dec_non.values()), 3) if subtraction_valid else None,
            "rows": rows_out(dec_non, meas_gpu_dec_ms if subtraction_valid else 0.0),
        },
        "modeled_vsum_ms": {"prefill": round(vs_pre, 4), "decode": round(vs_dec, 4)},
        "all_ok": bool(fp and pp and subtraction_valid),
    }
    (EV / "profile-categories.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"decode gpu_active={meas_gpu_dec_ms:.1f}ms subtraction_valid={subtraction_valid} "
          f"decode_us={decode_wall_ms:.1f}ms modeled={sum(dec_non.values()):.1f}ms "
          f"q8_combined={q8_dec:.1f}ms vsum={vs_dec:.1f}ms")
    print(f"prefill gpu_active={meas_gpu_pre_ms:.1f}ms modeled={sum(pre_non.values()):.1f}ms "
          f"q8_combined={q8_pre:.1f}ms")
    top = sorted([(r["key"], round(100.0 * r["gpu_ms_estimate"] / max(sum(dec_non.values()), 1e-9), 1))
                  for r in doc["decode"]["rows"]], key=lambda x: -x[1])[:8]
    print("decode top modeled shares:", top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
