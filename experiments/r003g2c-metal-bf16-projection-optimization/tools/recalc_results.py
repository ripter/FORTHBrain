#!/usr/bin/env python3
"""R003.G.2C — recalculate every performance statement from raw evidence.

Inputs (raw JSON under evidence/):
  isolated/final-isolated-b1-b7.json, isolated/final-isolated-b8-b32.json
  whole-engine-bench.json, paired-whole-engine.json
  whole-model/selectors-27b.log (device-measured L2/L3 rows per case)
  experiments/r003g2b-.../evidence/profile-categories.json (archived category
  model and KPROF counts used as the "before" profile)
Output: evidence/performance-analysis.json (chart/table source).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
G2B_PROFILE = ROOT / "experiments/r003g2b-metal-q8-projection-optimization/evidence/profile-categories.json"
LAYERS = 16


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def isolated_rows() -> list[dict]:
    rows = []
    for name in ("final-isolated-b1-b7.json", "final-isolated-b8-b32.json"):
        doc = load(EV / "isolated" / name)
        if doc:
            for r in doc["rows"]:
                B = r["B"]
                inc_tag = "a6" if B < 16 else "a6b4"
                if inc_tag not in r["group_ms"]:
                    inc_tag = "a6"
                a7 = r["group_ms"].get("a7")
                inc = r["group_ms"][inc_tag]
                k7 = r["kernels"].get("a7", {})
                rows.append({
                    "shape": r["shape"], "tensor": r["tensor"], "M": r["M"], "K": r["K"], "B": B,
                    "weight_bytes": r["weight_bytes"], "calls_per_forward": r["calls_per_forward"],
                    "incumbent_kernel": "bf16_a6_strict_dd_cert_s8" + ("_b4" if inc_tag == "a6b4" else ""),
                    "inc_ms": inc, "a7_ms": a7, "speedup": inc / a7 if a7 else None,
                    "inc_gb_s": r["group_gb_s"][inc_tag], "a7_gb_s": r["group_gb_s"].get("a7"),
                    "inc_gflops": r["group_gflops"][inc_tag], "a7_gflops": r["group_gflops"].get("a7"),
                    "a7_grid": k7.get("grid"), "a7_threads": k7.get("threads"),
                    "a7_l2_rows": k7.get("device_l2_rows"), "a7_l3_rows": k7.get("device_l3_rows"),
                    "a7_bit_diffs_vs_cpu": k7.get("bit_diffs"),
                    "sync_inc_command_ms": r["sync"][inc_tag]["command_ms"],
                    "sync_a7_command_ms": r["sync"]["a7"]["command_ms"],
                    "rounds": r["rounds"],
                })
    return rows


def by(rows, shape, B):
    for r in rows:
        if r["shape"] == shape and r["B"] == B:
            return r
    return None


def profile_model(rows: list[dict]) -> dict:
    prof = load(G2B_PROFILE)
    if not prof:
        return {}
    out = {}
    # decode (B=1), 47 committed steps in the archived card185 profile
    q, k, v = by(rows, "attn_q", 1), by(rows, "attn_k", 1), by(rows, "attn_v", 1)
    if q and k and v:
        inc = q["inc_ms"] + k["inc_ms"] + v["inc_ms"]
        allq = q["a7_ms"] + k["a7_ms"] + v["a7_ms"]             # a7 for Q, K and V
        # Default policy after the paired whole-engine evidence: a7 for every
        # M < 65536 projection at any batch (the earlier Q-decode carve-out is
        # reported separately as `q_incumbent` in the output).
        policy = allq
        q_inc = q["inc_ms"] + k["a7_ms"] + v["a7_ms"]            # earlier carve-out policy
        dec_before = next((r for r in prof["decode"]["rows"] if r["key"] == "projection_bf16_qkv"), None)
        base = dec_before["gpu_ms_estimate"]
        total_before = sum(r["gpu_ms_estimate"] for r in prof["decode"]["rows"])
        after_policy = total_before - base + base * policy / inc
        after_all = total_before - base + base * allq / inc
        out["decode"] = _categories(prof["decode"]["rows"], base, base * policy / inc,
                                    base * allq / inc, {"q": q["inc_ms"] / a7_or(q), "k": k["inc_ms"] / k["a7_ms"],
                                                        "v": v["inc_ms"] / v["a7_ms"],
                                                        "q_a7all": q["inc_ms"] / q["a7_ms"]})
        out["decode"]["modeled_total_ms_before"] = total_before
        out["decode"]["modeled_total_ms_after_policy"] = after_policy
        out["decode"]["modeled_total_ms_after_a7all"] = after_all
        out["decode"]["bf16_qkv_ms_before"] = base
        out["decode"]["bf16_qkv_ms_after_policy"] = base * policy / inc
        out["decode"]["bf16_qkv_ms_after_a7all"] = base * allq / inc
        out["decode"]["bf16_qkv_ms_after_carveout_policy"] = base * q_inc / inc
        out["decode"]["per_token_ms"] = {
            "incumbent": 16 * inc, "policy_a7": 16 * policy,
            "carveout_policy": 16 * q_inc,
            "graph2_note": "graph=2 runs Q/K/V decode on CPU R002 in bf16=auto; a7 does not apply",
        }
    # prefill (B=32 chunks), graph=4 dispatch
    q, k, v = by(rows, "attn_q", 32), by(rows, "attn_k", 32), by(rows, "attn_v", 32)
    if q and k and v:
        inc = q["inc_ms"] + k["inc_ms"] + v["inc_ms"]
        a7 = q["a7_ms"] + k["a7_ms"] + v["a7_ms"]
        pre_before = next((r for r in prof["prefill"]["rows"] if r["key"] == "projection_bf16_qkv"), None)
        base = pre_before["gpu_ms_estimate"]
        total_before = sum(r["gpu_ms_estimate"] for r in prof["prefill"]["rows"])
        out["prefill"] = _categories(prof["prefill"]["rows"], base, base * a7 / inc, base * a7 / inc,
                                     {"q": q["inc_ms"] / q["a7_ms"], "k": k["inc_ms"] / k["a7_ms"],
                                      "v": v["inc_ms"] / v["a7_ms"]})
        out["prefill"]["modeled_total_ms_before"] = total_before
        out["prefill"]["modeled_total_ms_after"] = total_before - base + base * a7 / inc
        out["prefill"]["bf16_qkv_ms_before"] = base
        out["prefill"]["bf16_qkv_ms_after"] = base * a7 / inc
        out["prefill"]["per_chunk_b32_ms"] = {
            "graph4_incumbent": 16 * inc, "graph4_a7": 16 * a7,
            "graph2_incumbent_q_only": 16 * q["inc_ms"], "graph2_a7_q_only": 16 * q["a7_ms"],
        }
    return out


def a7_or(r):
    return r["a7_ms"] if r.get("a7_ms") else r["inc_ms"]


def _categories(rows_before, key_ms, after_policy, after_all, ratios) -> dict:
    rows = []
    total_after = sum(r["gpu_ms_estimate"] for r in rows_before) - key_ms + after_policy
    for r in rows_before:
        if r["key"] == "projection_bf16_qkv":
            rows.append({**r, "ms_after_policy": after_policy, "ms_after_a7all": after_all})
        else:
            rows.append({**r, "ms_after_policy": r["gpu_ms_estimate"], "ms_after_a7all": r["gpu_ms_estimate"]})
    for r in rows:
        r["share_before_pct"] = 100.0 * r["gpu_ms_estimate"] / max(1e-9, sum(x["gpu_ms_estimate"] for x in rows_before))
        r["share_after_policy_pct"] = 100.0 * r["ms_after_policy"] / total_after
    top = sorted(rows, key=lambda x: -x["ms_after_policy"])[:5]
    return {"rows": rows, "isolated_speedups": ratios,
            "top_after_policy": [{"key": r["key"], "label": r["label"], "share_after_policy_pct": r["share_after_policy_pct"],
                                  "ms_after_policy": r["ms_after_policy"]} for r in top]}


def real_levels() -> dict:
    p = EV / "whole-model" / "selectors-27b.log"
    if not p.exists():
        return {}
    out = {}
    rows_a7 = 0
    l2 = l3 = 0
    for ln in p.read_text().splitlines():
        if not ln.startswith("BF16_USE "):
            continue
        kv = dict(tok.split("=", 1) for tok in ln.split()[1:] if "=" in tok)
        if kv.get("name", "").startswith("bf16all") or kv.get("ref_a7") == "0" and int(kv.get("tst_a7", 0)) > 0:
            out[kv["name"]] = {"a7_calls": int(kv.get("tst_a7", 0)), "l2_rows": int(kv.get("tst_l2", 0)),
                               "l3_rows": int(kv.get("tst_l3", 0))}
    return out


def whole_engine() -> dict:
    doc = load(EV / "whole-engine-bench.json")
    return doc["summary"] if doc else {}


def paired() -> dict:
    doc = load(EV / "paired-whole-engine.json")
    if not doc:
        return {}
    out = {}
    for wl, rec in doc["results"].items():
        out[wl] = {g: {
            "reps": p["reps"],
            "prefill_ratio_median": p["ratios"]["prefill_us"]["median"],
            "decode_ratio_median": p["ratios"]["decode_us"]["median"],
            "prefill_improvement_pct": p["ratios"]["prefill_tps"]["improvement_pct"],
            "decode_improvement_pct": p["ratios"]["decode_tps"]["improvement_pct"],
            "e2e_ratio_median": p["ratios"]["total_us"]["median"],
            "gpu_active_ratio_median": p["ratios"]["gpu_exec_us"]["median"],
            "checks": p["checks"], "optimizer_rows": p["optimizer_rows"],
        } for g, p in rec["pairs"].items()}
    return out


def main() -> int:
    rows = isolated_rows()
    doc = {
        "isolated": {
            "rows": rows,
            "note": "GPU execution time of grouped repeated dispatches (kernel time), paired A/B; "
                    "logical bandwidth is weight bytes / GPU time, not DRAM traffic",
        },
        "profile_model": profile_model(rows),
        "whole_engine": whole_engine(),
        "paired_whole_engine": paired(),
        "real_activation_levels": real_levels(),
    }
    pm = doc["profile_model"]
    if pm.get("decode"):
        d = pm["decode"]
        share = d["bf16_qkv_ms_before"] / d["modeled_total_ms_before"]
        doc["amdahl_decode"] = {
            "modeled_bf16_qkv_share_before": share,
            "policy_ratio": d["bf16_qkv_ms_after_policy"] / d["bf16_qkv_ms_before"],
            "policy_projected_speedup": d["modeled_total_ms_before"] / d["modeled_total_ms_after_policy"],
            "carveout_policy_ratio": d["bf16_qkv_ms_after_carveout_policy"] / d["bf16_qkv_ms_before"],
            "note": "conditional GPU-active projection from the modeled category model; not a measurement",
        }
    if pm.get("prefill"):
        p = pm["prefill"]
        doc["amdahl_prefill"] = {
            "modeled_bf16_qkv_share_before": p["bf16_qkv_ms_before"] / p["modeled_total_ms_before"],
            "ratio": p["bf16_qkv_ms_after"] / p["bf16_qkv_ms_before"],
            "projected_speedup": p["modeled_total_ms_before"] / p["modeled_total_ms_after"],
        }
    (EV / "performance-analysis.json").write_text(json.dumps(doc, indent=1) + "\n")
    print("isolated rows:", len(rows))
    for r in rows:
        print(f"  {r['shape']:7s} B={r['B']:2d} inc {r['inc_ms']*1000:9.1f}us a7 {r['a7_ms']*1000:9.1f}us "
              f"x{r['speedup']:.3f} L2={r['a7_l2_rows']} L3={r['a7_l3_rows']}")
    if pm.get("decode"):
        print("decode per token (ms):", pm["decode"]["per_token_ms"])
        print("amdahl decode:", doc["amdahl_decode"])
    if pm.get("prefill"):
        print("prefill per B=32 chunk (ms):", pm["prefill"]["per_chunk_b32_ms"])
        print("amdahl prefill:", doc["amdahl_prefill"])
    print("whole_engine workloads:", list(doc["whole_engine"].keys()))
    print("paired workloads:", list(doc["paired_whole_engine"].keys()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
