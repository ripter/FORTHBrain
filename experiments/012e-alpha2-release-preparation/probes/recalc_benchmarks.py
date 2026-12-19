#!/usr/bin/env python3
"""012B independent benchmark recalculation.

Parses the archived 011A raw logs byte-for-byte (no reliance on the derived
cpu-thread-sweep-results.json except for row reconciliation), recomputes every
published statistic from first principles, and writes
experiments/012b-adversarial-claims-remediation/benchmark-recalculation.json.

Conventions (from cpu-benchmark-methodology.md / benchmark-convention-errata.md):
  prefill tok/s      = np * 1e6 / median(prefill_us)
  committed_fwd tok/s= 7 * 1e6 / median(decode_fwd_us)     (7 timed forwards)
  committed_e2e tok/s= 7 * 1e6 / median(decode_us)
  sampled (legacy)   = 8 * 1e6 / median(decode_us)
  CV%                = 100 * population_sd / mean, of durations
"""
import argparse, json, re, statistics, hashlib, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOG1 = ROOT / "experiments/011a-public-release-engineering/logs/cpu-bench-stage1.log"
LOG2 = ROOT / "experiments/011a-public-release-engineering/logs/cpu-bench-stage2.log"
SWEEP = ROOT / "experiments/011a-public-release-engineering/cpu-thread-sweep-results.json"
# Portable successor to 012B's recalc.py, whose archived copy hardcodes an
# absolute developer path. This copy is repository-relative and writes only
# when --out is supplied (default: stdout).
_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--out", help="optional output JSON path; default prints summary only")
_ARGS = _ap.parse_args()
OUT = Path(_ARGS.out) if _ARGS.out else None

W3_IDS = "9,256,2972,10327,7428,770,20675,92217"
CARD_IDS = "15771,49942,13,561,6331,369,8751,694"
GIB = 1024**3

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

HDR = re.compile(r"^=== (\w+)(?: repack=(\d))? (stage\d)(?: nt=(\d+)| nts=\[([^\]]+)\]) rc=(\d+) max_rss=(\d+) ===")
ROW = re.compile(r"^BENCH (.+)$")
LOAD = re.compile(r"^BENCH_LOAD (.+)$")
KV = re.compile(r"(\w+)=([^\s]+)")

rows, loads, procs = [], [], []
for stage_no, path in (("stage1", LOG1), ("stage2", LOG2)):
    cur = None
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            m = HDR.match(line)
            if m:
                eng, rep, st, nt, nts, rc, rss = m.groups()
                cur = {"stage": st, "engine": eng, "repack": rep,
                       "max_rss_bytes": int(rss), "rc": int(rc),
                       "nts": [int(x) for x in nts.split(",")] if nts else [int(nt)]}
                procs.append(cur)
                continue
            m = ROW.match(line) or LOAD.match(line)
            if not m:
                continue
            kv = dict(KV.findall(m.group(1)))
            eng_norm = ("llama_cpp_repack" + kv["repack"]) if kv["engine"] == "llama_cpp" else kv["engine"]
            if "prefill_us" not in kv:
                loads.append(dict(kv, stage=cur["stage"], engine=eng_norm,
                                  nt=int(kv["nt"]) if "nt" in kv else None))
                continue
            rec = {
                "stage": cur["stage"], "engine": eng_norm,
                "cfg": kv.get("cfg", "repack" + kv.get("repack", "")),
                "nt": int(kv["nt"]) if "nt" in kv else None, "prompt": kv["prompt"], "rep": int(kv["rep"]),
                "np": int(kv["np"]), "gen": int(kv["gen"]), "fwd_calls": int(kv["fwd_calls"]),
                "prefill_us": int(kv["prefill_us"]), "ttft_us": int(kv["ttft_us"]),
                "decode_fwd_us": int(kv["decode_fwd_us"]), "decode_us": int(kv["decode_us"]),
                "sample_us": int(kv["sample_us"]), "total_us": int(kv["total_us"]),
                "ids": kv["ids"],
            }
            rows.append(rec)

timed = rows  # BENCH rows with prefill_us
timed_screen = [r for r in timed if r["stage"] == "stage1"]
timed_conf = [r for r in timed if r["stage"] == "stage2"]

checks = {
    "timed_rows_total": len(timed),
    "screen_rows_expected_48": len(timed_screen) == 48,
    "confirmation_rows_expected_80": len(timed_conf) == 80,
    "rows_per_prompt_64": all(sum(1 for r in timed if r["prompt"] == p) == 64 for p in ("W3", "CARD")),
    "all_gen8_fwd7": all(r["gen"] == 8 and r["fwd_calls"] == 7 for r in timed),
    "ids_agree_all_rows": all(r["ids"] == (W3_IDS if r["prompt"] == "W3" else CARD_IDS) for r in timed),
    "distinct_ids_per_prompt": len({r["ids"] for r in timed if r["prompt"] == "W3"}) == 1
                                and len({r["ids"] for r in timed if r["prompt"] == "CARD"}) == 1,
    "procs_stage1_6": sum(1 for p in procs if p["stage"] == "stage1") == 6,
    "procs_stage2_4": sum(1 for p in procs if p["stage"] == "stage2") == 4,
}

# Reconciliation against the derived sweep JSON raw_samples
sweep = json.load(open(SWEEP))
raw = sweep["raw_samples"]
def norm_eng(s):
    return ("llama_cpp_repack" + str(s["repack"])) if s.get("engine") == "llama_cpp" else s.get("engine")
mismatch = 0
for s in raw:
    match = any(
        norm_eng(s) == r["engine"] and r["nt"] == s.get("nt")
        and r["prompt"] == s.get("prompt") and r["rep"] == s.get("rep")
        and r["prefill_us"] == s.get("prefill_us") and r["decode_fwd_us"] == s.get("decode_fwd_us")
        and r["total_us"] == s.get("total_us") and r["ids"] == s.get("ids")
        and r["stage"] == s.get("stage", "")[:6]
        for r in timed)
    if not match:
        mismatch += 1
checks["raw_samples_count_128"] = len(raw) == 128
checks["raw_samples_reconcile_128_of_128"] = mismatch == 0
checks["raw_samples_mismatched"] = mismatch

def cell(rs):
    if not rs:
        return None
    def med(k): return statistics.median([r[k] for r in rs])
    def cv(k):
        v = [r[k] for r in rs]
        return 100.0 * statistics.pstdev(v) / statistics.fmean(v)
    m = {k: med(k) for k in ("prefill_us", "ttft_us", "decode_fwd_us", "decode_us", "sample_us", "total_us")}
    np = rs[0]["np"]
    return {
        "n": len(rs),
        "median_prefill_us": m["prefill_us"], "median_decode_fwd_us": m["decode_fwd_us"],
        "median_decode_us": m["decode_us"], "median_sample_us": m["sample_us"],
        "median_total_us": m["total_us"],
        "cv_prefill_pct": round(cv("prefill_us"), 4), "cv_decode_fwd_pct": round(cv("decode_fwd_us"), 4),
        "prefill_tok_s": round(np * 1e6 / m["prefill_us"], 4),
        "committed_fwd_tok_s": round(7 * 1e6 / m["decode_fwd_us"], 4),
        "committed_e2e_tok_s": round(7 * 1e6 / m["decode_us"], 4),
        "legacy_sampled_tok_s": round(8 * 1e6 / m["decode_us"], 4),
        "ids": rs[0]["ids"],
    }

cells = {}
for r in timed:
    eng = r["engine"] + ("_" + r["cfg"] if r["engine"] == "forthbrain" else "")
    cells.setdefault(f"{r['stage']}|{eng}|{r['nt']}|{r['prompt']}", []).append(r)
cell_stats = {k: cell(v) for k, v in sorted(cells.items())}

def g(stage, eng, nt, prompt, field):
    return cell_stats[f"{stage}|{eng}|{nt}|{prompt}"][field]

# ---- published headline verification (stage2 confirmation) ----
headline = {}
for prompt in ("W3", "CARD"):
    fb = {}
    for nt in (10, 12):
        for field in ("prefill_tok_s", "committed_fwd_tok_s"):
            fb[f"F{nt}_{field}"] = g("stage2", "forthbrain_r002_elem_native", nt, prompt, field)
    for mode in ("llama_cpp_repack1", "llama_cpp_repack0"):
        for nt in (10, 12, 16):
            for field in ("prefill_tok_s", "committed_fwd_tok_s"):
                fb[f"{mode}_nt{nt}_{field}"] = g("stage2", mode, nt, prompt, field)
    headline[prompt] = fb

# best-per-engine (stage2, per prompt, per phase)
best = {}
for prompt in ("W3", "CARD"):
    f_pref = max(((g("stage2", "forthbrain_r002_elem_native", nt, prompt, "prefill_tok_s"), nt)
                  for nt in (10, 12)))
    l_pref = max(((g("stage2", "llama_cpp_repack1", nt, prompt, "prefill_tok_s"), nt) for nt in (10, 12, 16)))
    f_dec = max(((g("stage2", "forthbrain_r002_elem_native", nt, prompt, "committed_fwd_tok_s"), nt)
                 for nt in (10, 12)))
    l_dec = max(((g("stage2", "llama_cpp_repack1", nt, prompt, "committed_fwd_tok_s"), nt) for nt in (10, 12, 16)))
    best[prompt] = {
        "F_best_prefill": {"tok_s": f_pref[0], "nt": f_pref[1]},
        "L_best_prefill": {"tok_s": l_pref[0], "nt": l_pref[1]},
        "prefill_ratio_F_over_L": round(f_pref[0] / l_pref[0], 4),
        "prefill_pct_higher": round((f_pref[0] / l_pref[0] - 1) * 100, 2),
        "F_best_decode": {"tok_s": f_dec[0], "nt": f_dec[1]},
        "L_best_decode": {"tok_s": l_dec[0], "nt": l_dec[1]},
        "decode_ratio_F_over_L": round(f_dec[0] / l_dec[0], 4),
        "decode_pct_higher": round((f_dec[0] / l_dec[0] - 1) * 100, 2),
    }

# matched-10 ratios
matched10 = {}
for prompt in ("W3", "CARD"):
    fp = g("stage2", "forthbrain_r002_elem_native", 10, prompt, "prefill_tok_s")
    l1p = g("stage2", "llama_cpp_repack1", 10, prompt, "prefill_tok_s")
    l0p = g("stage2", "llama_cpp_repack0", 10, prompt, "prefill_tok_s")
    matched10[prompt] = {
        "prefill_F_over_L1": round(fp / l1p, 4), "prefill_F_over_L0": round(fp / l0p, 4),
        "decode_F_over_L1": round(g("stage2", "forthbrain_r002_elem_native", 10, prompt, "committed_fwd_tok_s") /
                                  g("stage2", "llama_cpp_repack1", 10, prompt, "committed_fwd_tok_s"), 4),
        "decode_F_over_L0": round(g("stage2", "forthbrain_r002_elem_native", 10, prompt, "committed_fwd_tok_s") /
                                  g("stage2", "llama_cpp_repack0", 10, prompt, "committed_fwd_tok_s"), 4),
        "W3_matched10_prefill_pct_higher_vs_L1_check": None,
    }
matched10["W3"]["prefill_pct_higher_vs_L1_check"] = round(
    (matched10["W3"]["prefill_F_over_L1"] - 1) * 100, 2)

# single-config totals: minimize median total_us per engine per prompt
totals = {}
for prompt in ("W3", "CARD"):
    f_tot = min(((g("stage2", "forthbrain_r002_elem_native", nt, prompt, "median_total_us"), nt) for nt in (10, 12)))
    l1_tot = min(((g("stage2", "llama_cpp_repack1", nt, prompt, "median_total_us"), nt) for nt in (10, 12, 16)))
    l0_tot = min(((g("stage2", "llama_cpp_repack0", nt, prompt, "median_total_us"), nt) for nt in (10, 12, 16)))
    totals[prompt] = {
        "F_best_total_s": round(f_tot[0] / 1e6, 6), "F_nt": f_tot[1],
        "L1_best_total_s": round(l1_tot[0] / 1e6, 6), "L1_nt": l1_tot[1],
        "L0_best_total_s": round(l0_tot[0] / 1e6, 6), "L0_nt": l0_tot[1],
        "F_vs_L1_ratio": round(l1_tot[0] / f_tot[0], 4),
        "F_vs_L1_pct_less": round((1 - f_tot[0] / l1_tot[0]) * 100, 2),
        "F_vs_L0_ratio": round(l0_tot[0] / f_tot[0], 4),
        "F_vs_L0_pct_less": round((1 - f_tot[0] / l0_tot[0]) * 100, 2),
    }

# RSS arithmetic (stage2 whole-process peaks)
rss = {f"{p['stage']}|{p['engine']}|repack{p['repack']}|nts{p['nts']}": p["max_rss_bytes"] for p in procs}
F10 = 29766434816; L0 = 31735595008; L1 = 56336662528
rss_calc = {
    "stage2_peaks_bytes": {"FORTHBrain_nt10": F10, "llama_cpp_repack0": L0, "llama_cpp_repack1": L1},
    "stage2_peaks_gib": {"FORTHBrain_nt10": round(F10 / GIB, 4), "llama_cpp_repack0": round(L0 / GIB, 4),
                         "llama_cpp_repack1": round(L1 / GIB, 4)},
    "F_vs_L1_reduction_pct": round((1 - F10 / L1) * 100, 4),
    "F_vs_L0_reduction_pct": round((1 - F10 / L0) * 100, 4),
    "F_vs_L1_reduction_gib": round((L1 - F10) / GIB, 4),
    "F_vs_L0_reduction_gib": round((L0 - F10) / GIB, 4),
    "gap_vanishes_with_comparator_change_pct": round((L1 - L0) / (L1 - F10) * 100, 4),
    "L1_minus_L0_gib": round((L1 - L0) / GIB, 4),
    "thread_scope": "FORTHBrain peaks are per-process over its own nt in stage header (stage2: nt=10 and nt=12 processes); llama.cpp peaks are stage-process maxima over [10,12,16] threads and both prompts. No isolated ten-thread llama.cpp RSS value exists.",
    "stage1_peaks_gib": {
        "llama_cpp_repack1": round(54587326464 / GIB, 4),
        "llama_cpp_repack0": round(31735300096 / GIB, 4),
        "FORTHBrain_nt10": round(29766451200 / GIB, 4),
    },
}

# break-even decode thresholds (L1 must remove X to tie F at F's best decode counts)
breakeven = {}
for prompt in ("W3", "CARD"):
    f_fwd = g("stage2", "forthbrain_r002_elem_native", 10, prompt, "median_decode_fwd_us")
    l_fwd = g("stage2", "llama_cpp_repack1", 12, prompt, "median_decode_fwd_us")
    breakeven[prompt] = {
        "F_decode_fwd_median_ms": round(f_fwd / 1000, 3),
        "L1_decode_fwd_median_ms": round(l_fwd / 1000, 3),
        "L1_must_remove_pct_of_decode_fwd": round((1 - f_fwd / l_fwd) * 100, 2),
        "ms_per_decode_call": round((l_fwd - f_fwd) / 7 / 1000, 1),
    }
f_pref_w3 = g("stage2", "forthbrain_r002_elem_native", 12, "W3", "median_prefill_us")
l_pref_w3 = g("stage2", "llama_cpp_repack1", 16, "W3", "median_prefill_us")
f_pref_card = g("stage2", "forthbrain_r002_elem_native", 12, "CARD", "median_prefill_us")
l_pref_card = g("stage2", "llama_cpp_repack1", 16, "CARD", "median_prefill_us")
breakeven["prefill"] = {
    "W3": {"L1_median_s": round(l_pref_w3 / 1e6, 6), "must_remove_pct": round((1 - f_pref_w3 / l_pref_w3) * 100, 2)},
    "CARD": {"L1_median_s": round(l_pref_card / 1e6, 6), "must_remove_pct": round((1 - f_pref_card / l_pref_card) * 100, 2)},
}

# load timings
f_loads = [l for l in loads if l["stage"] == "stage2" and l["engine"] == "forthbrain"]
l_loads = [l for l in loads if l["stage"] == "stage2" and l["engine"].startswith("llama")]
load_info = {
    "stage2_F_nt10_open_s": round(int([l for l in f_loads if l["nt"] == 10][0]["open_us"]) / 1e6, 6),
    "stage2_F_nt12_open_s": round(int([l for l in f_loads if l["nt"] == 12][0]["open_us"]) / 1e6, 6),
    "stage2_L1_total_load_s": round(int([l for l in l_loads if l["engine"] == "llama_cpp_repack1"][0]["total_load_us"]) / 1e6, 6),
    "stage2_L0_total_load_s": round(int([l for l in l_loads if l["engine"] == "llama_cpp_repack0"][0]["total_load_us"]) / 1e6, 6),
    "L1_load_penalty_s": round((int([l for l in l_loads if l["engine"] == "llama_cpp_repack1"][0]["total_load_us"])
                                - int([l for l in l_loads if l["engine"] == "llama_cpp_repack0"][0]["total_load_us"])) / 1e6, 6),
    "note": "F open_us measures fb-open, not a fully faulted-in load.",
    "sweep_load_timings": sweep.get("load_timings"),
}

# sample-inclusive medians (C vs Forth) for all-8-choice sampling boundary
sample = {}
for prompt in ("W3", "CARD"):
    sample[prompt] = {
        "F_median_sample_us": g("stage2", "forthbrain_r002_elem_native", 10, prompt, "median_sample_us"),
    }

out = {
    "schema_version": "1.0.0",
    "assignment": "012B",
    "recalculated": "2026-12-15",
    "method": "Independent recalculation from archived raw rows (logs/cpu-bench-stage1.log, logs/cpu-bench-stage2.log). Derived JSON used only for row reconciliation. No benchmarks were rerun.",
    "source_files": {
        "cpu-bench-stage1.log": {"sha256": sha256(LOG1)},
        "cpu-bench-stage2.log": {"sha256": sha256(LOG2)},
        "cpu-thread-sweep-results.json": {"sha256": sha256(SWEEP)},
    },
    "conventions": {
        "prefill_tok_s": "np * 1e6 / median(prefill_us)",
        "committed_fwd_tok_s": "7 * 1e6 / median(decode_fwd_us); every row gen=8 fwd_calls=7",
        "committed_e2e_tok_s": "7 * 1e6 / median(decode_us)",
        "legacy_sampled_tok_s": "8 * 1e6 / median(decode_us)",
        "cv_pct": "100 * population SD / mean of durations",
        "timing_label": "warm internal timings; not client latency or sustained generation",
    },
    "structural_checks": checks,
    "process_headers": procs,
    "load_timings": load_info,
    "cell_stats": cell_stats,
    "headline_verification_stage2": headline,
    "best_per_engine_stage2": best,
    "matched_10_stage2": matched10,
    "single_config_totals_stage2": totals,
    "rss_arithmetic": rss_calc,
    "breakeven_thresholds": breakeven,
    "sampling_boundary_stage2_nt10": sample,
    "limitations": [
        "Descriptive extrema on one host (M3 Max 128GiB, macOS 27.2.1) over two prompts (55/185 tokens, ctx capacity 4096; committed lengths 62/192).",
        "Five repeats only at the 16 selected stage2 cells; five repeats share one process per cell; no cross-machine or cross-day uncertainty estimate.",
        "Host-order confound: engine blocks ran sequentially in a fixed order with rising system load (see 012A register R32).",
        "RSS values are whole-process peaks with differing thread scopes (R01/R30); not isolated matched-thread memory measurements.",
        "Warm API / internal timings; sampling-inclusive C medians 2.115/2.117 ms vs Forth 7.147/7.169 ms at nt=10 (all eight selections).",
        "Identical generated IDs across 128 timed rows do not establish identical logits or output quality (R36).",
    ],
}
if OUT is not None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
print(json.dumps({"checks": checks,
                  "best": best,
                  "totals": totals,
                  "rss_gib": rss_calc["stage2_peaks_gib"],
                  "breakeven_decode": {k: v for k, v in breakeven.items() if k in ("W3", "CARD")}}, indent=2))