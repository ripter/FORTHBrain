#!/usr/bin/env python3
"""R002.B — compare this round's measurements against the archived baselines.

Reads benchmark-results.json (produced by collect_results.py from the raw logs)
and the archived result files of 009I.4A and R002.S, then emits comparison
tables (markdown on stdout, machine-readable comparison.json alongside).

Only like-for-like rows are compared: same model, same tensor/shape, same kernel
name, same worker count, same measurement definition. Anything that cannot be
matched is reported as unmatched rather than compared.
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/r002b-benchmark-round"
MINE = EXP / "benchmark-results.json"
OUT = EXP / "comparison.json"

I4A = ROOT / "experiments/009i4a-performance-characterization"
R002S = ROOT / "experiments/r002s-m3-max-optimization-spike"


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def pct(mine: float, base: float) -> float:
    return round((mine - base) / base * 100.0, 2) if base else float("nan")


def main() -> int:
    mine = load(MINE)
    if mine is None:
        print("benchmark-results.json missing; run collect_results.py first")
        return 2
    i4a_scaling = load(I4A / "worker-scaling-results.json")
    i4a_bw = load(I4A / "memory-bandwidth-results.json")
    r002s = load(R002S / "current-bottlenecks.json")

    out: dict = {"dram": [], "sweeps": {}, "isolated_kernels": [], "kernels_small": [],
                 "decode": {}, "notes": []}

    # ---- DRAM read ceiling ------------------------------------------------
    print("## DRAM read ceiling (GB/s, median of 7)\n")
    print("| threads | R002.B | 009I.4A | delta |")
    print("|---:|---:|---:|---:|")
    base_dram = {row["threads"]: row for row in (i4a_bw or {}).get(
        "measured_hardware_cpu_dram_read_ceiling", [])}
    for row in mine["hardware"]["dram_read"]:
        base = base_dram.get(row["threads"])
        b = base["median_gbs"] if base else None
        out["dram"].append({"threads": row["threads"], "mine": row["median_gbs"],
                            "archived": b, "delta_pct": pct(row["median_gbs"], b) if b else None})
        print(f"| {row['threads']} | {row['median_gbs']:.2f} | "
              f"{b:.2f} | {pct(row['median_gbs'], b):+.2f}% |" if b else
              f"| {row['threads']} | {row['median_gbs']:.2f} | – | – |")

    # ---- complete-model worker sweeps -------------------------------------
    for model, key in (("08b", "complete_model_scaling_0_8b_after_optimizations"),
                       ("27b", "complete_model_scaling_27b_after_optimizations")):
        archived = {e["meta"]["workers"]: e for e in (i4a_scaling or {}).get(key, [])}
        rows = []
        print(f"\n## {model.upper()} complete-model worker sweep "
              f"(W2: 13-token prompt; medians of 3)\n")
        print("| nw | decode ms/tok (mine) | (009I.4A) | delta | prefill tok/s (mine) | (009I.4A) |")
        print("|---:|---:|---:|---:|---:|---:|")
        for nw in sorted(mine["model"]["sweeps"][model], key=lambda k: int(k[2:])):
            data = mine["model"]["sweeps"][model][nw]
            if "w2_median_decode_ms_per_token" not in data:
                continue
            m_dec = data["w2_median_decode_ms_per_token"]
            m_pre = data.get("w2_median_prefill_tok_per_s")
            entry = archived.get(int(nw[2:]))
            a_dec = a_pre = None
            if entry:
                w2 = entry["w2_short"]
                calls = w2.get("decode_fwd_calls") or (w2.get("generated_tokens", 1) - 1)
                a_dec = round(w2["decode_us"]["median"] / calls / 1000.0, 3)
                a_pre = round(13 / (w2["prefill_us"]["median"] / 1e6), 3)
            rows.append({"nw": int(nw[2:]), "mine_decode_ms_per_tok": m_dec,
                         "archived_decode_ms_per_tok": a_dec,
                         "delta_pct": pct(m_dec, a_dec) if a_dec else None,
                         "mine_prefill_tok_per_s": m_pre, "archived_prefill_tok_per_s": a_pre})
            print(f"| {nw[2:]} | {m_dec:.3f} | "
                  f"{a_dec:.3f} | {pct(m_dec, a_dec):+.2f}% | {m_pre} | {a_pre} |"
                  if a_dec else f"| {nw[2:]} | {m_dec:.3f} | – | – | {m_pre} | – |")
        out["sweeps"][model] = rows

    # ---- isolated kernel scaling -----------------------------------------
    archived_iso = {}
    for key in ("isolated_kernel_scaling_0_8b", "isolated_kernel_scaling_27b"):
        for row in (i4a_scaling or {}).get(key, []):
            archived_iso[(row["model"], row["label"], row["kernel"], row["workers"])] = row
    print("\n## Isolated kernel scaling (median us; same tensor, kernel, worker count)\n")
    print("| model | label | kernel | nw | mine | 009I.4A | delta |")
    print("|---|---|---|---:|---:|---:|---:|")
    for key in sorted(mine["kernels"]["isolated_scaling"]):
        for row in mine["kernels"]["isolated_scaling"][key]:
            if row.get("label") in (None, "dispatch"):
                continue
            base = archived_iso.get((row["model"], row["label"], row["kernel"], row["nw"]))
            a = base["median_us"] if base else None
            m = row["med_us"]
            out["isolated_kernels"].append({
                "model": row["model"], "label": row["label"], "kernel": row["kernel"],
                "nw": row["nw"], "mine_us": m, "archived_us": a,
                "delta_pct": pct(m, a) if a else None})
            if a:
                print(f"| {row['model']} | {row['label']} | {row['kernel']} | {row['nw']} | "
                      f"{m:.0f} | {a:.0f} | {pct(m, a):+.1f}% |")

    # ---- small-model real-tensor kernel bandwidth -------------------------
    fresh = (r002s or {}).get("fresh_r002s_kernel_measurements_small_model", {})
    mapping = {
        (8, 1): "q8_0_ffn_gate_M3584_K1024_nw1_gbs",
        (8, 8): "q8_0_ffn_gate_M3584_K1024_nw8_gbs",
        (1, 1): "f16_attn_q_M4096_K1024_nw1_gbs",
        (1, 8): "f16_attn_q_M4096_K1024_nw8_gbs",
        (30, 1): "bf16_attn_q_M4096_K1024_nw1_gbs",
        (30, 8): "bf16_attn_q_M4096_K1024_nw8_gbs",
    }
    print("\n## 0.8B real-tensor GEMV bandwidth (GB/s, normalised)\n")
    print("| fmt | nw | mine | R002.S | delta |")
    print("|---|---:|---:|---:|---:|")
    for row in mine["kernels"]["small_08b_real_tensors"]:
        if row["kind"] != "gemv" or row["gbs"] is None:
            continue
        key = mapping.get((row["fmt"], row["nw"]))
        a = fresh.get(key) if key else None
        out["kernels_small"].append({"fmt": row["fmt"], "nw": row["nw"], "mine_gbs": row["gbs"],
                                     "archived_gbs": a, "delta_pct": pct(row["gbs"], a) if a else None})
        print(f"| {row['fmt']} | {row['nw']} | {row['gbs']:.2f} | "
              f"{a if a else '–'} | {pct(row['gbs'], a):+.2f}% |" if a else
              f"| {row['fmt']} | {row['nw']} | {row['gbs']:.2f} | – | – |")

    # ---- decode benches ---------------------------------------------------
    print("\n## Decode benches (tok/s incl. sampling)\n")
    print("| bench | mine (pass1/pass2) | R002.S archived |")
    print("|---|---|---|")
    fresh_model = (r002s or {}).get("fresh_r002s_complete_model", {})
    for name, row_key, arch_key in (
        ("0.8B 8w batch 8", "decode_08b_8w", "qwen35_08b_nw8_batch8"),
        ("27B 10w batch 8", "decode_27b_10w", "qwen38_27b_nw10_batch8"),
    ):
        rows = [r for r in mine["model"][row_key] if r["label"] != "warmup"]
        values = [r["tok_per_s"] for r in rows if r["tok_per_s"]]
        arch = fresh_model.get(arch_key, {}).get("decode_tok_per_s_range_incl_sample")
        out["decode"][row_key] = {"mine_tok_per_s": values, "archived_range": arch}
        print(f"| {name} | {'/'.join(f'{v:.2f}' for v in values)} | {arch} |")

    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
