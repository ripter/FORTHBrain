#!/usr/bin/env python3
"""R003.G.1 — Owner-readable SVG + PNG performance charts (Charts A–D)."""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_png(svg_path: Path, png_path: Path) -> None:
    txt = svg_path.read_text()
    m = re.search(r'width="(\d+)"\s+height="(\d+)"', txt)
    w, h = (int(m.group(1)), int(m.group(2))) if m else (1600, 1000)
    tmp_svg = png_path.parent / f".tmp-{svg_path.name}"
    inner = re.sub(r'^<svg[^>]*>', '', txt, count=1)
    inner = re.sub(r'</svg>\s*$', '', inner)
    side = max(w, h)
    sq = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{side}" height="{side}" '
          f'viewBox="0 0 {side} {side}" font-family="Helvetica">'
          f'<rect width="{side}" height="{side}" fill="#ffffff"/>{inner}</svg>\n')
    tmp_svg.write_text(sq)
    scale = 2
    size = side * scale
    p = subprocess.run(["qlmanage", "-t", "-s", str(size), "-o", str(png_path.parent), str(tmp_svg)],
                       capture_output=True, text=True)
    gen = png_path.parent / f"{tmp_svg.name}.png"
    if p.returncode != 0 or not gen.exists():
        tmp_svg.unlink(missing_ok=True)
        raise RuntimeError(f"qlmanage failed: {p.stderr or p.stdout}")
    cp = subprocess.run(["magick", str(gen), "-crop", f"{w*scale}x{h*scale}+0+0",
                         "+repage", str(png_path)], capture_output=True, text=True)
    if cp.returncode != 0:
        cp = subprocess.run(["sips", "-c", str(h*scale), str(w*scale), str(gen),
                             "--out", str(png_path)], capture_output=True, text=True)
    gen.unlink(missing_ok=True)
    tmp_svg.unlink(missing_ok=True)
    if cp.returncode != 0:
        raise RuntimeError(f"PNG crop failed: {cp.stderr or cp.stdout}")


def write_svg(name: str, w: int, h: int, body: list[str]) -> Path:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" font-family="Helvetica">\n'
           + "\n".join(body) + "\n</svg>\n")
    p = EV / f"{name}.svg"
    p.write_text(svg)
    render_png(p, EV / f"{name}.png")
    return p


def chart_a(perf: dict) -> None:
    W, H = 1700, 1050
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="34" text-anchor="middle" font-size="22" font-weight="700" fill="#0f172a">Chart A — Current FORTHBrain vs Current llama.cpp Metal (Qwen3.8-27B, same GGUF)</text>')
    b.append(f'<text x="{W/2}" y="58" text-anchor="middle" font-size="12" fill="#475569">Apple M3 Max 128 GiB, macOS 27.3 — warm engine-internal medians of rotated reps, ctx 4096, batch 32, greedy, 48 new tokens (47 decode steps); same prompt token IDs; shared host (see methodology). Actual fresh measurements.</text>')
    wls = ["w3_short", "card185", "long512"]
    labels = {"w3_short": "55-token prompt", "card185": "166-token prompt", "long512": "547-token prompt"}
    series = [
        ("cpu_r002", "CPU R002", "#64748b"),
        ("metal_g2", "Metal graph=2", "#0ea5e9"),
        ("metal_g3", "Metal graph=3", "#2563eb"),
        ("metal_g4", "Metal graph=4", "#dc2626"),
        ("llamacpp", "llama.cpp Metal (current)", "#9333ea"),
    ]
    panels = [
        (30, 90, 810, 880, "Prefill throughput (tok/s)", "prefill"),
        (860, 90, 810, 880, "Committed decode throughput (tok/s)", "decode"),
    ]
    for x0, y0, pw, ph, title, mode in panels:
        b.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
        b.append(f'<text x="{x0+pw/2}" y="{y0+28}" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        px, py = x0 + 70, y0 + 70
        plot_w, plot_h = pw - 100, ph - 190
        vals_all = []
        data = []
        for wl in wls:
            row = []
            for key, lab, col in series:
                if key == "llamacpp":
                    v = perf["llamacpp"]["27b"]["workloads"][wl]["internal_prefill_tps" if mode == "prefill" else "sse_committed_decode_tps"]["median"]
                else:
                    v = perf["models"]["27b"]["workloads"][wl]["engines"][key][mode + "_tps"]["median"]
                row.append((key, lab, col, v))
                vals_all.append(v)
            data.append((wl, row))
        vmax = max(vals_all) * 1.18
        for tick in range(0, int(vmax) + 1, max(1, int(math.ceil(vmax / 5)))):
            yy = py + plot_h * (1 - tick / vmax)
            b.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+plot_w}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            b.append(f'<text x="{px-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="#64748b">{tick}</text>')
        b.append(f'<text x="{x0+20}" y="{py+plot_h/2:.1f}" font-size="10" fill="#475569" transform="rotate(-90 {x0+20} {py+plot_h/2:.1f})" text-anchor="middle">tokens / second (linear)</text>')
        group_w = plot_w / len(wls)
        bar_w = min(36, group_w * 0.16)
        for gi, (wl, row) in enumerate(data):
            gx = px + gi * group_w + (group_w - len(row) * bar_w) / 2
            for si, (key, lab, col, v) in enumerate(row):
                bx = gx + si * bar_w
                bh = plot_h * v / vmax
                yy = py + plot_h - bh
                b.append(f'<rect x="{bx:.1f}" y="{yy:.1f}" width="{bar_w-3:.1f}" height="{max(bh,1):.1f}" fill="{col}"/>')
                b.append(f'<text x="{bx+(bar_w-3)/2:.1f}" y="{yy-4:.1f}" text-anchor="middle" font-size="7.8" font-weight="600" fill="#0f172a">{v:.1f}</text>')
            b.append(f'<text x="{px+gi*group_w+group_w/2:.1f}" y="{py+plot_h+20}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">{esc(labels[wl])}</text>')
        # legend
        lx, ly = x0 + 30, y0 + ph - 55
        for i, (key, lab, col) in enumerate(series):
            xx = lx + (i % 3) * 250
            yy = ly + (i // 3) * 20
            b.append(f'<rect x="{xx}" y="{yy}" width="14" height="10" fill="{col}"/>')
            b.append(f'<text x="{xx+19}" y="{yy+9}" font-size="9.5" fill="#334155">{esc(lab)}</text>')
    b.append(f'<text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="9.5" fill="#64748b">FORTHBrain strict engine-internal timings; llama.cpp internal prompt tok/s and 47-step SSE committed decode tok/s. llama.cpp GPU execution/wait counters are not exposed. Fresh measurements, not historical.</text>')
    write_svg("chart-a-forthbrain-vs-llamacpp", W, H, b)


def chart_b(whole: dict) -> None:
    W, H = 1700, 1050
    buckets = [
        ("Projections: Q8_0", ["projection_q8"], "#2563eb"),
        ("Projections: BF16", ["projection_bf16_qkv", "projection_bf16_output"], "#0ea5e9"),
        ("Activation quant", ["projection_activation_quant"], "#38bdf8"),
        ("Recurrent (Conv/DeltaNet/gates/norm)", ["recurrent_conv1d", "recurrent_delta",
         "recurrent_output_projection", "recurrent_norm", "recurrent_gating"], "#16a34a"),
        ("Full attention (norm/RoPE/KV/scores/softmax/V/gate)", ["attention_qk_norm", "attention_rope",
         "attention_kv_write", "attention_scores", "attention_softmax", "attention_value_accum",
         "attention_gate"], "#dc2626"),
        ("Shared (RMSNorm/residual/SwiGLU)", ["shared_rmsnorm", "shared_residual", "shared_swiglu"], "#a855f7"),
        ("Unaccounted GPU residual", ["__unaccounted__"], "#94a3b8"),
    ]
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="34" text-anchor="middle" font-size="22" font-weight="700" fill="#0f172a">Chart B — Where the GPU Time Goes (Qwen3.8-27B, Metal graph=4)</text>')
    b.append(f'<text x="{W/2}" y="58" text-anchor="middle" font-size="12" fill="#475569">Measured GPU active time attributed using isolated production-kernel timings × measured per-forward dispatch counts. Stacked bars are GPU active time only; blocking host wait overlaps GPU and is NOT added.</text>')
    tags = ["w3_short", "card185", "long512"]
    panels = [("prefill", 30, 90, 810, 880, "Prefill GPU active time (ms)"),
              ("decode", 860, 90, 810, 880, "Decode GPU active time (ms)")]
    for phase, x0, y0, pw, ph, title in panels:
        b.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
        b.append(f'<text x="{x0+pw/2}" y="{y0+28}" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">{esc(title)}</text>')
        px, py = x0 + 80, y0 + 90
        plot_w, plot_h = pw - 110, ph - 220
        totals = []
        stacks = []
        for tag in tags:
            if tag not in whole["workload_breakdowns"]:
                continue
            p = whole["workload_breakdowns"][tag][phase]
            rows = {r["key"]: r["gpu_ms_estimate"] for r in p["rows"]}
            stack = []
            for lab, keys, col in buckets:
                if keys == ["__unaccounted__"]:
                    v = max(0.0, p["measured_gpu_active_ms"] - p["modeled_gpu_ms_sum"])
                else:
                    v = sum(rows.get(k, 0.0) for k in keys)
                stack.append((lab, col, v))
            totals.append(p["measured_gpu_active_ms"])
            stacks.append((tag, p["measured_gpu_active_ms"], stack))
        vmax = max(totals) * 1.12 if totals else 1.0
        for t in range(6):
            val = vmax * t / 5
            yy = py + plot_h * (1 - t / 5)
            b.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+plot_w}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
            b.append(f'<text x="{px-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="#64748b">{val:.0f}</text>')
        b.append(f'<text x="{x0+20}" y="{py+plot_h/2:.1f}" font-size="10" fill="#475569" transform="rotate(-90 {x0+20} {py+plot_h/2:.1f})" text-anchor="middle">GPU active milliseconds</text>')
        group_w = plot_w / max(1, len(stacks))
        bar_w = min(110, group_w * 0.55)
        for gi, (tag, total, stack) in enumerate(stacks):
            bx = px + gi * group_w + (group_w - bar_w) / 2
            y_cursor = py + plot_h
            for lab, col, v in stack:
                if v <= 0:
                    continue
                bh = plot_h * v / vmax
                y_cursor -= bh
                b.append(f'<rect x="{bx:.1f}" y="{y_cursor:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}" stroke="#ffffff" stroke-width="0.5"/>')
                if bh > 14:
                    pctv = 100 * v / total if total else 0
                    b.append(f'<text x="{bx+bar_w/2:.1f}" y="{y_cursor+bh/2+3:.1f}" text-anchor="middle" font-size="8" fill="#ffffff" font-weight="600">{pctv:.0f}%</text>')
            b.append(f'<text x="{bx+bar_w/2:.1f}" y="{py+plot_h+20}" text-anchor="middle" font-size="11" font-weight="600" fill="#334155">{tag}</text>')
            b.append(f'<text x="{bx+bar_w/2:.1f}" y="{py+plot_h+35}" text-anchor="middle" font-size="9" fill="#64748b">{total:.1f} ms GPU</text>')
        lx, ly = x0 + 25, y0 + ph - 95
        for i, (lab, col, _) in enumerate(buckets):
            xx = lx + (i % 2) * 380
            yy = ly + (i // 2) * 18
            b.append(f'<rect x="{xx}" y="{yy}" width="13" height="10" fill="{col}"/>')
            b.append(f'<text x="{xx+18}" y="{yy+9}" font-size="8.8" fill="#334155">{esc(lab)}</text>')
    b.append(f'<text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="9.5" fill="#64748b">Contexts: 55 (w3_short), 166 (card185), 547 (long512). Decode category estimates use isolated context scaling at each step; GPU active measured from command-buffer GPUStart/GPUEnd.</text>')
    write_svg("chart-b-where-time-goes", W, H, b)


def chart_c(fid: dict) -> None:
    W, H = 1700, 1050
    ex = fid["experiments"]
    rows = []
    def add(label, strict_ms, alt_ms, alt_label="native/research"):
        rows.append((label, strict_ms, alt_ms, alt_label,
                     strict_ms / alt_ms if alt_ms > 0 else 0.0))
    ts = ex["attention_scores_L547"]["timings"]
    add("Attention scores L=547", ts["strict_normal"]["gpu_ms_median"], ts["native_fp32"]["gpu_ms_median"])
    tm = ex["attention_softmax_L547"]["timings"]
    add("Softmax (max+exp+norm) L=547", tm["strict_total_sum_of_stages_ms"], tm["native_fused_softmax"]["gpu_ms_median"], "native fused")
    add("Softmax exp stage L=547", tm["strict_exp"]["gpu_ms_median"], tm["native_exp_stage"]["gpu_ms_median"], "native exp")
    tv = ex["attention_vsum_L547"]["timings"]
    add("Value accum L=547 (same map)", tv["strict"]["gpu_ms_median"], tv["native_same_mapping"]["gpu_ms_median"], "native f32")
    add("Value accum L=547 (per-dim)", tv["strict"]["gpu_ms_median"], tv["native_per_dim"]["gpu_ms_median"], "native per-dim")
    tr = ex["attention_rope"]["timings"]
    add("Attention RoPE", tr["strict"]["gpu_ms_median"], tr["native"]["gpu_ms_median"])
    tg = ex["attention_gate_qdim6144"]["timings"]
    add("Attention gate qdim=6144", tg["strict"]["gpu_ms_median"], tg["native"]["gpu_ms_median"])
    th = ex["attention_rmsnorm_head"]["timings"]
    add("Q/K head RMSNorm", th["strict"]["gpu_ms_median"], th["native"]["gpu_ms_median"])
    for r in ex["full_rmsnorm"]["rows"]:
        t = r["timings"]
        add(f"RMSNorm B={r['B']} cols=5120", t["strict"]["gpu_ms_median"], t["native"]["gpu_ms_median"])
    for r in ex["deltanet"]["rows"]:
        t = r["timings"]
        add(f"DeltaNet B={r['B']}", t["strict"]["gpu_ms_median"], t["native"]["gpu_ms_median"])
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="34" text-anchor="middle" font-size="22" font-weight="700" fill="#0f172a">Chart C — Strict Numerical Contract Cost vs Native/Research Kernels (Isolated)</text>')
    b.append(f'<text x="{W/2}" y="58" text-anchor="middle" font-size="12" fill="#b91c1c" font-weight="700">ISOLATED KERNEL MICROBENCHMARKS ONLY — these are NOT complete-model inference results and the alternatives are non-production diagnostics.</text>')
    b.append(f'<text x="{W/2}" y="78" text-anchor="middle" font-size="11" fill="#475569">Representative 27B shapes, real weights where applicable, median GPU execution time on Apple M3 Max; log10 milliseconds.</text>')
    b.append(f'<rect x="30" y="100" width="1640" height="860" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
    px, py = 380, 150
    plot_w, plot_h = 1050, 770
    vmin, vmax = 1e-4, 100.0
    def ypos(v):
        v = max(vmin, min(vmax, v))
        frac = (math.log10(v) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin))
        return py + plot_h * (1 - frac)
    for tick in (0.0001, 0.001, 0.01, 0.1, 1, 10, 100):
        yy = ypos(tick)
        b.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+plot_w}" y2="{yy:.1f}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{px-8}" y="{yy+3:.1f}" text-anchor="end" font-size="8.5" fill="#64748b">{tick:g}</text>')
    b.append(f'<text x="55" y="{py+plot_h/2:.1f}" font-size="10" fill="#475569" transform="rotate(-90 55 {py+plot_h/2:.1f})" text-anchor="middle">GPU execution time (ms, log10)</text>')
    rowh = plot_h / len(rows)
    for i, (lab, s, a, alab, sp) in enumerate(rows):
        cy = py + i * rowh + rowh / 2
        b.append(f'<text x="{px-180}" y="{cy-3:.1f}" font-size="9.5" fill="#0f172a">{esc(lab)}</text>')
        b.append(f'<text x="{px-180}" y="{cy+9:.1f}" font-size="8" fill="#64748b">{sp:.1f}× strict/native</text>')
        x1 = px + (math.log10(max(vmin, min(vmax, s))) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin)) * plot_w
        x2 = px + (math.log10(max(vmin, min(vmax, a))) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin)) * plot_w
        b.append(f'<rect x="{px}" y="{cy-9:.1f}" width="{max(1,x1-px):.1f}" height="7" fill="#dc2626"/>')
        b.append(f'<rect x="{px}" y="{cy+1:.1f}" width="{max(1,x2-px):.1f}" height="7" fill="#2563eb"/>')
        b.append(f'<text x="{px+plot_w+8}" y="{cy-3:.1f}" font-size="8.5" fill="#dc2626">strict {s:.4g} ms</text>')
        b.append(f'<text x="{px+plot_w+8}" y="{cy+8:.1f}" font-size="8.5" fill="#2563eb">{esc(alab)} {a:.4g} ms</text>')
    b.append(f'<rect x="380" y="1000" width="14" height="10" fill="#dc2626"/><text x="400" y="1009" font-size="10" fill="#334155">Strict production kernel</text>')
    b.append(f'<rect x="560" y="1000" width="14" height="10" fill="#2563eb"/><text x="580" y="1009" font-size="10" fill="#334155">Native-GPU diagnostic / existing research candidate (non-production)</text>')
    b.append(f'<text x="{W/2}" y="1036" text-anchor="middle" font-size="9.5" fill="#64748b">BF16 strict-vs-research contrasts and full numerical error metrics are in NUMERICAL-FIDELITY-COST.md / fidelity-cost.json.</text>')
    write_svg("chart-c-strict-arithmetic-cost", W, H, b)


def chart_d(road: dict) -> None:
    W, H = 1700, 1050
    cands = road["candidates"]
    b = [f'<rect width="{W}" height="{H}" fill="#f8fafc"/>']
    b.append(f'<text x="{W/2}" y="34" text-anchor="middle" font-size="22" font-weight="700" fill="#0f172a">Chart D — Optimization Opportunities: Measured Bottleneck Share vs Conditional Whole-Engine Upside</text>')
    b.append(f'<text x="{W/2}" y="58" text-anchor="middle" font-size="12" fill="#475569">Blue bars: measured fraction of the relevant phase (decode/prefill) from the whole-engine profile. Orange bars: Amdahl-style conditional whole-engine speedup PROJECTION assuming the stated candidate acceleration (not measured end-to-end).</text>')
    b.append(f'<rect x="30" y="90" width="1640" height="880" rx="10" fill="#ffffff" stroke="#cbd5e1"/>')
    px, py = 440, 150
    plot_w, plot_h = 1050, 760
    maxv = max([c.get("measured_share_pct", 0) for c in cands] +
               [c.get("conditional_whole_engine_gain_pct", 0) for c in cands] + [10.0]) * 1.15
    for t in range(6):
        val = maxv * t / 5
        xx = px + plot_w * t / 5
        b.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+plot_h}" stroke="#e2e8f0"/>')
        b.append(f'<text x="{xx:.1f}" y="{py+plot_h+18}" text-anchor="middle" font-size="9" fill="#64748b">{val:.0f}%</text>')
    b.append(f'<text x="{px+plot_w/2:.1f}" y="{py+plot_h+42}" text-anchor="middle" font-size="11" fill="#475569">percent (measured bottleneck share vs projected whole-engine gain)</text>')
    rowh = plot_h / max(1, len(cands))
    for i, c in enumerate(cands):
        cy = py + i * rowh + rowh / 2
        b.append(f'<text x="{px-15}" y="{cy-3:.1f}" text-anchor="end" font-size="10" fill="#0f172a" font-weight="600">{esc(c["name"])}</text>')
        b.append(f'<text x="{px-15}" y="{cy+10:.1f}" text-anchor="end" font-size="8" fill="#64748b">{esc(c.get("phase", ""))} · complexity {c.get("complexity", "")}</text>')
        share = c.get("measured_share_pct", 0)
        gain = c.get("conditional_whole_engine_gain_pct", 0)
        b.append(f'<rect x="{px}" y="{cy-12:.1f}" width="{plot_w*share/maxv:.1f}" height="9" fill="#2563eb"/>')
        b.append(f'<text x="{px+plot_w*share/maxv+5:.1f}" y="{cy-5:.1f}" font-size="8.5" fill="#1e40af">{share:.1f}% measured</text>')
        b.append(f'<rect x="{px}" y="{cy+1:.1f}" width="{plot_w*gain/maxv:.1f}" height="9" fill="#f97316"/>')
        b.append(f'<text x="{px+plot_w*gain/maxv+5:.1f}" y="{cy+9:.1f}" font-size="8.5" fill="#9a3412">{gain:.1f}% projected whole-engine</text>')
    b.append(f'<rect x="50" y="985" width="14" height="10" fill="#2563eb"/><text x="70" y="994" font-size="10" fill="#334155">Measured bottleneck share (from evidence)</text>')
    b.append(f'<rect x="360" y="985" width="14" height="10" fill="#f97316"/><text x="380" y="994" font-size="10" fill="#334155">Conditional whole-engine speedup projection (Amdahl; NOT a measured end-to-end result)</text>')
    b.append(f'<text x="{W/2}" y="1034" text-anchor="middle" font-size="9.5" fill="#64748b">See OPTIMIZATION-ROADMAP.md for assumptions, overlap accounting, acceptance tests, and numerical qualification risk.</text>')
    write_svg("chart-d-optimization-opportunities", W, H, b)


def main() -> int:
    perf = json.loads((EV / "performance-summary.json").read_text())
    whole = json.loads((EV / "whole-engine-profile.json").read_text())
    fid = json.loads((EV / "fidelity-cost.json").read_text())
    road = json.loads((EV / "optimization-roadmap.json").read_text())
    chart_a(perf)
    chart_b(whole)
    chart_c(fid)
    chart_d(road)
    print("wrote 4 SVG+PNG charts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
